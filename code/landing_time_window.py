from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from saes_abc import Bounds, SolutionEvaluation


@dataclass(frozen=True)
class LandingTask:
    task_id: str
    earliest: float
    target: float
    latest: float
    priority: float = 1.0
    early_penalty: float = 1.0
    late_penalty: float = 2.0
    emergency_level: int = 0
    announced_at: float = 0.0
    battery_level: float = 1.0
    charging_efficiency: float = 1.0


@dataclass
class ScheduledLanding:
    task_id: str
    order: int
    pad_id: int
    assigned_time: float
    earliest: float
    target: float
    latest: float
    priority: float
    battery_level: float
    charging_efficiency: float
    deviation_cost: float
    violation: float


class DynamicLandingTimeWindowProblem:
    """
    Urban low-altitude logistics hub landing-time-window optimization problem.

    A random-key vector is decoded into a landing sequence. The decoder then
    greedily assigns each task to the pad with the lowest immediate weighted
    deviation cost while respecting announcement times, landing windows, and
    safety separation constraints.
    """

    def __init__(
        self,
        tasks: Sequence[LandingTask],
        separation_matrix: Sequence[Sequence[float]],
        pad_count: int = 1,
        late_violation_penalty: float = 500.0,
        infeasible_schedule_penalty: float = 1000.0,
    ) -> None:
        if not tasks:
            raise ValueError("tasks must not be empty")
        if pad_count <= 0:
            raise ValueError("pad_count must be positive")
        if len(separation_matrix) != len(tasks):
            raise ValueError("separation_matrix row count must equal number of tasks")
        for row in separation_matrix:
            if len(row) != len(tasks):
                raise ValueError("separation_matrix must be square")

        self.tasks = list(tasks)
        self.separation_matrix = [list(row) for row in separation_matrix]
        self.pad_count = pad_count
        self.late_violation_penalty = late_violation_penalty
        self.infeasible_schedule_penalty = infeasible_schedule_penalty
        self.bounds: Bounds = [(0.0, 1.0)] * len(self.tasks)

    @property
    def task_count(self) -> int:
        return len(self.tasks)

    def evaluate(self, position: Sequence[float]) -> SolutionEvaluation:
        if len(position) != self.task_count:
            raise ValueError("position length does not match task count")

        order = self.decode_order(position)
        pad_available_times = [0.0] * self.pad_count
        pad_last_task: List[Optional[int]] = [None] * self.pad_count
        schedule: List[ScheduledLanding] = []

        total_deviation_cost = 0.0
        total_violation = 0.0
        total_lateness = 0.0
        total_earliness = 0.0
        emergency_deviation = 0.0

        for landing_order, task_index in enumerate(order, start=1):
            task = self.tasks[task_index]
            pad_id, assigned_time, deviation_cost, violation = self._assign_task(
                task_index,
                pad_available_times,
                pad_last_task,
            )

            earliness = max(0.0, task.target - assigned_time)
            lateness = max(0.0, assigned_time - task.target)
            total_deviation_cost += deviation_cost
            total_violation += violation
            total_earliness += task.priority * task.early_penalty * earliness
            total_lateness += task.priority * task.late_penalty * lateness
            if task.emergency_level > 0:
                emergency_deviation += deviation_cost

            schedule.append(
                ScheduledLanding(
                    task_id=task.task_id,
                    order=landing_order,
                    pad_id=pad_id,
                    assigned_time=assigned_time,
                    earliest=task.earliest,
                    target=task.target,
                    latest=task.latest,
                    priority=task.priority,
                    battery_level=task.battery_level,
                    charging_efficiency=task.charging_efficiency,
                    deviation_cost=deviation_cost,
                    violation=violation,
                )
            )

            pad_available_times[pad_id] = assigned_time
            pad_last_task[pad_id] = task_index

        infeasible = 1 if total_violation > 0.0 else 0
        penalty = self.late_violation_penalty * total_violation + self.infeasible_schedule_penalty * infeasible
        objective = total_deviation_cost
        total_value = objective + penalty

        return SolutionEvaluation(
            value=total_value,
            feasible=(total_violation <= 0.0),
            penalty=penalty,
            raw_objective=objective,
            context={
                "order": [self.tasks[index].task_id for index in order],
                "schedule": schedule,
                "total_weighted_deviation": total_deviation_cost,
                "total_weighted_lateness": total_lateness,
                "total_weighted_earliness": total_earliness,
                "emergency_deviation": emergency_deviation,
                "total_violation": total_violation,
                "pad_count": self.pad_count,
            },
        )

    def decode_order(self, position: Sequence[float]) -> List[int]:
        indexed = list(enumerate(position))
        indexed.sort(key=lambda item: (item[1], self.tasks[item[0]].target, self.tasks[item[0]].task_id))
        return [index for index, _ in indexed]

    def _assign_task(
        self,
        task_index: int,
        pad_available_times: Sequence[float],
        pad_last_task: Sequence[Optional[int]],
    ) -> Tuple[int, float, float, float]:
        task = self.tasks[task_index]
        best_pad = 0
        best_time = 0.0
        best_cost = float("inf")
        best_violation = float("inf")

        ready_time = max(task.earliest, task.announced_at)

        for pad_id in range(self.pad_count):
            last_task = pad_last_task[pad_id]
            feasible_time = ready_time
            if last_task is not None:
                feasible_time = max(
                    feasible_time,
                    pad_available_times[pad_id] + self.separation_matrix[last_task][task_index],
                )

            assigned_time = max(task.target, feasible_time)
            violation = max(0.0, assigned_time - task.latest)
            earliness = max(0.0, task.target - assigned_time)
            lateness = max(0.0, assigned_time - task.target)
            deviation_cost = task.priority * (
                task.early_penalty * earliness + task.late_penalty * lateness
            )
            immediate_cost = deviation_cost + self.late_violation_penalty * violation

            if (
                immediate_cost < best_cost
                or (
                    abs(immediate_cost - best_cost) <= 1e-12
                    and assigned_time < best_time
                )
            ):
                best_pad = pad_id
                best_time = assigned_time
                best_cost = immediate_cost
                best_violation = violation

        task = self.tasks[task_index]
        earliness = max(0.0, task.target - best_time)
        lateness = max(0.0, best_time - task.target)
        deviation_cost = task.priority * (
            task.early_penalty * earliness + task.late_penalty * lateness
        )
        return best_pad, best_time, deviation_cost, best_violation


def build_urban_logistics_instance(
    task_count: int = 18,
    pad_count: int = 1,
    seed: int = 42,
    dynamic_ratio: float = 0.3,
    emergency_ratio: float = 0.15,
) -> DynamicLandingTimeWindowProblem:
    if task_count <= 0:
        raise ValueError("task_count must be positive")
    if pad_count <= 0:
        raise ValueError("pad_count must be positive")

    rng = random.Random(seed)
    tasks: List[LandingTask] = []

    current_target = 4.0
    for index in range(task_count):
        current_target += rng.uniform(1.0, 2.4)
        window_left = rng.uniform(0.8, 2.0)
        window_right = rng.uniform(1.5, 3.2)
        emergency = rng.random() < emergency_ratio
        is_dynamic = rng.random() < dynamic_ratio

        earliest = max(0.0, current_target - window_left)
        latest = current_target + window_right
        announced_at = earliest
        priority = rng.uniform(0.9, 1.4)
        early_penalty = rng.uniform(0.8, 1.2)
        late_penalty = rng.uniform(1.5, 2.4)
        emergency_level = 0

        if emergency:
            priority = rng.uniform(2.2, 3.2)
            late_penalty = rng.uniform(3.0, 4.5)
            emergency_level = 1

        if is_dynamic:
            announced_at = max(0.0, earliest + rng.uniform(0.4, 1.6))

        tasks.append(
            LandingTask(
                task_id=f"U{index + 1:02d}",
                earliest=round(earliest, 2),
                target=round(current_target, 2),
                latest=round(latest, 2),
                priority=round(priority, 3),
                early_penalty=round(early_penalty, 3),
                late_penalty=round(late_penalty, 3),
                emergency_level=emergency_level,
                announced_at=round(announced_at, 2),
            )
        )

    separation_matrix: List[List[float]] = []
    for source_index in range(task_count):
        row: List[float] = []
        for target_index in range(task_count):
            if source_index == target_index:
                row.append(0.0)
                continue

            base_separation = rng.uniform(1.6, 3.8)
            if tasks[source_index].emergency_level > 0 or tasks[target_index].emergency_level > 0:
                base_separation += rng.uniform(0.4, 1.0)
            row.append(round(base_separation, 2))
        separation_matrix.append(row)

    return DynamicLandingTimeWindowProblem(
        tasks=tasks,
        separation_matrix=separation_matrix,
        pad_count=pad_count,
    )


def format_schedule_rows(schedule: Sequence[ScheduledLanding]) -> List[str]:
    rows = []
    for item in schedule:
        rows.append(
            "order={order:02d} task={task} pad={pad} time={time:6.2f} "
            "window=[{earliest:6.2f}, {latest:6.2f}] target={target:6.2f} "
            "priority={priority:4.2f} cost={cost:7.2f} violation={violation:6.2f}".format(
                order=item.order,
                task=item.task_id,
                pad=item.pad_id + 1,
                time=item.assigned_time,
                earliest=item.earliest,
                latest=item.latest,
                target=item.target,
                priority=item.priority,
                cost=item.deviation_cost,
                violation=item.violation,
            )
        )
    return rows
