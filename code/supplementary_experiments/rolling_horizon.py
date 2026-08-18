from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence

from landing_time_window import DynamicLandingTimeWindowProblem, LandingTask
from saes_abc import Bounds, SolutionEvaluation


@dataclass
class DynamicRunResult:
    total_value: float
    total_weighted_deviation: float
    total_violation: float
    feasible: bool
    reoptimizations: int
    committed_tasks: int
    runtime_seconds: float
    plan_change_count: int


class PrefixAwareActiveProblem:
    """Objective for currently announced, uncommitted tasks with a frozen prefix."""

    def __init__(
        self,
        base: DynamicLandingTimeWindowProblem,
        active_indices: Sequence[int],
        pad_available_times: Sequence[float],
        pad_last_global: Sequence[Optional[int]],
    ) -> None:
        self.base = base
        self.active_indices = list(active_indices)
        self.pad_available_times = list(pad_available_times)
        self.pad_last_global = list(pad_last_global)
        self.bounds: Bounds = [(0.0, 1.0)] * len(self.active_indices)

    def evaluate(self, position: Sequence[float]) -> SolutionEvaluation:
        order_local = sorted(range(len(position)), key=lambda idx: (position[idx], idx))
        pad_times = self.pad_available_times[:]
        pad_last = self.pad_last_global[:]
        schedule: List[Dict[str, Any]] = []
        total_deviation = 0.0
        total_violation = 0.0

        for rank, local_index in enumerate(order_local, start=1):
            global_index = self.active_indices[local_index]
            task = self.base.tasks[global_index]
            best: tuple[float, float, int] | None = None
            ready = max(task.earliest, task.announced_at)
            for pad_id in range(self.base.pad_count):
                assigned = max(task.target, ready)
                previous = pad_last[pad_id]
                if previous is not None:
                    assigned = max(
                        assigned,
                        pad_times[pad_id] + self.base.separation_matrix[previous][global_index],
                    )
                violation = max(0.0, assigned - task.latest)
                deviation = task.priority * (
                    task.early_penalty * max(0.0, task.target - assigned)
                    + task.late_penalty * max(0.0, assigned - task.target)
                )
                immediate = deviation + self.base.late_violation_penalty * violation
                candidate = (immediate, assigned, pad_id)
                if best is None or candidate < best:
                    best = candidate
            assert best is not None
            _, assigned, pad_id = best
            violation = max(0.0, assigned - task.latest)
            deviation = task.priority * (
                task.early_penalty * max(0.0, task.target - assigned)
                + task.late_penalty * max(0.0, assigned - task.target)
            )
            total_deviation += deviation
            total_violation += violation
            pad_times[pad_id] = assigned
            pad_last[pad_id] = global_index
            schedule.append(
                {
                    "global_index": global_index,
                    "task_id": task.task_id,
                    "order": rank,
                    "pad_id": pad_id,
                    "assigned_time": assigned,
                    "deviation_cost": deviation,
                    "violation": violation,
                }
            )

        infeasible = int(total_violation > 0.0)
        penalty = (
            self.base.late_violation_penalty * total_violation
            + self.base.infeasible_schedule_penalty * infeasible
        )
        return SolutionEvaluation(
            value=total_deviation + penalty,
            feasible=not bool(infeasible),
            penalty=penalty,
            raw_objective=total_deviation,
            context={"schedule": schedule, "total_violation": total_violation},
        )


def rolling_horizon_optimize(
    problem: DynamicLandingTimeWindowProblem,
    optimizer_builder: Callable[[Callable[[Sequence[float]], Any], Bounds, int], Any],
    seed: int,
) -> DynamicRunResult:
    """Event-driven rolling horizon; decisions before the next release are frozen."""
    import time

    start = time.perf_counter()
    remaining = set(range(problem.task_count))
    committed: set[int] = set()
    pad_times = [0.0] * problem.pad_count
    pad_last: List[Optional[int]] = [None] * problem.pad_count
    current_time = min(task.announced_at for task in problem.tasks)
    reoptimizations = 0
    plan_change_count = 0
    previous_plan: List[int] = []
    total_deviation = 0.0
    total_violation = 0.0

    while remaining:
        active = sorted(idx for idx in remaining if problem.tasks[idx].announced_at <= current_time + 1e-12)
        if not active:
            current_time = min(problem.tasks[idx].announced_at for idx in remaining)
            continue

        active_problem = PrefixAwareActiveProblem(problem, active, pad_times, pad_last)
        optimizer = optimizer_builder(active_problem.evaluate, active_problem.bounds, seed + reoptimizations)
        result = optimizer.optimize()
        reoptimizations += 1
        schedule = list(result.best_evaluation.context.get("schedule", []))
        plan = [int(item["global_index"]) for item in schedule]
        if previous_plan and plan != [idx for idx in previous_plan if idx in remaining]:
            plan_change_count += 1
        previous_plan = plan

        unannounced = [problem.tasks[idx].announced_at for idx in remaining if idx not in active]
        next_release = min(unannounced) if unannounced else math.inf
        to_commit = [item for item in schedule if float(item["assigned_time"]) <= next_release + 1e-12]

        if not to_commit and next_release < math.inf:
            current_time = next_release
            continue
        if not to_commit:
            to_commit = schedule

        for item in sorted(to_commit, key=lambda row: (float(row["assigned_time"]), int(row["pad_id"]))):
            global_index = int(item["global_index"])
            if global_index in committed:
                continue
            pad_id = int(item["pad_id"])
            pad_times[pad_id] = float(item["assigned_time"])
            pad_last[pad_id] = global_index
            total_deviation += float(item["deviation_cost"])
            total_violation += float(item["violation"])
            committed.add(global_index)
            remaining.discard(global_index)
            current_time = max(current_time, float(item["assigned_time"]))

    infeasible = int(total_violation > 0.0)
    total_value = (
        total_deviation
        + problem.late_violation_penalty * total_violation
        + problem.infeasible_schedule_penalty * infeasible
    )
    return DynamicRunResult(
        total_value=total_value,
        total_weighted_deviation=total_deviation,
        total_violation=total_violation,
        feasible=not bool(infeasible),
        reoptimizations=reoptimizations,
        committed_tasks=len(committed),
        runtime_seconds=time.perf_counter() - start,
        plan_change_count=plan_change_count,
    )

