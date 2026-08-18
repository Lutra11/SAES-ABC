from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import List, Sequence

from landing_time_window import DynamicLandingTimeWindowProblem, LandingTask

from .protocol import canonical_random_keys


@dataclass
class ExactResult:
    best_value: float
    best_permutation: List[int]
    permutations_evaluated: int


def slice_problem(problem: DynamicLandingTimeWindowProblem, task_count: int) -> DynamicLandingTimeWindowProblem:
    if task_count <= 0 or task_count > problem.task_count:
        raise ValueError("task_count must be between 1 and the source problem size")
    tasks: Sequence[LandingTask] = problem.tasks[:task_count]
    matrix = [row[:task_count] for row in problem.separation_matrix[:task_count]]
    return DynamicLandingTimeWindowProblem(
        tasks=tasks,
        separation_matrix=matrix,
        pad_count=problem.pad_count,
        late_violation_penalty=problem.late_violation_penalty,
        infeasible_schedule_penalty=problem.infeasible_schedule_penalty,
    )


def exhaustive_decoder_optimum(problem: DynamicLandingTimeWindowProblem, max_tasks: int = 9) -> ExactResult:
    """Finds the exact optimum over all permutations under the same greedy decoder."""
    if problem.task_count > max_tasks:
        raise ValueError(f"exact enumeration is limited to {max_tasks} tasks")
    best_value = math.inf
    best_permutation: List[int] = []
    evaluated = 0
    for permutation in itertools.permutations(range(problem.task_count)):
        evaluation = problem.evaluate(canonical_random_keys(permutation))
        evaluated += 1
        if evaluation.value < best_value:
            best_value = evaluation.value
            best_permutation = list(permutation)
    return ExactResult(best_value, best_permutation, evaluated)


def relative_gap(heuristic_value: float, exact_value: float) -> float:
    denominator = max(abs(exact_value), 1e-12)
    return 100.0 * (heuristic_value - exact_value) / denominator

