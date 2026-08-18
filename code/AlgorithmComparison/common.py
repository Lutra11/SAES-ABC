from __future__ import annotations

import random
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple, Union


CURRENT_DIR = Path(__file__).resolve().parent
PARENT_DIR = CURRENT_DIR.parent
if str(PARENT_DIR) not in sys.path:
    sys.path.insert(0, str(PARENT_DIR))

from saes_abc import SolutionEvaluation


Vector = List[float]
Bounds = Sequence[Tuple[float, float]]
ObjectiveOutput = Union[float, SolutionEvaluation]
ObjectiveFunction = Callable[[Sequence[float]], ObjectiveOutput]


@dataclass
class OptimizationResult:
    best_position: Vector
    best_evaluation: SolutionEvaluation
    convergence_history: List[float]
    evaluations: int
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def best_value(self) -> float:
        return self.best_evaluation.value


def evaluate_objective(objective: ObjectiveFunction, position: Sequence[float]) -> SolutionEvaluation:
    result = objective(position)
    if isinstance(result, SolutionEvaluation):
        if result.raw_objective is None:
            result.raw_objective = result.value - result.penalty
        return result

    value = float(result)
    return SolutionEvaluation(
        value=value,
        feasible=True,
        penalty=0.0,
        raw_objective=value,
    )


def calculate_fitness(value: float) -> float:
    if value >= 0.0:
        return 1.0 / (1.0 + value)
    return 1.0 + abs(value)


def clip_value(value: float, bound: Tuple[float, float]) -> float:
    low, high = bound
    return max(low, min(value, high))


def clip_vector(position: Sequence[float], bounds: Bounds) -> Vector:
    return [clip_value(value, bound) for value, bound in zip(position, bounds)]


def random_vector(bounds: Bounds, rng: random.Random) -> Vector:
    return [rng.uniform(low, high) for low, high in bounds]


def greedy_better(
    candidate: SolutionEvaluation,
    incumbent: SolutionEvaluation,
    tolerance: float = 1e-12,
) -> bool:
    return candidate.value + tolerance < incumbent.value


def selection_probabilities(
    evaluations: Sequence[SolutionEvaluation],
) -> List[float]:
    weights = []
    for evaluation in evaluations:
        feasible_bonus = 1.1 if evaluation.feasible else 0.9
        weights.append(calculate_fitness(evaluation.value) * feasible_bonus)

    total_weight = sum(weights)
    if total_weight <= 0.0:
        uniform = 1.0 / float(len(evaluations))
        return [uniform] * len(evaluations)
    return [weight / total_weight for weight in weights]


def mean_position(population: Sequence[Sequence[float]]) -> Vector:
    dimension = len(population[0])
    size = float(len(population))
    return [
        sum(position[dim] for position in population) / size
        for dim in range(dimension)
    ]
