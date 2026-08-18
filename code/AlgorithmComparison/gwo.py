from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List, Optional

try:
    from .common import (
        Bounds,
        ObjectiveFunction,
        OptimizationResult,
        SolutionEvaluation,
        clip_value,
        evaluate_objective,
        greedy_better,
        random_vector,
    )
except ImportError:
    from common import (
        Bounds,
        ObjectiveFunction,
        OptimizationResult,
        SolutionEvaluation,
        clip_value,
        evaluate_objective,
        greedy_better,
        random_vector,
    )


@dataclass
class GWOConfig:
    population_size: int = 30
    max_cycles: int = 300
    seed: Optional[int] = None
    improvement_tolerance: float = 1e-12


class GreyWolfOptimizer:
    def __init__(
        self,
        objective: ObjectiveFunction,
        bounds: Bounds,
        config: Optional[GWOConfig] = None,
    ) -> None:
        if not bounds:
            raise ValueError("bounds must not be empty")

        self.objective = objective
        self.bounds = list(bounds)
        self.dimension = len(self.bounds)
        self.config = config or GWOConfig()
        self.random = random.Random(self.config.seed)

        if self.config.population_size < 3:
            raise ValueError("population_size must be at least 3 for GWO")

        self.population: List[List[float]] = []
        self.evaluations_cache: List[SolutionEvaluation] = []
        self.evaluations = 0

    def optimize(self) -> OptimizationResult:
        self._initialize()
        history = [self.best_evaluation.value]

        for cycle in range(self.config.max_cycles):
            alpha, beta, delta = self._leader_positions()
            a = 2.0 - 2.0 * (cycle / float(max(1, self.config.max_cycles - 1)))

            new_population: List[List[float]] = []
            new_evaluations: List[SolutionEvaluation] = []

            for wolf in self.population:
                candidate = []
                for dim, bound in enumerate(self.bounds):
                    x1 = self._encircle(alpha[dim], wolf[dim], a)
                    x2 = self._encircle(beta[dim], wolf[dim], a)
                    x3 = self._encircle(delta[dim], wolf[dim], a)
                    candidate.append(clip_value((x1 + x2 + x3) / 3.0, bound))

                evaluation = self._evaluate(candidate)
                new_population.append(candidate)
                new_evaluations.append(evaluation)
                self._update_global_best(candidate, evaluation)

            self.population = new_population
            self.evaluations_cache = new_evaluations
            history.append(self.best_evaluation.value)

        return OptimizationResult(
            best_position=self.best_position[:],
            best_evaluation=self.best_evaluation,
            convergence_history=history,
            evaluations=self.evaluations,
            metadata={"algorithm": "GWO"},
        )

    def _initialize(self) -> None:
        self.population = []
        self.evaluations_cache = []
        self.evaluations = 0
        self.best_position = []
        self.best_evaluation = SolutionEvaluation(value=float("inf"))

        for _ in range(self.config.population_size):
            position = random_vector(self.bounds, self.random)
            evaluation = self._evaluate(position)
            self.population.append(position)
            self.evaluations_cache.append(evaluation)
            self._update_global_best(position, evaluation)

    def _leader_positions(self) -> tuple[List[float], List[float], List[float]]:
        ranked = sorted(
            range(self.config.population_size),
            key=lambda index: self.evaluations_cache[index].value,
        )
        alpha = self.population[ranked[0]][:]
        beta = self.population[ranked[1]][:]
        delta = self.population[ranked[2]][:]
        return alpha, beta, delta

    def _encircle(self, leader_value: float, wolf_value: float, a: float) -> float:
        r1 = self.random.random()
        r2 = self.random.random()
        A = 2.0 * a * r1 - a
        C = 2.0 * r2
        D = abs(C * leader_value - wolf_value)
        return leader_value - A * D

    def _evaluate(self, position: List[float]) -> SolutionEvaluation:
        self.evaluations += 1
        return evaluate_objective(self.objective, position)

    def _update_global_best(self, position: List[float], evaluation: SolutionEvaluation) -> None:
        if greedy_better(
            evaluation,
            self.best_evaluation,
            tolerance=self.config.improvement_tolerance,
        ):
            self.best_position = position[:]
            self.best_evaluation = evaluation
