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
class DEConfig:
    population_size: int = 40
    max_cycles: int = 300
    mutation_factor: float = 0.5
    crossover_rate: float = 0.9
    seed: Optional[int] = None
    improvement_tolerance: float = 1e-12


class DifferentialEvolution:
    def __init__(
        self,
        objective: ObjectiveFunction,
        bounds: Bounds,
        config: Optional[DEConfig] = None,
    ) -> None:
        if not bounds:
            raise ValueError("bounds must not be empty")

        self.objective = objective
        self.bounds = list(bounds)
        self.dimension = len(self.bounds)
        self.config = config or DEConfig()
        self.random = random.Random(self.config.seed)

        if self.config.population_size < 4:
            raise ValueError("population_size must be at least 4 for DE/rand/1/bin")

        self.population: List[List[float]] = []
        self.evaluations_cache: List[SolutionEvaluation] = []
        self.evaluations = 0

    def optimize(self) -> OptimizationResult:
        self._initialize()
        history = [self.best_evaluation.value]

        for _ in range(self.config.max_cycles):
            for index in range(self.config.population_size):
                trial = self._mutate_and_crossover(index)
                trial_evaluation = self._evaluate(trial)
                if greedy_better(
                    trial_evaluation,
                    self.evaluations_cache[index],
                    tolerance=self.config.improvement_tolerance,
                ):
                    self.population[index] = trial
                    self.evaluations_cache[index] = trial_evaluation
                    self._update_global_best(trial, trial_evaluation)
            history.append(self.best_evaluation.value)

        return OptimizationResult(
            best_position=self.best_position[:],
            best_evaluation=self.best_evaluation,
            convergence_history=history,
            evaluations=self.evaluations,
            metadata={"algorithm": "DE"},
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

    def _mutate_and_crossover(self, target_index: int) -> List[float]:
        r1, r2, r3 = self._random_indices(exclude=target_index)
        base = self.population[r1]
        x2 = self.population[r2]
        x3 = self.population[r3]
        mutant = []

        for dim, bound in enumerate(self.bounds):
            value = base[dim] + self.config.mutation_factor * (x2[dim] - x3[dim])
            mutant.append(clip_value(value, bound))

        target = self.population[target_index]
        trial = target[:]
        j_rand = self.random.randrange(self.dimension)
        for dim in range(self.dimension):
            if self.random.random() < self.config.crossover_rate or dim == j_rand:
                trial[dim] = mutant[dim]
        return trial

    def _random_indices(self, exclude: int) -> tuple[int, int, int]:
        candidates = list(range(self.config.population_size))
        candidates.remove(exclude)
        self.random.shuffle(candidates)
        return candidates[0], candidates[1], candidates[2]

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
