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
        selection_probabilities,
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
        selection_probabilities,
    )


@dataclass
class MABCConfig:
    food_number: int = 30
    max_cycles: int = 300
    limit: int = 50
    mutation_factor: float = 0.6
    crossover_rate: float = 0.85
    best_weight: float = 0.4
    seed: Optional[int] = None
    improvement_tolerance: float = 1e-12


class ModifiedArtificialBeeColony:
    """
    Representative MABC baseline.

    This version keeps the ABC framework, but uses a DE-style best-guided
    mutation/crossover operator in the onlooker phase, which is a common way
    to build modified ABC comparison baselines.
    """

    def __init__(
        self,
        objective: ObjectiveFunction,
        bounds: Bounds,
        config: Optional[MABCConfig] = None,
    ) -> None:
        if not bounds:
            raise ValueError("bounds must not be empty")

        self.objective = objective
        self.bounds = list(bounds)
        self.dimension = len(self.bounds)
        self.config = config or MABCConfig()
        self.random = random.Random(self.config.seed)

        self.food_sources: List[List[float]] = []
        self.evaluations_cache: List[SolutionEvaluation] = []
        self.trial_counters: List[int] = []
        self.evaluations = 0

    def optimize(self) -> OptimizationResult:
        self._initialize()
        history = [self.best_evaluation.value]

        for _ in range(self.config.max_cycles):
            self._employed_bee_phase()
            self._onlooker_bee_phase()
            self._scout_bee_phase()
            history.append(self.best_evaluation.value)

        return OptimizationResult(
            best_position=self.best_position[:],
            best_evaluation=self.best_evaluation,
            convergence_history=history,
            evaluations=self.evaluations,
            metadata={"algorithm": "MABC"},
        )

    def _initialize(self) -> None:
        self.food_sources = []
        self.evaluations_cache = []
        self.trial_counters = []
        self.evaluations = 0
        self.best_position = []
        self.best_evaluation = SolutionEvaluation(value=float("inf"))

        for _ in range(self.config.food_number):
            source = random_vector(self.bounds, self.random)
            evaluation = self._evaluate(source)
            self.food_sources.append(source)
            self.evaluations_cache.append(evaluation)
            self.trial_counters.append(0)
            self._update_global_best(source, evaluation)

    def _employed_bee_phase(self) -> None:
        for index in range(self.config.food_number):
            candidate = self._generate_employed_candidate(index)
            self._greedy_selection(index, candidate)

    def _onlooker_bee_phase(self) -> None:
        probabilities = selection_probabilities(self.evaluations_cache)
        selected = 0
        index = 0
        while selected < self.config.food_number:
            if self.random.random() < probabilities[index]:
                candidate = self._generate_onlooker_candidate(index)
                self._greedy_selection(index, candidate)
                selected += 1
            index = (index + 1) % self.config.food_number

    def _scout_bee_phase(self) -> None:
        for index, trials in enumerate(self.trial_counters):
            if trials >= self.config.limit and self.food_sources[index] != self.best_position:
                source = random_vector(self.bounds, self.random)
                evaluation = self._evaluate(source)
                self.food_sources[index] = source
                self.evaluations_cache[index] = evaluation
                self.trial_counters[index] = 0
                self._update_global_best(source, evaluation)

    def _generate_employed_candidate(self, index: int) -> List[float]:
        current = self.food_sources[index]
        partner = self.food_sources[self._random_distinct(index)]
        candidate = current[:]
        dimension = self.random.randrange(self.dimension)
        phi = self.random.uniform(-1.0, 1.0)
        psi = self.random.uniform(0.0, self.config.best_weight)
        candidate[dimension] = (
            current[dimension]
            + phi * (current[dimension] - partner[dimension])
            + psi * (self.best_position[dimension] - current[dimension])
        )
        candidate[dimension] = clip_value(candidate[dimension], self.bounds[dimension])
        return candidate

    def _generate_onlooker_candidate(self, index: int) -> List[float]:
        current = self.food_sources[index]
        r1, r2 = self._random_pair(exclude=index)
        x1 = self.food_sources[r1]
        x2 = self.food_sources[r2]

        mutant = []
        for dim, bound in enumerate(self.bounds):
            value = (
                self.best_position[dim]
                + self.config.mutation_factor * (x1[dim] - x2[dim])
                + self.config.best_weight * (self.best_position[dim] - current[dim])
            )
            mutant.append(clip_value(value, bound))

        trial = current[:]
        j_rand = self.random.randrange(self.dimension)
        for dim in range(self.dimension):
            if self.random.random() < self.config.crossover_rate or dim == j_rand:
                trial[dim] = mutant[dim]
        return trial

    def _greedy_selection(self, index: int, candidate: List[float]) -> None:
        evaluation = self._evaluate(candidate)
        if greedy_better(
            evaluation,
            self.evaluations_cache[index],
            tolerance=self.config.improvement_tolerance,
        ):
            self.food_sources[index] = candidate
            self.evaluations_cache[index] = evaluation
            self.trial_counters[index] = 0
            self._update_global_best(candidate, evaluation)
        else:
            self.trial_counters[index] += 1

    def _update_global_best(self, position: List[float], evaluation: SolutionEvaluation) -> None:
        if greedy_better(
            evaluation,
            self.best_evaluation,
            tolerance=self.config.improvement_tolerance,
        ):
            self.best_position = position[:]
            self.best_evaluation = evaluation

    def _evaluate(self, position: List[float]) -> SolutionEvaluation:
        self.evaluations += 1
        return evaluate_objective(self.objective, position)

    def _random_distinct(self, index: int) -> int:
        candidate = self.random.randrange(self.config.food_number)
        while candidate == index:
            candidate = self.random.randrange(self.config.food_number)
        return candidate

    def _random_pair(self, exclude: int) -> tuple[int, int]:
        candidates = list(range(self.config.food_number))
        candidates.remove(exclude)
        self.random.shuffle(candidates)
        return candidates[0], candidates[1]
