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
class GbestABCConfig:
    food_number: int = 30
    max_cycles: int = 300
    limit: int = 50
    gbest_weight: float = 1.0
    seed: Optional[int] = None
    improvement_tolerance: float = 1e-12


class GbestArtificialBeeColony:
    """
    Gbest-guided ABC baseline.

    The update equation extends the standard ABC neighbor search with a global
    best attraction term, which is a widely used comparison baseline in ABC
    improvement studies.
    """

    def __init__(
        self,
        objective: ObjectiveFunction,
        bounds: Bounds,
        config: Optional[GbestABCConfig] = None,
    ) -> None:
        if not bounds:
            raise ValueError("bounds must not be empty")

        self.objective = objective
        self.bounds = list(bounds)
        self.dimension = len(self.bounds)
        self.config = config or GbestABCConfig()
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
            metadata={"algorithm": "Gbest-ABC"},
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
            candidate = self._generate_candidate(index, onlooker=False)
            self._greedy_selection(index, candidate)

    def _onlooker_bee_phase(self) -> None:
        probabilities = selection_probabilities(self.evaluations_cache)
        selected = 0
        index = 0
        while selected < self.config.food_number:
            if self.random.random() < probabilities[index]:
                candidate = self._generate_candidate(index, onlooker=True)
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

    def _generate_candidate(self, index: int, onlooker: bool) -> List[float]:
        current = self.food_sources[index]
        partner = self.food_sources[self._random_partner(index)]
        candidate = current[:]

        change_count = 2 if onlooker and self.dimension > 1 else 1
        dimensions = list(range(self.dimension))
        self.random.shuffle(dimensions)

        for dim in dimensions[:change_count]:
            phi = self.random.uniform(-1.0, 1.0)
            psi = self.random.uniform(0.0, 1.0) * self.config.gbest_weight
            if onlooker:
                psi *= 1.2

            candidate[dim] = (
                current[dim]
                + phi * (current[dim] - partner[dim])
                + psi * (self.best_position[dim] - current[dim])
            )
            candidate[dim] = clip_value(candidate[dim], self.bounds[dim])

        return candidate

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

    def _random_partner(self, index: int) -> int:
        partner = self.random.randrange(self.config.food_number)
        while partner == index:
            partner = self.random.randrange(self.config.food_number)
        return partner
