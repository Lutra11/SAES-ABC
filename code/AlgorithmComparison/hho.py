from __future__ import annotations

import math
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
        mean_position,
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
        mean_position,
        random_vector,
    )


@dataclass
class HHOConfig:
    population_size: int = 30
    max_cycles: int = 300
    seed: Optional[int] = None
    improvement_tolerance: float = 1e-12


class HarrisHawksOptimizer:
    def __init__(
        self,
        objective: ObjectiveFunction,
        bounds: Bounds,
        config: Optional[HHOConfig] = None,
    ) -> None:
        if not bounds:
            raise ValueError("bounds must not be empty")

        self.objective = objective
        self.bounds = list(bounds)
        self.dimension = len(self.bounds)
        self.config = config or HHOConfig()
        self.random = random.Random(self.config.seed)

        self.population: List[List[float]] = []
        self.evaluations_cache: List[SolutionEvaluation] = []
        self.evaluations = 0

    def optimize(self) -> OptimizationResult:
        self._initialize()
        history = [self.best_evaluation.value]

        for cycle in range(self.config.max_cycles):
            rabbit_position = self.best_position[:]
            rabbit_evaluation = self.best_evaluation
            mean_hawk = mean_position(self.population)
            energy_factor = 2.0 * (1.0 - cycle / float(max(1, self.config.max_cycles)))

            for index, current in enumerate(self.population):
                current_evaluation = self.evaluations_cache[index]
                candidate, evaluation = self._update_hawk(
                    current=current,
                    current_evaluation=current_evaluation,
                    rabbit_position=rabbit_position,
                    rabbit_evaluation=rabbit_evaluation,
                    mean_hawk=mean_hawk,
                    energy_factor=energy_factor,
                )

                if greedy_better(
                    evaluation,
                    current_evaluation,
                    tolerance=self.config.improvement_tolerance,
                ):
                    self.population[index] = candidate
                    self.evaluations_cache[index] = evaluation
                    self._update_global_best(candidate, evaluation)

            history.append(self.best_evaluation.value)

        return OptimizationResult(
            best_position=self.best_position[:],
            best_evaluation=self.best_evaluation,
            convergence_history=history,
            evaluations=self.evaluations,
            metadata={"algorithm": "HHO"},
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

    def _update_hawk(
        self,
        current: List[float],
        current_evaluation: SolutionEvaluation,
        rabbit_position: List[float],
        rabbit_evaluation: SolutionEvaluation,
        mean_hawk: List[float],
        energy_factor: float,
    ) -> tuple[List[float], SolutionEvaluation]:
        e0 = 2.0 * self.random.random() - 1.0
        escaping_energy = energy_factor * e0
        q = self.random.random()
        r = self.random.random()

        if abs(escaping_energy) >= 1.0:
            candidate = self._exploration_move(current, rabbit_position, mean_hawk, q)
            return candidate, self._evaluate(candidate)

        jump_strength = 2.0 * (1.0 - self.random.random())
        if r >= 0.5 and abs(escaping_energy) >= 0.5:
            candidate = self._soft_besiege(current, rabbit_position, escaping_energy, jump_strength)
            return candidate, self._evaluate(candidate)

        if r >= 0.5 and abs(escaping_energy) < 0.5:
            candidate = self._hard_besiege(current, rabbit_position, escaping_energy)
            return candidate, self._evaluate(candidate)

        if r < 0.5 and abs(escaping_energy) >= 0.5:
            base = self._soft_besiege(current, rabbit_position, escaping_energy, jump_strength)
            return self._rapid_dive(base, current_evaluation, rabbit_position, rabbit_evaluation)

        base = self._hard_besiege_with_mean(current, rabbit_position, mean_hawk, escaping_energy, jump_strength)
        return self._rapid_dive(base, current_evaluation, rabbit_position, rabbit_evaluation)

    def _exploration_move(
        self,
        current: List[float],
        rabbit_position: List[float],
        mean_hawk: List[float],
        q: float,
    ) -> List[float]:
        if q >= 0.5:
            random_hawk = self.population[self.random.randrange(self.config.population_size)]
            candidate = []
            for dim, bound in enumerate(self.bounds):
                value = random_hawk[dim] - self.random.random() * abs(
                    random_hawk[dim] - 2.0 * self.random.random() * current[dim]
                )
                candidate.append(clip_value(value, bound))
            return candidate

        random_site = random_vector(self.bounds, self.random)
        candidate = []
        for dim, bound in enumerate(self.bounds):
            value = (
                rabbit_position[dim]
                - mean_hawk[dim]
                - self.random.random() * abs(random_site[dim] - current[dim])
            )
            candidate.append(clip_value(value, bound))
        return candidate

    def _soft_besiege(
        self,
        current: List[float],
        rabbit_position: List[float],
        escaping_energy: float,
        jump_strength: float,
    ) -> List[float]:
        candidate = []
        for dim, bound in enumerate(self.bounds):
            value = rabbit_position[dim] - escaping_energy * abs(
                jump_strength * rabbit_position[dim] - current[dim]
            )
            candidate.append(clip_value(value, bound))
        return candidate

    def _hard_besiege(
        self,
        current: List[float],
        rabbit_position: List[float],
        escaping_energy: float,
    ) -> List[float]:
        candidate = []
        for dim, bound in enumerate(self.bounds):
            value = rabbit_position[dim] - escaping_energy * abs(rabbit_position[dim] - current[dim])
            candidate.append(clip_value(value, bound))
        return candidate

    def _hard_besiege_with_mean(
        self,
        current: List[float],
        rabbit_position: List[float],
        mean_hawk: List[float],
        escaping_energy: float,
        jump_strength: float,
    ) -> List[float]:
        candidate = []
        for dim, bound in enumerate(self.bounds):
            value = rabbit_position[dim] - escaping_energy * abs(
                jump_strength * rabbit_position[dim] - mean_hawk[dim]
            )
            candidate.append(clip_value(value, bound))
        return candidate

    def _rapid_dive(
        self,
        base_candidate: List[float],
        current_evaluation: SolutionEvaluation,
        rabbit_position: List[float],
        rabbit_evaluation: SolutionEvaluation,
    ) -> tuple[List[float], SolutionEvaluation]:
        base_evaluation = self._evaluate(base_candidate)
        if greedy_better(base_evaluation, current_evaluation, tolerance=self.config.improvement_tolerance):
            return base_candidate, base_evaluation

        dive_candidate = []
        levy_step = self._levy_flight()
        for dim, bound in enumerate(self.bounds):
            span = bound[1] - bound[0]
            perturbation = 0.01 * levy_step * self.random.uniform(-1.0, 1.0) * span
            value = base_candidate[dim] + perturbation + 0.005 * (rabbit_position[dim] - base_candidate[dim])
            dive_candidate.append(clip_value(value, bound))

        dive_evaluation = self._evaluate(dive_candidate)
        if greedy_better(dive_evaluation, current_evaluation, tolerance=self.config.improvement_tolerance):
            return dive_candidate, dive_evaluation

        return base_candidate, base_evaluation

    def _levy_flight(self, beta: float = 1.5) -> float:
        sigma = (
            math.gamma(1.0 + beta)
            * math.sin(math.pi * beta / 2.0)
            / (math.gamma((1.0 + beta) / 2.0) * beta * 2.0 ** ((beta - 1.0) / 2.0))
        ) ** (1.0 / beta)
        u = self.random.gauss(0.0, sigma)
        v = self.random.gauss(0.0, 1.0)
        return u / (abs(v) ** (1.0 / beta) + 1e-12)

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
