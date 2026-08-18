from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple


Vector = List[float]
Bounds = Sequence[Tuple[float, float]]
ObjectiveFunction = Callable[[Sequence[float]], float]


@dataclass
class ABCConfig:
    food_number: int = 20
    max_cycles: int = 300
    limit: int = 50
    seed: Optional[int] = None


@dataclass
class OptimizationResult:
    best_position: Vector
    best_value: float
    convergence_history: List[float]
    evaluations: int


class ArtificialBeeColony:
    """
    Basic Artificial Bee Colony (ABC) algorithm for minimization problems.

    This implementation follows the classic ABC workflow:
    1. Initialize food sources.
    2. Employed bee phase.
    3. Onlooker bee phase.
    4. Scout bee phase.
    5. Memorize the best solution.
    """

    def __init__(
        self,
        objective: ObjectiveFunction,
        bounds: Bounds,
        config: Optional[ABCConfig] = None,
    ) -> None:
        if not bounds:
            raise ValueError("bounds must not be empty")

        self.objective = objective
        self.bounds = list(bounds)
        self.dimension = len(bounds)
        self.config = config or ABCConfig()
        self.random = random.Random(self.config.seed)

        if self.config.food_number < 2:
            raise ValueError("food_number must be at least 2")
        if self.config.max_cycles <= 0:
            raise ValueError("max_cycles must be positive")
        if self.config.limit <= 0:
            raise ValueError("limit must be positive")

        self.food_sources: List[Vector] = []
        self.values: List[float] = []
        self.fitness: List[float] = []
        self.trial_counters: List[int] = []
        self.evaluations = 0

    def optimize(self) -> OptimizationResult:
        self._initialize()

        best_index = self._best_index()
        best_position = self.food_sources[best_index][:]
        best_value = self.values[best_index]
        history = [best_value]

        for _ in range(self.config.max_cycles):
            self._employed_bee_phase()
            self._onlooker_bee_phase()
            self._scout_bee_phase()

            current_best_index = self._best_index()
            current_best_value = self.values[current_best_index]
            if current_best_value < best_value:
                best_value = current_best_value
                best_position = self.food_sources[current_best_index][:]

            history.append(best_value)

        return OptimizationResult(
            best_position=best_position,
            best_value=best_value,
            convergence_history=history,
            evaluations=self.evaluations,
        )

    def _initialize(self) -> None:
        self.food_sources = []
        self.values = []
        self.fitness = []
        self.trial_counters = []
        self.evaluations = 0

        for _ in range(self.config.food_number):
            source = [self._random_in_range(low, high) for low, high in self.bounds]
            value = self._evaluate(source)
            self.food_sources.append(source)
            self.values.append(value)
            self.fitness.append(self._calculate_fitness(value))
            self.trial_counters.append(0)

    def _employed_bee_phase(self) -> None:
        for i in range(self.config.food_number):
            candidate = self._generate_candidate(i)
            self._greedy_selection(i, candidate)

    def _onlooker_bee_phase(self) -> None:
        probabilities = self._selection_probabilities()
        selected = 0
        i = 0

        while selected < self.config.food_number:
            if self.random.random() < probabilities[i]:
                candidate = self._generate_candidate(i)
                self._greedy_selection(i, candidate)
                selected += 1
            i = (i + 1) % self.config.food_number

    def _scout_bee_phase(self) -> None:
        for i in range(self.config.food_number):
            if self.trial_counters[i] >= self.config.limit:
                source = [self._random_in_range(low, high) for low, high in self.bounds]
                value = self._evaluate(source)
                self.food_sources[i] = source
                self.values[i] = value
                self.fitness[i] = self._calculate_fitness(value)
                self.trial_counters[i] = 0

    def _generate_candidate(self, index: int) -> Vector:
        candidate = self.food_sources[index][:]
        partner_index = self._random_partner(index)
        dimension_index = self.random.randrange(self.dimension)

        phi = self.random.uniform(-1.0, 1.0)
        current_value = self.food_sources[index][dimension_index]
        partner_value = self.food_sources[partner_index][dimension_index]

        candidate[dimension_index] = current_value + phi * (current_value - partner_value)
        candidate[dimension_index] = self._clip_to_bounds(
            candidate[dimension_index],
            self.bounds[dimension_index],
        )
        return candidate

    def _greedy_selection(self, index: int, candidate: Vector) -> None:
        candidate_value = self._evaluate(candidate)
        candidate_fitness = self._calculate_fitness(candidate_value)

        if candidate_value < self.values[index]:
            self.food_sources[index] = candidate
            self.values[index] = candidate_value
            self.fitness[index] = candidate_fitness
            self.trial_counters[index] = 0
        else:
            self.trial_counters[index] += 1

    def _selection_probabilities(self) -> List[float]:
        total_fitness = sum(self.fitness)
        if total_fitness == 0.0:
            uniform_probability = 1.0 / self.config.food_number
            return [uniform_probability] * self.config.food_number
        return [fit / total_fitness for fit in self.fitness]

    def _best_index(self) -> int:
        return min(range(self.config.food_number), key=lambda i: self.values[i])

    def _random_partner(self, index: int) -> int:
        partner = self.random.randrange(self.config.food_number)
        while partner == index:
            partner = self.random.randrange(self.config.food_number)
        return partner

    def _evaluate(self, solution: Sequence[float]) -> float:
        self.evaluations += 1
        return float(self.objective(solution))

    @staticmethod
    def _calculate_fitness(value: float) -> float:
        if value >= 0.0:
            return 1.0 / (1.0 + value)
        return 1.0 + abs(value)

    def _random_in_range(self, low: float, high: float) -> float:
        return self.random.uniform(low, high)

    @staticmethod
    def _clip_to_bounds(value: float, bound: Tuple[float, float]) -> float:
        low, high = bound
        return max(low, min(value, high))


def sphere(x: Sequence[float]) -> float:
    return sum(value * value for value in x)


def rastrigin(x: Sequence[float]) -> float:
    return 10.0 * len(x) + sum(
        value * value - 10.0 * math.cos(2.0 * math.pi * value) for value in x
    )


if __name__ == "__main__":
    config = ABCConfig(food_number=20, max_cycles=200, limit=40, seed=42)
    bounds = [(-5.12, 5.12)] * 10

    abc = ArtificialBeeColony(objective=sphere, bounds=bounds, config=config)
    result = abc.optimize()

    print("Best value:", result.best_value)
    print("Best position:", result.best_position)
    print("Evaluations:", result.evaluations)
