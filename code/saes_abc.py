from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union


Vector = List[float]
Bounds = Sequence[Tuple[float, float]]


@dataclass
class SolutionEvaluation:
    value: float
    feasible: bool = True
    penalty: float = 0.0
    raw_objective: Optional[float] = None
    context: Dict[str, Any] = field(default_factory=dict)


ObjectiveOutput = Union[float, SolutionEvaluation]
ObjectiveFunction = Callable[[Sequence[float]], ObjectiveOutput]


class SearchState(str, Enum):
    EXPLORATION = "exploration"
    BALANCE = "balance"
    EXPLOITATION = "exploitation"
    RESTART = "restart"


@dataclass
class SAESABCConfig:
    food_number: int = 30
    max_cycles: int = 300
    limit: int = 50
    seed: Optional[int] = None
    improvement_window: int = 5
    improvement_threshold: float = 1e-4
    diversity_high_threshold: float = 0.22
    diversity_low_threshold: float = 0.06
    feasible_ratio_threshold: float = 0.35
    stagnation_threshold: int = 20
    exploration_scale: float = 1.2
    balance_scale: float = 0.8
    exploitation_scale: float = 0.35
    best_guidance: float = 0.55
    restart_ratio: float = 0.25
    restart_noise: float = 0.15
    elite_ratio: float = 0.2
    improvement_tolerance: float = 1e-12
    restart_warmup_cycles: int = 30
    local_refine_scale: float = 0.025
    max_exploration_dimensions: int = 4
    max_balance_dimensions: int = 3
    max_exploitation_dimensions: int = 2
    significant_improvement_ratio: float = 1e-4
    employed_candidate_pool: int = 3
    onlooker_candidate_pool: int = 4
    elite_learning_ratio: float = 0.1
    elite_learning_noise: float = 0.015
    long_jump_scale: float = 0.25


@dataclass
class StateMetrics:
    diversity: float
    improvement_rate: float
    stagnation_cycles: int
    feasible_ratio: float


@dataclass
class SAESABCResult:
    best_position: Vector
    best_evaluation: SolutionEvaluation
    convergence_history: List[float]
    state_history: List[str]
    metrics_history: List[StateMetrics]
    evaluations: int

    @property
    def best_value(self) -> float:
        return self.best_evaluation.value


class SAESArtificialBeeColony:
    """
    State-aware exploration-exploitation switching Artificial Bee Colony.

    The implementation is designed for paper experiments and supports:
    1. State identification via diversity, improvement rate, stagnation cycles,
       and feasible-solution ratio.
    2. State-specific search operators for exploration, balance, and exploitation.
    3. Directed restart instead of fully random scout reinitialization.
    """

    def __init__(
        self,
        objective: ObjectiveFunction,
        bounds: Bounds,
        config: Optional[SAESABCConfig] = None,
    ) -> None:
        if not bounds:
            raise ValueError("bounds must not be empty")

        self.objective = objective
        self.bounds = list(bounds)
        self.dimension = len(self.bounds)
        self.config = config or SAESABCConfig()
        self.random = random.Random(self.config.seed)
        self.random_key_mode = all(
            abs(low) <= 1e-12 and abs(high - 1.0) <= 1e-12
            for low, high in self.bounds
        )

        if self.config.food_number < 2:
            raise ValueError("food_number must be at least 2")
        if self.config.max_cycles <= 0:
            raise ValueError("max_cycles must be positive")
        if self.config.limit <= 0:
            raise ValueError("limit must be positive")
        if self.config.improvement_window <= 0:
            raise ValueError("improvement_window must be positive")
        if not 0.0 < self.config.restart_ratio <= 1.0:
            raise ValueError("restart_ratio must be in (0, 1]")
        if not 0.0 < self.config.elite_ratio <= 1.0:
            raise ValueError("elite_ratio must be in (0, 1]")

        self.food_sources: List[Vector] = []
        self.evaluations_cache: List[SolutionEvaluation] = []
        self.fitness: List[float] = []
        self.trial_counters: List[int] = []
        self.evaluations = 0

        self.best_position: Vector = []
        self.best_evaluation = SolutionEvaluation(value=math.inf)
        self.best_history: List[float] = []
        self.metrics_history: List[StateMetrics] = []
        self.state_history: List[str] = []
        self.stagnation_cycles = 0
        self._improved_in_cycle = False
        self.current_cycle = 0

    def optimize(self) -> SAESABCResult:
        self._initialize()

        for cycle in range(self.config.max_cycles):
            self.current_cycle = cycle
            self._improved_in_cycle = False
            metrics = self._compute_state_metrics()
            state = self._determine_state(metrics)
            self.metrics_history.append(metrics)
            self.state_history.append(state.value)
            search_state = state

            if state == SearchState.RESTART:
                self._directed_restart()
                if metrics.feasible_ratio >= 0.9:
                    search_state = SearchState.EXPLORATION
                else:
                    search_state = SearchState.BALANCE

            self._employed_bee_phase(search_state)
            self._onlooker_bee_phase(search_state)
            self._best_refinement_phase(search_state)
            self._elite_learning_phase(search_state)
            self._scout_bee_phase()

            if self._improved_in_cycle:
                self.stagnation_cycles = 0
            else:
                self.stagnation_cycles += 1

            self.best_history.append(self.best_evaluation.value)

        return SAESABCResult(
            best_position=self.best_position[:],
            best_evaluation=self.best_evaluation,
            convergence_history=self.best_history[:],
            state_history=self.state_history[:],
            metrics_history=self.metrics_history[:],
            evaluations=self.evaluations,
        )

    def _initialize(self) -> None:
        self.food_sources = []
        self.evaluations_cache = []
        self.fitness = []
        self.trial_counters = []
        self.evaluations = 0
        self.best_position = []
        self.best_evaluation = SolutionEvaluation(value=math.inf)
        self.best_history = []
        self.metrics_history = []
        self.state_history = []
        self.stagnation_cycles = 0
        self.current_cycle = 0

        for _ in range(self.config.food_number):
            source = [self._random_in_range(low, high) for low, high in self.bounds]
            evaluation = self._evaluate(source)
            self.food_sources.append(source)
            self.evaluations_cache.append(evaluation)
            self.fitness.append(self._calculate_fitness(evaluation.value))
            self.trial_counters.append(0)
            self._update_global_best(source, evaluation)

        self.best_history.append(self.best_evaluation.value)

    def _employed_bee_phase(self, state: SearchState) -> None:
        for index in range(self.config.food_number):
            candidate, candidate_evaluation = self._generate_portfolio_candidate(
                index,
                state,
                phase="employed",
            )
            self._greedy_selection(index, candidate, candidate_evaluation)

    def _onlooker_bee_phase(self, state: SearchState) -> None:
        probabilities = self._selection_probabilities()
        selected = 0
        index = 0

        while selected < self.config.food_number:
            if self.random.random() < probabilities[index]:
                candidate, candidate_evaluation = self._generate_portfolio_candidate(
                    index,
                    state,
                    phase="onlooker",
                )
                self._greedy_selection(index, candidate, candidate_evaluation)
                selected += 1
            index = (index + 1) % self.config.food_number

    def _scout_bee_phase(self) -> None:
        exhausted_indices = [
            index
            for index, trials in enumerate(self.trial_counters)
            if trials >= self.config.limit and self.food_sources[index] != self.best_position
        ]
        if exhausted_indices:
            self._directed_restart(exhausted_indices)

    def _generate_candidate(self, index: int, state: SearchState, phase: str) -> Vector:
        current = self.food_sources[index]
        partner_index = self._random_partner(index)
        partner = self.food_sources[partner_index]
        peer_index = self._random_partner(index, forbidden={partner_index})
        peer = self.food_sources[peer_index]
        best = self.best_position
        elite = self._select_elite_source(exclude=index)

        candidate = current[:]
        dimensions = self._select_dimensions(state, phase)
        phase_boost = 1.1 if phase == "onlooker" else 1.0
        progress = self._progress_ratio()

        if state == SearchState.EXPLOITATION and phase == "onlooker":
            crossover_rate = 0.35 + 0.2 * (1.0 - progress)
            mutation_factor = 0.45 + 0.15 * (1.0 - progress)
            forced_dimension = self.random.randrange(self.dimension)

            for dim, bound in enumerate(self.bounds):
                mutant = (
                    best[dim]
                    + mutation_factor * (elite[dim] - partner[dim])
                    + 0.2 * (best[dim] - current[dim])
                )
                if self.random.random() < crossover_rate or dim == forced_dimension:
                    candidate[dim] = self._clip_to_bounds(mutant, bound)
            return candidate

        for dim in dimensions:
            span = self.bounds[dim][1] - self.bounds[dim][0]

            if state == SearchState.EXPLORATION:
                explore_scale = self.config.exploration_scale * (1.0 - 0.35 * progress) * phase_boost
                phi = self.random.uniform(-0.9, 0.9) * explore_scale
                gamma = self.random.uniform(-0.6, 0.6) * explore_scale
                psi = self.random.uniform(0.0, 0.3) * (1.0 - progress) if phase == "onlooker" else 0.0
                noise = self.random.gauss(0.0, 1.0) * 0.02 * (1.0 - 0.5 * progress) * span
                candidate[dim] = (
                    current[dim]
                    + phi * (current[dim] - partner[dim])
                    + gamma * (elite[dim] - peer[dim])
                    + psi * (best[dim] - current[dim])
                    + noise
                )
            elif state == SearchState.BALANCE:
                balance_scale = self.config.balance_scale * (0.8 - 0.3 * progress)
                phi = self.random.uniform(-0.7, 0.7) * balance_scale
                psi = self.random.uniform(0.35, 0.9) * self.config.best_guidance * phase_boost
                eta = self.random.uniform(0.1, 0.5) * (1.0 - 0.4 * progress)
                candidate[dim] = (
                    current[dim]
                    + phi * (current[dim] - partner[dim])
                    + psi * (best[dim] - current[dim])
                    + eta * (elite[dim] - current[dim])
                )
            else:
                if phase == "onlooker":
                    exploit_scale = max(0.15, 0.5 * self.config.exploitation_scale)
                    mutant = (
                        best[dim]
                        + exploit_scale * (elite[dim] - partner[dim])
                        + 0.35 * (best[dim] - current[dim])
                    )
                    candidate[dim] = mutant
                else:
                    psi = self.random.uniform(0.45, 1.0) * phase_boost
                    eta = self.random.uniform(0.0, 0.25)
                    candidate[dim] = (
                        current[dim]
                        + psi * (best[dim] - current[dim])
                        + eta * (elite[dim] - current[dim])
                    )

            candidate[dim] = self._clip_to_bounds(candidate[dim], self.bounds[dim])

        return candidate

    def _generate_portfolio_candidate(
        self,
        index: int,
        state: SearchState,
        phase: str,
    ) -> Tuple[Vector, SolutionEvaluation]:
        candidate_pool = [self._generate_candidate(index, state, phase)]
        stagnation_pressure = self._stagnation_pressure()
        feasible_ratio = self._current_feasible_ratio()

        if state == SearchState.EXPLORATION:
            if phase == "onlooker" or stagnation_pressure >= 0.35 or not self.random_key_mode:
                candidate_pool.append(self._generate_long_jump_candidate(index, phase))
        elif state == SearchState.BALANCE:
            candidate_pool.append(self._generate_balance_alternative_candidate(index, phase))
            if not self.random_key_mode:
                candidate_pool.append(self._generate_long_jump_candidate(index, phase))
            elif phase == "onlooker" or stagnation_pressure >= 0.4:
                candidate_pool.append(self._generate_intensified_candidate(index, state))
        else:
            if self.random_key_mode:
                candidate_pool.append(self._generate_intensified_candidate(index, state))
                if stagnation_pressure >= 0.3:
                    candidate_pool.append(self._generate_escape_candidate(index, feasible_ratio))
                candidate_pool.append(self._generate_best_neighborhood_candidate(index))
            else:
                candidate_pool.append(self._generate_balance_alternative_candidate(index, phase))
                candidate_pool.append(self._generate_long_jump_candidate(index, phase))
                if phase == "onlooker" or stagnation_pressure >= 0.2:
                    candidate_pool.append(self._generate_escape_candidate(index, feasible_ratio))

        if state == SearchState.BALANCE and stagnation_pressure >= 0.45:
            candidate_pool.append(self._generate_escape_candidate(index, feasible_ratio))

        pool_limit = (
            self.config.onlooker_candidate_pool
            if phase == "onlooker"
            else self.config.employed_candidate_pool
        )
        candidate_pool = candidate_pool[: max(1, pool_limit)]

        best_candidate = candidate_pool[0]
        best_evaluation = self._evaluate(best_candidate)
        for candidate in candidate_pool[1:]:
            evaluation = self._evaluate(candidate)
            if evaluation.value + self.config.improvement_tolerance < best_evaluation.value:
                best_candidate = candidate
                best_evaluation = evaluation

        return best_candidate, best_evaluation

    def _generate_long_jump_candidate(self, index: int, phase: str) -> Vector:
        current = self.food_sources[index]
        best = self.best_position
        elite = self._select_elite_source(exclude=index)
        candidate = current[:]
        progress = self._progress_ratio()
        stagnation_pressure = self._stagnation_pressure()
        if self.random_key_mode:
            dimension_limit = min(self.dimension, max(2, self.config.max_exploration_dimensions))
        else:
            dimension_limit = min(self.dimension, max(4, self.config.max_exploration_dimensions + 1))
        dimensions = list(range(self.dimension))
        self.random.shuffle(dimensions)

        for dim in dimensions[:dimension_limit]:
            span = self.bounds[dim][1] - self.bounds[dim][0]
            heavy_tail = math.tan(math.pi * (self.random.random() - 0.5))
            alpha = 0.3 + 0.35 * stagnation_pressure
            beta = 0.15 + 0.2 * (1.0 - progress)
            jump = (
                current[dim]
                + alpha * (best[dim] - current[dim])
                + beta * (elite[dim] - current[dim])
                + heavy_tail * self.config.long_jump_scale * (0.65 - 0.35 * progress) * span
            )
            if phase == "onlooker":
                jump += 0.08 * (best[dim] - elite[dim])
            candidate[dim] = self._clip_to_bounds(jump, self.bounds[dim])

        return candidate

    def _generate_balance_alternative_candidate(self, index: int, phase: str) -> Vector:
        current = self.food_sources[index]
        partner = self.food_sources[self._random_partner(index)]
        peer = self.food_sources[self._random_partner(index)]
        best = self.best_position
        elite = self._select_elite_source(exclude=index)
        candidate = current[:]
        dimensions = self._select_dimensions(SearchState.BALANCE, phase)

        for dim in dimensions:
            phi = self.random.uniform(-0.45, 0.45)
            psi = self.random.uniform(0.45, 1.0) * self.config.best_guidance
            eta = self.random.uniform(0.1, 0.4)
            candidate[dim] = (
                current[dim]
                + phi * (current[dim] - partner[dim])
                + psi * (best[dim] - current[dim])
                + eta * (elite[dim] - peer[dim])
            )
            candidate[dim] = self._clip_to_bounds(candidate[dim], self.bounds[dim])

        return candidate

    def _generate_intensified_candidate(self, index: int, state: SearchState) -> Vector:
        current = self.food_sources[index]
        best = self.best_position
        elite = self._select_elite_source(exclude=index)
        partner = self.food_sources[self._random_partner(index)]
        candidate = best[:]
        progress = self._progress_ratio()
        local_scale = max(1e-5, self.config.local_refine_scale * (0.6 - 0.25 * progress))
        dimensions = self._select_dimensions(SearchState.EXPLOITATION, phase="refine")

        for dim in dimensions:
            span = self.bounds[dim][1] - self.bounds[dim][0]
            differential = elite[dim] - partner[dim]
            attraction = best[dim] - current[dim]
            candidate[dim] = (
                best[dim]
                + 0.18 * differential
                + 0.12 * attraction
                + self.random.gauss(0.0, 1.0) * local_scale * span
            )
            if state == SearchState.BALANCE:
                candidate[dim] = 0.7 * candidate[dim] + 0.3 * current[dim]
            candidate[dim] = self._clip_to_bounds(candidate[dim], self.bounds[dim])

        return candidate

    def _generate_best_neighborhood_candidate(self, index: int) -> Vector:
        current = self.food_sources[index]
        best = self.best_position
        elite = self._select_elite_source(exclude=index)
        candidate = best[:]
        progress = self._progress_ratio()
        stagnation_pressure = self._stagnation_pressure()
        dimensions = self._select_dimensions(SearchState.EXPLOITATION, phase="refine")

        for dim in dimensions:
            span = self.bounds[dim][1] - self.bounds[dim][0]
            center = 0.72 * best[dim] + 0.18 * elite[dim] + 0.10 * current[dim]
            perturbation = self.random.gauss(0.0, 1.0) * self.config.local_refine_scale * (0.4 - 0.2 * progress) * span
            if stagnation_pressure >= 0.6:
                perturbation += (
                    math.tan(math.pi * (self.random.random() - 0.5))
                    * self.config.local_refine_scale
                    * 0.25
                    * span
                )
            candidate[dim] = self._clip_to_bounds(center + perturbation, self.bounds[dim])

        return candidate

    def _generate_escape_candidate(self, index: int, feasible_ratio: float) -> Vector:
        best = self.best_position
        elite = self._select_elite_source(exclude=index)
        partner = self.food_sources[self._random_partner(index)]
        if feasible_ratio >= 0.95:
            return self._build_opposition_restart_candidate(best, elite)
        return self._build_differential_restart_candidate(best, elite, partner)

    def _greedy_selection(
        self,
        index: int,
        candidate: Vector,
        candidate_evaluation: Optional[SolutionEvaluation] = None,
    ) -> None:
        if candidate_evaluation is None:
            candidate_evaluation = self._evaluate(candidate)
        candidate_fitness = self._calculate_fitness(candidate_evaluation.value)

        if candidate_evaluation.value + self.config.improvement_tolerance < self.evaluations_cache[index].value:
            self.food_sources[index] = candidate
            self.evaluations_cache[index] = candidate_evaluation
            self.fitness[index] = candidate_fitness
            self.trial_counters[index] = 0
            self._update_global_best(candidate, candidate_evaluation)
        else:
            self.trial_counters[index] += 1

    def _compute_state_metrics(self) -> StateMetrics:
        diversity = self._population_diversity()
        improvement_rate = self._improvement_rate()
        feasible_count = sum(1 for evaluation in self.evaluations_cache if evaluation.feasible)
        feasible_ratio = feasible_count / float(self.config.food_number)
        return StateMetrics(
            diversity=diversity,
            improvement_rate=improvement_rate,
            stagnation_cycles=self.stagnation_cycles,
            feasible_ratio=feasible_ratio,
        )

    def _determine_state(self, metrics: StateMetrics) -> SearchState:
        restart_ready = self.current_cycle >= self.config.restart_warmup_cycles
        warmup_ratio = 0.25 if self.random_key_mode else 0.45
        warmup_cycles = max(10, int(round(warmup_ratio * self.config.max_cycles)))
        restart_condition = (
            restart_ready
            and metrics.stagnation_cycles >= self.config.stagnation_threshold
            and metrics.diversity <= self.config.diversity_low_threshold
            and metrics.improvement_rate < max(self.config.improvement_threshold * 5.0, 1e-6)
        )

        if restart_condition:
            return SearchState.RESTART

        if (
            metrics.diversity >= self.config.diversity_high_threshold
            and self.current_cycle < warmup_cycles
        ):
            return SearchState.EXPLORATION

        if (
            metrics.diversity <= self.config.diversity_low_threshold
            and metrics.feasible_ratio >= self.config.feasible_ratio_threshold
            and (self.random_key_mode or self.current_cycle >= warmup_cycles)
        ):
            return SearchState.EXPLOITATION

        return SearchState.BALANCE

    def _directed_restart(self, indices: Optional[Sequence[int]] = None) -> None:
        if indices is None:
            restart_count = max(1, int(round(self.config.restart_ratio * self.config.food_number)))
            ranked = sorted(
                range(self.config.food_number),
                key=lambda idx: (self.trial_counters[idx], self.evaluations_cache[idx].value),
                reverse=True,
            )
            indices = [idx for idx in ranked if self.food_sources[idx] != self.best_position][:restart_count]

        elite_pool = self._elite_indices()
        feasible_ratio = sum(1 for evaluation in self.evaluations_cache if evaluation.feasible) / float(self.config.food_number)
        constrained_restart = feasible_ratio < 0.85
        for index in indices:
            elite_index = self.random.choice(elite_pool)
            best = self.best_position
            elite = self.food_sources[elite_index]
            peer = self.food_sources[self._random_partner(index)]

            if constrained_restart:
                candidate_options = [
                    self._build_directed_restart_candidate(best, elite, peer),
                    self._build_constrained_restart_candidate(best, elite, peer),
                ]
            else:
                candidate_options = [
                    self._build_directed_restart_candidate(best, elite, peer),
                    self._build_opposition_restart_candidate(best, elite),
                    self._build_differential_restart_candidate(best, elite, peer),
                ]

            best_candidate = candidate_options[0]
            best_evaluation = self._evaluate(best_candidate)
            for candidate in candidate_options[1:]:
                evaluation = self._evaluate(candidate)
                if evaluation.value + self.config.improvement_tolerance < best_evaluation.value:
                    best_candidate = candidate
                    best_evaluation = evaluation

            self.food_sources[index] = best_candidate
            self.evaluations_cache[index] = best_evaluation
            self.fitness[index] = self._calculate_fitness(best_evaluation.value)
            self.trial_counters[index] = 0
            self._update_global_best(best_candidate, best_evaluation)

    def _build_directed_restart_candidate(
        self,
        best: Sequence[float],
        elite: Sequence[float],
        peer: Sequence[float],
    ) -> Vector:
        candidate: Vector = []
        for dim, bound in enumerate(self.bounds):
            span = bound[1] - bound[0]
            center = 0.55 * best[dim] + 0.3 * elite[dim] + 0.15 * peer[dim]
            perturbation = self.random.uniform(-1.0, 1.0) * self.config.restart_noise * span
            candidate.append(self._clip_to_bounds(center + perturbation, bound))
        return candidate

    def _build_opposition_restart_candidate(
        self,
        best: Sequence[float],
        elite: Sequence[float],
    ) -> Vector:
        candidate: Vector = []
        for dim, bound in enumerate(self.bounds):
            low, high = bound
            span = high - low
            reference = 0.7 * best[dim] + 0.3 * elite[dim]
            opposition = low + high - reference
            perturbation = self.random.uniform(-1.0, 1.0) * self.config.restart_noise * 0.5 * span
            candidate.append(self._clip_to_bounds(opposition + perturbation, bound))
        return candidate

    def _build_differential_restart_candidate(
        self,
        best: Sequence[float],
        elite: Sequence[float],
        peer: Sequence[float],
    ) -> Vector:
        candidate: Vector = []
        scale = 0.6 + 0.3 * self.random.random()
        for dim, bound in enumerate(self.bounds):
            span = bound[1] - bound[0]
            base = 0.5 * (best[dim] + elite[dim])
            differential = scale * (elite[dim] - peer[dim])
            perturbation = self.random.gauss(0.0, 1.0) * self.config.restart_noise * 0.25 * span
            candidate.append(self._clip_to_bounds(base + differential + perturbation, bound))
        return candidate

    def _build_constrained_restart_candidate(
        self,
        best: Sequence[float],
        elite: Sequence[float],
        peer: Sequence[float],
    ) -> Vector:
        candidate: Vector = []
        for dim, bound in enumerate(self.bounds):
            span = bound[1] - bound[0]
            center = 0.72 * best[dim] + 0.2 * elite[dim] + 0.08 * peer[dim]
            perturbation = self.random.gauss(0.0, 1.0) * self.config.restart_noise * 0.15 * span
            candidate.append(self._clip_to_bounds(center + perturbation, bound))
        return candidate

    def _elite_indices(self) -> List[int]:
        elite_count = max(1, int(round(self.config.elite_ratio * self.config.food_number)))
        feasible = [
            index
            for index, evaluation in enumerate(self.evaluations_cache)
            if evaluation.feasible
        ]
        candidate_indices = feasible if feasible else list(range(self.config.food_number))
        ranked = sorted(candidate_indices, key=lambda idx: self.evaluations_cache[idx].value)
        return ranked[:elite_count]

    def _select_elite_source(self, exclude: Optional[int] = None) -> Vector:
        elite_indices = [idx for idx in self._elite_indices() if idx != exclude]
        if not elite_indices:
            elite_indices = self._elite_indices()
        elite_index = self.random.choice(elite_indices)
        return self.food_sources[elite_index]

    def _best_refinement_phase(self, state: SearchState) -> None:
        if state == SearchState.EXPLORATION or not self.best_position:
            return

        progress = self._progress_ratio()
        stagnation_pressure = self._stagnation_pressure()
        local_scale = max(1e-5, self.config.local_refine_scale * (1.0 - progress) ** 2)
        attempts = 2 if state == SearchState.EXPLOITATION else 1
        if stagnation_pressure >= 0.5:
            attempts += 1

        for attempt in range(attempts):
            elite = self._select_elite_source()
            partner_index = self._random_partner(self._best_index())
            partner = self.food_sources[partner_index]
            candidate = self.best_position[:]

            for dim in self._select_dimensions(SearchState.EXPLOITATION, phase="refine"):
                span = self.bounds[dim][1] - self.bounds[dim][0]
                if attempt == 0:
                    candidate[dim] = (
                        self.best_position[dim]
                        + self.random.gauss(0.0, 1.0) * local_scale * span
                    )
                elif attempt == 1:
                    differential = elite[dim] - partner[dim]
                    candidate[dim] = (
                        self.best_position[dim]
                        + 0.08 * differential
                        + self.random.gauss(0.0, 1.0) * 0.5 * local_scale * span
                    )
                else:
                    heavy_tail = math.tan(math.pi * (self.random.random() - 0.5))
                    candidate[dim] = (
                        self.best_position[dim]
                        + 0.06 * (elite[dim] - partner[dim])
                        + heavy_tail * 0.35 * local_scale * span
                    )
                candidate[dim] = self._clip_to_bounds(candidate[dim], self.bounds[dim])

            self._try_insert_candidate(candidate)

    def _elite_learning_phase(self, state: SearchState) -> None:
        if state == SearchState.EXPLORATION or not self.best_position:
            return

        if not self.random_key_mode and state != SearchState.EXPLOITATION:
            return

        elite_indices = self._elite_indices()
        if len(elite_indices) < 2:
            return

        learning_rounds = max(1, int(round(self.config.elite_learning_ratio * self.config.food_number)))
        if state == SearchState.BALANCE:
            learning_rounds = max(1, learning_rounds - 1)
        if not self.random_key_mode:
            learning_rounds = 1

        stagnation_pressure = self._stagnation_pressure()
        progress = self._progress_ratio()

        for round_index in range(learning_rounds):
            elite_a_index = self.random.choice(elite_indices)
            remaining = [idx for idx in elite_indices if idx != elite_a_index]
            elite_b_index = self.random.choice(remaining or elite_indices)
            partner_index = self._random_partner(elite_a_index, forbidden={elite_b_index})

            elite_a = self.food_sources[elite_a_index]
            elite_b = self.food_sources[elite_b_index]
            partner = self.food_sources[partner_index]
            candidate = self.best_position[:]

            dimensions = self._select_dimensions(SearchState.EXPLOITATION, phase="refine")
            for dim in dimensions:
                span = self.bounds[dim][1] - self.bounds[dim][0]
                noise_scale = self.config.elite_learning_noise * (1.0 + 0.6 * stagnation_pressure) * span
                candidate[dim] = (
                    0.58 * self.best_position[dim]
                    + 0.24 * elite_a[dim]
                    + 0.18 * elite_b[dim]
                    + 0.16 * (elite_a[dim] - partner[dim])
                    + self.random.gauss(0.0, 1.0) * noise_scale
                )
                if state == SearchState.BALANCE:
                    candidate[dim] = 0.85 * candidate[dim] + 0.15 * partner[dim]
                candidate[dim] = self._clip_to_bounds(candidate[dim], self.bounds[dim])

            self._try_insert_candidate(candidate)

            if round_index == 0 and stagnation_pressure >= 0.7 and progress >= 0.35:
                jump_candidate = self._build_opposition_restart_candidate(self.best_position, elite_a)
                self._try_insert_candidate(jump_candidate)

    def _population_diversity(self) -> float:
        if not self.best_position:
            return 0.0

        distance_sum = 0.0
        for source in self.food_sources:
            squared = 0.0
            for dim, value in enumerate(source):
                span = self.bounds[dim][1] - self.bounds[dim][0]
                normalized_span = span if span > 0.0 else 1.0
                diff = (value - self.best_position[dim]) / normalized_span
                squared += diff * diff
            distance_sum += math.sqrt(squared / float(self.dimension))
        return distance_sum / float(self.config.food_number)

    def _improvement_rate(self) -> float:
        if len(self.best_history) <= 1:
            return 1.0

        window = min(self.config.improvement_window, len(self.best_history) - 1)
        current = self.best_history[-1]
        previous = self.best_history[-1 - window]
        denominator = max(abs(previous), 1e-12)
        return abs(previous - current) / denominator

    def _selection_probabilities(self) -> List[float]:
        weights: List[float] = []
        for fitness, evaluation in zip(self.fitness, self.evaluations_cache):
            feasible_bonus = 1.1 if evaluation.feasible else 0.9
            weights.append(fitness * feasible_bonus)

        total_weight = sum(weights)
        if total_weight <= 0.0:
            uniform = 1.0 / float(self.config.food_number)
            return [uniform] * self.config.food_number
        return [weight / total_weight for weight in weights]

    def _select_dimensions(self, state: SearchState, phase: str = "search") -> List[int]:
        if self.dimension == 1:
            return [0]

        if state == SearchState.EXPLORATION:
            count = 1 + (1 if phase == "onlooker" and self.dimension > 1 else 0)
            if not self.random_key_mode and self.dimension > 2:
                count += 1
            count = min(count, self.config.max_exploration_dimensions, self.dimension)
        elif state == SearchState.BALANCE:
            count = 1 + (1 if phase == "onlooker" and self.dimension > 1 else 0)
            if not self.random_key_mode and self.dimension > 2:
                count += 1
            count = min(count, self.config.max_balance_dimensions, self.dimension)
        else:
            count = 1
            if phase == "refine" and self.dimension > 1:
                count = min(2, self.dimension)
            count = min(count, self.config.max_exploitation_dimensions if phase != "refine" else self.dimension)

        dimensions = list(range(self.dimension))
        self.random.shuffle(dimensions)
        return dimensions[:count]

    def _try_insert_candidate(self, candidate: Vector) -> None:
        evaluation = self._evaluate(candidate)
        worst_index = self._worst_index(exclude_best=True)
        if evaluation.value + self.config.improvement_tolerance < self.evaluations_cache[worst_index].value:
            self.food_sources[worst_index] = candidate
            self.evaluations_cache[worst_index] = evaluation
            self.fitness[worst_index] = self._calculate_fitness(evaluation.value)
            self.trial_counters[worst_index] = 0
        self._update_global_best(candidate, evaluation)

    def _evaluate(self, solution: Sequence[float]) -> SolutionEvaluation:
        self.evaluations += 1
        result = self.objective(solution)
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

    def _update_global_best(self, solution: Sequence[float], evaluation: SolutionEvaluation) -> None:
        if evaluation.value + self.config.improvement_tolerance < self.best_evaluation.value:
            previous_best = self.best_evaluation.value
            self.best_position = list(solution)
            self.best_evaluation = evaluation
            if self._is_significant_improvement(previous_best, evaluation.value):
                self._improved_in_cycle = True

    def _is_significant_improvement(self, previous: float, current: float) -> bool:
        if not math.isfinite(previous):
            return True
        improvement = previous - current
        if improvement <= self.config.improvement_tolerance:
            return False
        threshold = max(
            self.config.improvement_tolerance * 10.0,
            abs(previous) * self.config.significant_improvement_ratio,
        )
        return improvement > threshold

    def _best_index(self) -> int:
        return min(range(self.config.food_number), key=lambda idx: self.evaluations_cache[idx].value)

    def _worst_index(self, exclude_best: bool = False) -> int:
        best_index = self._best_index() if exclude_best else None
        candidates = [
            idx for idx in range(self.config.food_number)
            if best_index is None or idx != best_index
        ]
        return max(candidates, key=lambda idx: self.evaluations_cache[idx].value)

    def _random_partner(
        self,
        index: int,
        forbidden: Optional[Sequence[int]] = None,
    ) -> int:
        forbidden_set = set(forbidden or [])
        forbidden_set.add(index)
        candidates = [idx for idx in range(self.config.food_number) if idx not in forbidden_set]
        if not candidates:
            raise ValueError("no valid partner candidates available")
        return self.random.choice(candidates)

    @staticmethod
    def _calculate_fitness(value: float) -> float:
        if value >= 0.0:
            return 1.0 / (1.0 + value)
        return 1.0 + abs(value)

    def _random_in_range(self, low: float, high: float) -> float:
        return self.random.uniform(low, high)

    def _progress_ratio(self) -> float:
        if self.config.max_cycles <= 1:
            return 1.0
        return self.current_cycle / float(self.config.max_cycles - 1)

    def _stagnation_pressure(self) -> float:
        if self.config.stagnation_threshold <= 0:
            return 0.0
        return min(1.0, self.stagnation_cycles / float(self.config.stagnation_threshold))

    def _current_feasible_ratio(self) -> float:
        feasible_count = sum(1 for evaluation in self.evaluations_cache if evaluation.feasible)
        return feasible_count / float(self.config.food_number)

    @staticmethod
    def _clip_to_bounds(value: float, bound: Tuple[float, float]) -> float:
        low, high = bound
        return max(low, min(value, high))


# Canonical names aligned with the paper title use the SAES prefix.
# Backward-compatible aliases are kept so previously written scripts still run.
AESABCConfig = SAESABCConfig
AESABCResult = SAESABCResult
AESArtificialBeeColony = SAESArtificialBeeColony
AESABC = SAESArtificialBeeColony
SAESABC = SAESArtificialBeeColony


def sphere(x: Sequence[float]) -> float:
    return sum(value * value for value in x)


def rastrigin(x: Sequence[float]) -> float:
    return 10.0 * len(x) + sum(
        value * value - 10.0 * math.cos(2.0 * math.pi * value) for value in x
    )
