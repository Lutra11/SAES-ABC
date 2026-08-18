from __future__ import annotations

from typing import Optional, Sequence

from saes_abc import (
    SAESArtificialBeeColony,
    SearchState,
    StateMetrics,
    Vector,
)


class FixedBalanceSAES(SAESArtificialBeeColony):
    """Removes state identification and always uses the balance operator."""

    def _determine_state(self, metrics: StateMetrics) -> SearchState:
        return SearchState.BALANCE


class NoFeasibleRatioFeedbackSAES(SAESArtificialBeeColony):
    """Keeps state switching but removes feasible-ratio information."""

    def _compute_state_metrics(self) -> StateMetrics:
        metrics = super()._compute_state_metrics()
        return StateMetrics(
            diversity=metrics.diversity,
            improvement_rate=metrics.improvement_rate,
            stagnation_cycles=metrics.stagnation_cycles,
            feasible_ratio=1.0,
        )


class RandomScoutRestartSAES(SAESArtificialBeeColony):
    """Replaces directed restart with the standard random scout restart."""

    def _directed_restart(self, indices: Optional[Sequence[int]] = None) -> None:
        if indices is None:
            restart_count = max(1, int(round(self.config.restart_ratio * self.config.food_number)))
            ranked = sorted(
                range(self.config.food_number),
                key=lambda idx: (self.trial_counters[idx], self.evaluations_cache[idx].value),
                reverse=True,
            )
            best_index = self._best_index()
            indices = [idx for idx in ranked if idx != best_index][:restart_count]

        for index in indices:
            candidate = [self._random_in_range(low, high) for low, high in self.bounds]
            evaluation = self._evaluate(candidate)
            self.food_sources[index] = candidate
            self.evaluations_cache[index] = evaluation
            self.fitness[index] = self._calculate_fitness(evaluation.value)
            self.trial_counters[index] = 0
            self._update_global_best(candidate, evaluation)


class SingleCandidateSAES(SAESArtificialBeeColony):
    """Removes the state-dependent candidate portfolio."""

    def _generate_portfolio_candidate(
        self,
        index: int,
        state: SearchState,
        phase: str,
    ):
        candidate = self._generate_candidate(index, state, phase)
        return candidate, self._evaluate(candidate)


class NoEliteLearningSAES(SAESArtificialBeeColony):
    """Removes elite-learning and best-refinement phases."""

    def _best_refinement_phase(self, state: SearchState) -> None:
        return None

    def _elite_learning_phase(self, state: SearchState) -> None:
        return None


class NoRestartStateSAES(SAESArtificialBeeColony):
    """Retains scout handling but prevents the population-level restart state."""

    def _determine_state(self, metrics: StateMetrics) -> SearchState:
        state = super()._determine_state(metrics)
        return SearchState.BALANCE if state == SearchState.RESTART else state


ABLATION_VARIANTS = {
    "Full": SAESArtificialBeeColony,
    "w/o-State": FixedBalanceSAES,
    "w/o-FeasibleRatio": NoFeasibleRatioFeedbackSAES,
    "w/o-DirectedRestart": RandomScoutRestartSAES,
    "w/o-CandidatePool": SingleCandidateSAES,
    "w/o-EliteLearning": NoEliteLearningSAES,
    "w/o-RestartState": NoRestartStateSAES,
}

