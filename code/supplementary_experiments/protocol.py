from __future__ import annotations

import csv
import json
import math
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Sequence

from saes_abc import SolutionEvaluation


@dataclass
class ExperimentRecord:
    experiment: str
    scenario: str
    algorithm: str
    variant: str
    repeat: int
    seed: int
    best_value: float
    raw_objective: float
    penalty: float
    feasible: int
    runtime_seconds: float
    optimizer_evaluations: int
    objective_evaluations: int
    metadata: Dict[str, Any]


class BudgetedObjective:
    """Caps real objective calls while allowing an optimizer to terminate normally.

    Calls beyond the cap return +inf. The optimizer therefore retains the best
    solution found before the shared evaluation budget was exhausted. Runtime
    after exhaustion must not be interpreted as fixed-budget runtime; the
    `objective_evaluations` field is the fairness variable for this protocol.
    """

    def __init__(self, objective: Callable[[Sequence[float]], Any], max_evaluations: int | None):
        self.objective = objective
        self.max_evaluations = max_evaluations
        self.calls = 0

    def __call__(self, position: Sequence[float]) -> Any:
        if self.max_evaluations is not None and self.calls >= self.max_evaluations:
            return SolutionEvaluation(
                value=math.inf,
                feasible=False,
                penalty=math.inf,
                raw_objective=math.inf,
                context={"budget_exhausted": True},
            )
        self.calls += 1
        return self.objective(position)


def normalize_optimizer_result(result: Any) -> tuple[float, float, float, int, int, Dict[str, Any]]:
    if hasattr(result, "best_evaluation"):
        evaluation = result.best_evaluation
        context = dict(getattr(evaluation, "context", {}) or {})
        extra: Dict[str, Any] = {}
        for key in (
            "total_weighted_deviation",
            "total_weighted_lateness",
            "total_weighted_earliness",
            "emergency_deviation",
            "total_violation",
            "pad_count",
        ):
            if key in context and isinstance(context[key], (int, float)):
                extra[key] = float(context[key])
        if hasattr(result, "state_history"):
            counts: Dict[str, int] = {}
            for state in result.state_history:
                counts[state] = counts.get(state, 0) + 1
            extra["state_counts"] = counts
        return (
            float(evaluation.value),
            float(evaluation.raw_objective if evaluation.raw_objective is not None else evaluation.value),
            float(evaluation.penalty),
            int(bool(evaluation.feasible)),
            int(getattr(result, "evaluations", 0)),
            extra,
        )
    best_value = float(result.best_value)
    return best_value, best_value, 0.0, 1, int(getattr(result, "evaluations", 0)), {}


def execute_optimizer(
    *,
    experiment: str,
    scenario: str,
    algorithm: str,
    variant: str,
    repeat: int,
    seed: int,
    optimizer_builder: Callable[[Callable[[Sequence[float]], Any]], Any],
    objective: Callable[[Sequence[float]], Any],
    evaluation_budget: int | None,
    metadata: Mapping[str, Any] | None = None,
) -> ExperimentRecord:
    budgeted = BudgetedObjective(objective, evaluation_budget)
    optimizer = optimizer_builder(budgeted)
    start = time.perf_counter()
    result = optimizer.optimize()
    runtime = time.perf_counter() - start
    best, raw, penalty, feasible, evaluations, extra = normalize_optimizer_result(result)
    return ExperimentRecord(
        experiment=experiment,
        scenario=scenario,
        algorithm=algorithm,
        variant=variant,
        repeat=repeat,
        seed=seed,
        best_value=best,
        raw_objective=raw,
        penalty=penalty,
        feasible=feasible,
        runtime_seconds=runtime,
        optimizer_evaluations=evaluations,
        objective_evaluations=budgeted.calls,
        metadata={**dict(metadata or {}), **extra},
    )


def write_records(records: Iterable[ExperimentRecord], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "experiment",
                "scenario",
                "algorithm",
                "variant",
                "repeat",
                "seed",
                "best_value",
                "raw_objective",
                "penalty",
                "feasible",
                "runtime_seconds",
                "optimizer_evaluations",
                "objective_evaluations",
                "metadata_json",
            ],
        )
        writer.writeheader()
        for record in records:
            row = asdict(record)
            metadata = row.pop("metadata")
            row["metadata_json"] = json.dumps(metadata, ensure_ascii=False, sort_keys=True)
            writer.writerow(row)


def summarize_records(records: Sequence[ExperimentRecord]) -> List[Dict[str, Any]]:
    grouped: Dict[tuple[str, str, str, str], List[ExperimentRecord]] = {}
    for record in records:
        key = (record.experiment, record.scenario, record.algorithm, record.variant)
        grouped.setdefault(key, []).append(record)

    rows: List[Dict[str, Any]] = []
    for key, group in sorted(grouped.items()):
        best = [item.best_value for item in group]
        raw = [item.raw_objective for item in group]
        penalty = [item.penalty for item in group]
        runtime = [item.runtime_seconds for item in group]
        rows.append(
            {
                "experiment": key[0],
                "scenario": key[1],
                "algorithm": key[2],
                "variant": key[3],
                "runs": len(group),
                "best_min": min(best),
                "best_mean": statistics.mean(best),
                "best_std": statistics.stdev(best) if len(best) > 1 else 0.0,
                "raw_mean": statistics.mean(raw),
                "penalty_mean": statistics.mean(penalty),
                "feasible_rate": statistics.mean(item.feasible for item in group),
                "runtime_mean": statistics.mean(runtime),
                "objective_evaluations_mean": statistics.mean(item.objective_evaluations for item in group),
            }
        )
    return rows


def write_summary(rows: Sequence[Mapping[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def canonical_random_keys(permutation: Sequence[int]) -> List[float]:
    n = len(permutation)
    if n == 0:
        return []
    if n == 1:
        return [0.5]
    keys = [0.0] * n
    for rank, task_index in enumerate(permutation):
        keys[task_index] = rank / float(n - 1)
    return keys

