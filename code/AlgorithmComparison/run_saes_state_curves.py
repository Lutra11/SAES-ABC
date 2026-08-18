from __future__ import annotations

import argparse
import csv
import statistics
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence


CURRENT_DIR = Path(__file__).resolve().parent
CODE_DIR = CURRENT_DIR.parent
RESULTS_DIR = CODE_DIR / "Results"
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from run_algorithm_comparison import (  # noqa: E402
    DEFAULT_SCENARIOS,
    build_algorithm_registry,
    build_dataset_problem_spec,
)


SCENARIO_ORDER = list(DEFAULT_SCENARIOS.keys())


@dataclass
class StateCurveRecord:
    scenario: str
    problem: str
    repeat: int
    seed: int
    generation: int
    cycle: int
    state: str
    best_value_after_generation: float
    diversity_Dg: float
    improvement_rate_Rg: float
    stagnation_Sg: int
    feasible_ratio_Fg: float


@dataclass
class RepeatSummaryRecord:
    scenario: str
    problem: str
    repeat: int
    seed: int
    final_best: float
    runtime_seconds: float
    evaluations: int
    exploration_cycles: int
    balance_cycles: int
    exploitation_cycles: int
    restart_cycles: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export SAES-ABC D^g/R^g/S^g/F^g state curves for a dataset scenario."
    )
    parser.add_argument(
        "--scenario",
        default="D5",
        choices=SCENARIO_ORDER,
        help="Dataset scenario id, default is D5.",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=30,
        help="Independent repeated runs.",
    )
    parser.add_argument(
        "--base-seed",
        type=int,
        default=2026,
        help="Base seed aligned with the main dataset experiments.",
    )
    parser.add_argument(
        "--max-cycles",
        type=int,
        default=None,
        help="Optional override for the SAES-ABC iteration budget.",
    )
    parser.add_argument(
        "--output-prefix",
        default="saes_d5_state_curves",
        help="Prefix for exported CSV files.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(RESULTS_DIR),
        help="Directory for exported CSV files.",
    )
    return parser.parse_args()


def build_run_seed(base_seed: int, scenario_id: str, repeat_index: int) -> int:
    normalized = scenario_id.upper()
    if normalized not in DEFAULT_SCENARIOS:
        raise ValueError(f"unsupported scenario id: {scenario_id}")
    scenario_index = SCENARIO_ORDER.index(normalized)
    return base_seed + scenario_index * 100 + repeat_index


def build_saes_optimizer(scenario_id: str, seed: int, max_cycles: int | None) -> tuple[str, Any]:
    spec = build_dataset_problem_spec(scenario_id)
    registry = build_algorithm_registry(spec.objective, spec.bounds, seed)
    optimizer = registry["SAES-ABC"]()
    if max_cycles is not None:
        optimizer.config.max_cycles = max_cycles
    return spec.name, optimizer


def extract_state_curve_records(
    scenario_id: str,
    problem_name: str,
    repeat: int,
    seed: int,
    result: Any,
) -> List[StateCurveRecord]:
    metrics_history = list(getattr(result, "metrics_history", []) or [])
    state_history = list(getattr(result, "state_history", []) or [])
    best_history = list(getattr(result, "convergence_history", []) or [])

    if not metrics_history or not state_history:
        raise ValueError("SAES-ABC result does not contain state metrics history.")
    if len(metrics_history) != len(state_history):
        raise ValueError("metrics_history and state_history length mismatch.")

    records: List[StateCurveRecord] = []
    for cycle, (metrics, state) in enumerate(zip(metrics_history, state_history)):
        if len(best_history) == len(metrics_history) + 1:
            best_value = float(best_history[cycle + 1])
        elif len(best_history) == len(metrics_history):
            best_value = float(best_history[cycle])
        else:
            best_value = float(getattr(result, "best_value"))

        records.append(
            StateCurveRecord(
                scenario=scenario_id.upper(),
                problem=problem_name,
                repeat=repeat,
                seed=seed,
                generation=cycle + 1,
                cycle=cycle,
                state=str(state),
                best_value_after_generation=best_value,
                diversity_Dg=float(metrics.diversity),
                improvement_rate_Rg=float(metrics.improvement_rate),
                stagnation_Sg=int(metrics.stagnation_cycles),
                feasible_ratio_Fg=float(metrics.feasible_ratio),
            )
        )
    return records


def run_state_curve_experiment(
    scenario_id: str,
    repeats: int,
    base_seed: int,
    max_cycles: int | None,
) -> tuple[List[StateCurveRecord], List[RepeatSummaryRecord]]:
    all_curve_records: List[StateCurveRecord] = []
    repeat_summaries: List[RepeatSummaryRecord] = []

    for repeat_index in range(repeats):
        repeat = repeat_index + 1
        seed = build_run_seed(base_seed, scenario_id, repeat_index)
        problem_name, optimizer = build_saes_optimizer(scenario_id, seed, max_cycles)

        start = time.perf_counter()
        result = optimizer.optimize()
        runtime_seconds = time.perf_counter() - start

        curve_records = extract_state_curve_records(
            scenario_id=scenario_id,
            problem_name=problem_name,
            repeat=repeat,
            seed=seed,
            result=result,
        )
        all_curve_records.extend(curve_records)

        state_counts = Counter(getattr(result, "state_history", []) or [])
        repeat_summaries.append(
            RepeatSummaryRecord(
                scenario=scenario_id.upper(),
                problem=problem_name,
                repeat=repeat,
                seed=seed,
                final_best=float(getattr(result, "best_value")),
                runtime_seconds=runtime_seconds,
                evaluations=int(getattr(result, "evaluations", 0)),
                exploration_cycles=int(state_counts.get("exploration", 0)),
                balance_cycles=int(state_counts.get("balance", 0)),
                exploitation_cycles=int(state_counts.get("exploitation", 0)),
                restart_cycles=int(state_counts.get("restart", 0)),
            )
        )

        print(
            f"[{scenario_id.upper()}] repeat={repeat}/{repeats} seed={seed} "
            f"final_best={float(getattr(result, 'best_value')):.6f} "
            f"runtime={runtime_seconds:.3f}s"
        )

    return all_curve_records, repeat_summaries


def write_raw_csv(records: Sequence[StateCurveRecord], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "scenario",
                "problem",
                "repeat",
                "seed",
                "generation",
                "cycle",
                "state",
                "best_value_after_generation",
                "diversity_Dg",
                "improvement_rate_Rg",
                "stagnation_Sg",
                "feasible_ratio_Fg",
            ]
        )
        for record in records:
            writer.writerow(
                [
                    record.scenario,
                    record.problem,
                    record.repeat,
                    record.seed,
                    record.generation,
                    record.cycle,
                    record.state,
                    f"{record.best_value_after_generation:.10f}",
                    f"{record.diversity_Dg:.10f}",
                    f"{record.improvement_rate_Rg:.10f}",
                    record.stagnation_Sg,
                    f"{record.feasible_ratio_Fg:.10f}",
                ]
            )


def write_repeat_summary_csv(records: Sequence[RepeatSummaryRecord], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "scenario",
                "problem",
                "repeat",
                "seed",
                "final_best",
                "runtime_seconds",
                "evaluations",
                "exploration_cycles",
                "balance_cycles",
                "exploitation_cycles",
                "restart_cycles",
            ]
        )
        for record in records:
            writer.writerow(
                [
                    record.scenario,
                    record.problem,
                    record.repeat,
                    record.seed,
                    f"{record.final_best:.10f}",
                    f"{record.runtime_seconds:.6f}",
                    record.evaluations,
                    record.exploration_cycles,
                    record.balance_cycles,
                    record.exploitation_cycles,
                    record.restart_cycles,
                ]
            )


def build_generation_summary_rows(
    curve_records: Sequence[StateCurveRecord],
    repeat_records: Sequence[RepeatSummaryRecord],
) -> List[Dict[str, float | int | str]]:
    grouped: Dict[int, List[StateCurveRecord]] = {}
    for record in curve_records:
        grouped.setdefault(record.generation, []).append(record)

    run_count = max(1, len(repeat_records))
    rows: List[Dict[str, float | int | str]] = []
    for generation in sorted(grouped):
        group = grouped[generation]
        state_counts = Counter(record.state for record in group)

        diversity_values = [record.diversity_Dg for record in group]
        improvement_values = [record.improvement_rate_Rg for record in group]
        stagnation_values = [record.stagnation_Sg for record in group]
        feasible_values = [record.feasible_ratio_Fg for record in group]
        best_values = [record.best_value_after_generation for record in group]

        rows.append(
            {
                "scenario": group[0].scenario,
                "problem": group[0].problem,
                "runs": run_count,
                "generation": generation,
                "cycle": generation - 1,
                "best_value_mean": statistics.mean(best_values),
                "best_value_std": statistics.stdev(best_values) if len(best_values) > 1 else 0.0,
                "diversity_Dg_mean": statistics.mean(diversity_values),
                "diversity_Dg_std": statistics.stdev(diversity_values) if len(diversity_values) > 1 else 0.0,
                "improvement_rate_Rg_mean": statistics.mean(improvement_values),
                "improvement_rate_Rg_std": statistics.stdev(improvement_values) if len(improvement_values) > 1 else 0.0,
                "stagnation_Sg_mean": statistics.mean(stagnation_values),
                "stagnation_Sg_std": statistics.stdev(stagnation_values) if len(stagnation_values) > 1 else 0.0,
                "feasible_ratio_Fg_mean": statistics.mean(feasible_values),
                "feasible_ratio_Fg_std": statistics.stdev(feasible_values) if len(feasible_values) > 1 else 0.0,
                "exploration_ratio": state_counts.get("exploration", 0) / float(run_count),
                "balance_ratio": state_counts.get("balance", 0) / float(run_count),
                "exploitation_ratio": state_counts.get("exploitation", 0) / float(run_count),
                "restart_ratio": state_counts.get("restart", 0) / float(run_count),
            }
        )
    return rows


def write_generation_summary_csv(
    rows: Sequence[Dict[str, float | int | str]],
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "scenario",
                "problem",
                "runs",
                "generation",
                "cycle",
                "best_value_mean",
                "best_value_std",
                "diversity_Dg_mean",
                "diversity_Dg_std",
                "improvement_rate_Rg_mean",
                "improvement_rate_Rg_std",
                "stagnation_Sg_mean",
                "stagnation_Sg_std",
                "feasible_ratio_Fg_mean",
                "feasible_ratio_Fg_std",
                "exploration_ratio",
                "balance_ratio",
                "exploitation_ratio",
                "restart_ratio",
            ]
        )
        for row in rows:
            writer.writerow(
                [
                    row["scenario"],
                    row["problem"],
                    row["runs"],
                    row["generation"],
                    row["cycle"],
                    f"{float(row['best_value_mean']):.10f}",
                    f"{float(row['best_value_std']):.10f}",
                    f"{float(row['diversity_Dg_mean']):.10f}",
                    f"{float(row['diversity_Dg_std']):.10f}",
                    f"{float(row['improvement_rate_Rg_mean']):.10f}",
                    f"{float(row['improvement_rate_Rg_std']):.10f}",
                    f"{float(row['stagnation_Sg_mean']):.10f}",
                    f"{float(row['stagnation_Sg_std']):.10f}",
                    f"{float(row['feasible_ratio_Fg_mean']):.10f}",
                    f"{float(row['feasible_ratio_Fg_std']):.10f}",
                    f"{float(row['exploration_ratio']):.10f}",
                    f"{float(row['balance_ratio']):.10f}",
                    f"{float(row['exploitation_ratio']):.10f}",
                    f"{float(row['restart_ratio']):.10f}",
                ]
            )


def main() -> None:
    args = parse_args()
    curve_records, repeat_records = run_state_curve_experiment(
        scenario_id=args.scenario,
        repeats=args.repeats,
        base_seed=args.base_seed,
        max_cycles=args.max_cycles,
    )

    output_dir = Path(args.output_dir).resolve()
    raw_path = output_dir / f"{args.output_prefix}_raw.csv"
    repeat_summary_path = output_dir / f"{args.output_prefix}_repeat_summary.csv"
    generation_summary_path = output_dir / f"{args.output_prefix}_summary.csv"

    write_raw_csv(curve_records, raw_path)
    write_repeat_summary_csv(repeat_records, repeat_summary_path)
    summary_rows = build_generation_summary_rows(curve_records, repeat_records)
    write_generation_summary_csv(summary_rows, generation_summary_path)

    print()
    print("Saved files:")
    print(f"  Raw curves CSV: {raw_path}")
    print(f"  Repeat summary CSV: {repeat_summary_path}")
    print(f"  Generation summary CSV: {generation_summary_path}")


if __name__ == "__main__":
    main()
