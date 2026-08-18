from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence


CURRENT_DIR = Path(__file__).resolve().parent
PARENT_DIR = CURRENT_DIR.parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))
if str(PARENT_DIR) not in sys.path:
    sys.path.insert(0, str(PARENT_DIR))

from run_algorithm_comparison import (  # noqa: E402
    DEFAULT_SCENARIOS,
    build_algorithm_registry,
    build_dataset_problem_spec,
)


DEFAULT_ALGORITHMS = ["ABC", "Gbest-ABC", "MABC", "DE", "GWO", "HHO", "SAES-ABC"]


@dataclass
class SpeedRecord:
    scenario: str
    problem: str
    algorithm: str
    repeat: int
    seed: int
    final_best: float
    first_best_cycle: int
    first_best_eval_estimate: int
    time_to_best_estimated_seconds: float
    runtime_seconds: float
    cycle_count: int
    convergence_history: List[float]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run UAV dataset experiments focused on convergence and speed to best schedule."
    )
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=list(DEFAULT_SCENARIOS.keys()),
        help="Dataset scenarios to run: D1 D2 D3 D4 D5.",
    )
    parser.add_argument(
        "--algorithms",
        nargs="+",
        default=DEFAULT_ALGORITHMS,
        help="Algorithms to run.",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=30,
        help="Independent repeated runs for each scenario-algorithm pair.",
    )
    parser.add_argument(
        "--base-seed",
        type=int,
        default=2026,
        help="Base random seed. Run seed is base_seed + scenario_index * 100 + repeat.",
    )
    parser.add_argument(
        "--output-prefix",
        default="dataset_convergence_speed",
        help="Prefix for output files in code/AlgorithmComparison.",
    )
    parser.add_argument(
        "--hit-tolerance",
        type=float,
        default=1e-10,
        help="Tolerance for detecting the first cycle that reaches the final best value.",
    )
    return parser.parse_args()


def result_best_value(result: Any) -> float:
    if hasattr(result, "best_evaluation"):
        return float(result.best_evaluation.value)
    return float(result.best_value)


def result_history(result: Any, final_best: float) -> List[float]:
    history = getattr(result, "convergence_history", None)
    if not history:
        return [final_best]
    return [float(value) for value in history]


def first_hit_cycle(history: Sequence[float], final_best: float, tolerance: float) -> int:
    threshold = final_best + tolerance * max(1.0, abs(final_best))
    for cycle, value in enumerate(history):
        if value <= threshold:
            return cycle
    return max(0, len(history) - 1)


def estimated_speed_metrics(
    result: Any,
    history: Sequence[float],
    final_best: float,
    runtime_seconds: float,
    tolerance: float,
) -> tuple[int, int, float]:
    cycle = first_hit_cycle(history, final_best, tolerance)
    max_cycle = max(1, len(history) - 1)
    ratio = min(1.0, cycle / float(max_cycle))
    evaluations = int(getattr(result, "evaluations", 0))
    eval_estimate = int(round(evaluations * ratio))
    time_to_best_estimate = runtime_seconds * ratio
    return cycle, eval_estimate, time_to_best_estimate


def run_experiment(
    scenarios: Iterable[str],
    algorithms: Sequence[str],
    repeats: int,
    base_seed: int,
    hit_tolerance: float,
) -> List[SpeedRecord]:
    records: List[SpeedRecord] = []
    selected_algorithms = set(algorithms)

    for scenario_index, scenario_id in enumerate(scenarios):
        normalized = scenario_id.upper()
        spec = build_dataset_problem_spec(normalized)

        for repeat in range(repeats):
            seed = base_seed + scenario_index * 100 + repeat
            registry = build_algorithm_registry(spec.objective, spec.bounds, seed)

            for algorithm_name in algorithms:
                if algorithm_name not in registry:
                    raise ValueError(f"unsupported algorithm: {algorithm_name}")

            for algorithm_name, builder in registry.items():
                if algorithm_name not in selected_algorithms:
                    continue

                optimizer = builder()
                start = time.perf_counter()
                result = optimizer.optimize()
                runtime_seconds = time.perf_counter() - start

                final_best = result_best_value(result)
                history = result_history(result, final_best)
                first_cycle, eval_estimate, time_to_best = estimated_speed_metrics(
                    result=result,
                    history=history,
                    final_best=final_best,
                    runtime_seconds=runtime_seconds,
                    tolerance=hit_tolerance,
                )

                records.append(
                    SpeedRecord(
                        scenario=normalized,
                        problem=spec.name,
                        algorithm=algorithm_name,
                        repeat=repeat + 1,
                        seed=seed,
                        final_best=final_best,
                        first_best_cycle=first_cycle,
                        first_best_eval_estimate=eval_estimate,
                        time_to_best_estimated_seconds=time_to_best,
                        runtime_seconds=runtime_seconds,
                        cycle_count=max(0, len(history) - 1),
                        convergence_history=history,
                    )
                )

                print(
                    f"[{normalized}] repeat={repeat + 1}/{repeats} "
                    f"{algorithm_name:10s} best={final_best:.6f} "
                    f"hit_cycle={first_cycle} time_to_best_est={time_to_best:.3f}s"
                )

    return records


def write_raw_csv(records: Sequence[SpeedRecord], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "scenario",
                "problem",
                "algorithm",
                "repeat",
                "seed",
                "final_best",
                "first_best_cycle",
                "first_best_eval_estimate",
                "time_to_best_estimated_seconds",
                "runtime_seconds",
                "cycle_count",
                "convergence_history_json",
            ]
        )
        for record in records:
            writer.writerow(
                [
                    record.scenario,
                    record.problem,
                    record.algorithm,
                    record.repeat,
                    record.seed,
                    f"{record.final_best:.10f}",
                    record.first_best_cycle,
                    record.first_best_eval_estimate,
                    f"{record.time_to_best_estimated_seconds:.6f}",
                    f"{record.runtime_seconds:.6f}",
                    record.cycle_count,
                    json.dumps(record.convergence_history, ensure_ascii=False),
                ]
            )


def build_summary_rows(records: Sequence[SpeedRecord]) -> List[Dict[str, Any]]:
    grouped: Dict[tuple[str, str], List[SpeedRecord]] = {}
    for record in records:
        grouped.setdefault((record.scenario, record.algorithm), []).append(record)

    rows: List[Dict[str, Any]] = []
    for (scenario, algorithm), group in sorted(grouped.items()):
        final_best = [record.final_best for record in group]
        hit_cycles = [record.first_best_cycle for record in group]
        hit_evals = [record.first_best_eval_estimate for record in group]
        hit_times = [record.time_to_best_estimated_seconds for record in group]
        runtimes = [record.runtime_seconds for record in group]

        rows.append(
            {
                "scenario": scenario,
                "algorithm": algorithm,
                "runs": len(group),
                "best_min": min(final_best),
                "best_mean": statistics.mean(final_best),
                "best_std": statistics.stdev(final_best) if len(group) > 1 else 0.0,
                "first_best_cycle_mean": statistics.mean(hit_cycles),
                "first_best_cycle_std": statistics.stdev(hit_cycles) if len(group) > 1 else 0.0,
                "first_best_eval_mean": statistics.mean(hit_evals),
                "time_to_best_estimated_mean": statistics.mean(hit_times),
                "time_to_best_estimated_std": statistics.stdev(hit_times) if len(group) > 1 else 0.0,
                "runtime_mean": statistics.mean(runtimes),
            }
        )
    return rows


def write_summary_csv(rows: Sequence[Dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "scenario",
                "algorithm",
                "runs",
                "best_min",
                "best_mean",
                "best_std",
                "first_best_cycle_mean",
                "first_best_cycle_std",
                "first_best_eval_mean",
                "time_to_best_estimated_mean",
                "time_to_best_estimated_std",
                "runtime_mean",
            ]
        )
        for row in rows:
            writer.writerow(
                [
                    row["scenario"],
                    row["algorithm"],
                    row["runs"],
                    f"{row['best_min']:.10f}",
                    f"{row['best_mean']:.10f}",
                    f"{row['best_std']:.10f}",
                    f"{row['first_best_cycle_mean']:.4f}",
                    f"{row['first_best_cycle_std']:.4f}",
                    f"{row['first_best_eval_mean']:.2f}",
                    f"{row['time_to_best_estimated_mean']:.6f}",
                    f"{row['time_to_best_estimated_std']:.6f}",
                    f"{row['runtime_mean']:.6f}",
                ]
            )


def write_convergence_csv(records: Sequence[SpeedRecord], output_path: Path) -> None:
    grouped: Dict[tuple[str, str, int], List[float]] = {}
    for record in records:
        for cycle, value in enumerate(record.convergence_history):
            grouped.setdefault((record.scenario, record.algorithm, cycle), []).append(value)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["scenario", "algorithm", "cycle", "mean_best", "min_best", "max_best"])
        for (scenario, algorithm, cycle), values in sorted(grouped.items()):
            writer.writerow(
                [
                    scenario,
                    algorithm,
                    cycle,
                    f"{statistics.mean(values):.10f}",
                    f"{min(values):.10f}",
                    f"{max(values):.10f}",
                ]
            )


def write_convergence_runs_csv(records: Sequence[SpeedRecord], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "scenario",
                "problem",
                "algorithm",
                "repeat",
                "seed",
                "cycle",
                "best_value",
                "is_first_best_cycle",
            ]
        )
        for record in records:
            for cycle, value in enumerate(record.convergence_history):
                writer.writerow(
                    [
                        record.scenario,
                        record.problem,
                        record.algorithm,
                        record.repeat,
                        record.seed,
                        cycle,
                        f"{value:.10f}",
                        int(cycle == record.first_best_cycle),
                    ]
                )


def write_summary_markdown(rows: Sequence[Dict[str, Any]], output_path: Path) -> None:
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(row["scenario"], []).append(row)

    lines = [
        "# UAV dataset convergence and speed results",
        "",
        "Only convergence quality and speed to the final best schedule are reported.",
        "",
    ]
    for scenario, scenario_rows in grouped.items():
        lines.append(f"## {scenario}")
        lines.append("")
        lines.append(
            "| Algorithm | Runs | Best(min) | Best(mean) | Std | First Best Cycle(mean) | Time To Best Est.(mean s) | Runtime(mean s) |"
        )
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for row in scenario_rows:
            lines.append(
                "| {algorithm} | {runs} | {best_min:.6f} | {best_mean:.6f} | "
                "{best_std:.6f} | {first_best_cycle_mean:.2f} | "
                "{time_to_best_estimated_mean:.4f} | {runtime_mean:.4f} |".format(**row)
            )
        lines.append("")

    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    records = run_experiment(
        scenarios=args.scenarios,
        algorithms=args.algorithms,
        repeats=args.repeats,
        base_seed=args.base_seed,
        hit_tolerance=args.hit_tolerance,
    )

    raw_path = CURRENT_DIR / f"{args.output_prefix}_raw.csv"
    summary_path = CURRENT_DIR / f"{args.output_prefix}_summary.csv"
    convergence_path = CURRENT_DIR / f"{args.output_prefix}_convergence.csv"
    convergence_runs_path = CURRENT_DIR / f"{args.output_prefix}_convergence_runs.csv"
    markdown_path = CURRENT_DIR / f"{args.output_prefix}_summary.md"

    write_raw_csv(records, raw_path)
    summary_rows = build_summary_rows(records)
    write_summary_csv(summary_rows, summary_path)
    write_convergence_csv(records, convergence_path)
    write_convergence_runs_csv(records, convergence_runs_path)
    write_summary_markdown(summary_rows, markdown_path)

    print()
    print("Saved files:")
    print(f"  Raw CSV: {raw_path}")
    print(f"  Summary CSV: {summary_path}")
    print(f"  Convergence CSV: {convergence_path}")
    print(f"  Per-run convergence CSV: {convergence_runs_path}")
    print(f"  Summary MD: {markdown_path}")


if __name__ == "__main__":
    main()
