from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Sequence


CURRENT_DIR = Path(__file__).resolve().parent
PARENT_DIR = CURRENT_DIR.parent
if str(PARENT_DIR) not in sys.path:
    sys.path.insert(0, str(PARENT_DIR))

from abc_basic import ABCConfig, ArtificialBeeColony, rastrigin, sphere
from landing_time_window import build_urban_logistics_instance
from saes_abc import SAESABCConfig, SAESArtificialBeeColony, SolutionEvaluation
from uav_dataset_scenarios import DEFAULT_SCENARIOS, load_dataset_scenario_problem

try:
    from .de import DEConfig, DifferentialEvolution
    from .gbest_abc import GbestABCConfig, GbestArtificialBeeColony
    from .gwo import GWOConfig, GreyWolfOptimizer
    from .hho import HHOConfig, HarrisHawksOptimizer
    from .mabc import MABCConfig, ModifiedArtificialBeeColony
except ImportError:
    from de import DEConfig, DifferentialEvolution
    from gbest_abc import GbestABCConfig, GbestArtificialBeeColony
    from gwo import GWOConfig, GreyWolfOptimizer
    from hho import HHOConfig, HarrisHawksOptimizer
    from mabc import MABCConfig, ModifiedArtificialBeeColony


@dataclass
class ProblemSpec:
    name: str
    objective: Callable[[Sequence[float]], Any]
    bounds: Sequence[tuple[float, float]]
    metadata: Dict[str, Any]


@dataclass
class RunRecord:
    problem: str
    algorithm: str
    repeat: int
    seed: int
    best_value: float
    raw_objective: float
    penalty: float
    feasible: int
    evaluations: int
    runtime_seconds: float
    extra: Dict[str, Any]
    convergence_history: List[float]


def objective_value_only(objective: Callable[[Sequence[float]], Any]) -> Callable[[Sequence[float]], float]:
    def wrapped(position: Sequence[float]) -> float:
        result = objective(position)
        if isinstance(result, SolutionEvaluation):
            return result.value
        return float(result)

    return wrapped


def build_dataset_problem_spec(scenario_id: str) -> ProblemSpec:
    problem, metadata = load_dataset_scenario_problem(scenario_id)
    scenario = metadata.get("scenario", {})
    if not isinstance(scenario, dict):
        scenario = {}

    return ProblemSpec(
        name=str(metadata.get("problem_name", f"UAV-{scenario_id.upper()}")),
        objective=problem.evaluate,
        bounds=problem.bounds,
        metadata={
            "family": "uav_dataset",
            "scenario_id": scenario_id.upper(),
            "wind_case": scenario.get("wind_case"),
            "task_count": problem.task_count,
            "pad_count": problem.pad_count,
            "dynamic_ratio": scenario.get("dynamic_ratio"),
            "emergency_ratio": scenario.get("emergency_ratio"),
            "window_strength": scenario.get("window_strength"),
        },
    )


def build_problem_suite(problem_names: Iterable[str], base_seed: int) -> List[ProblemSpec]:
    specs: List[ProblemSpec] = []
    for name in problem_names:
        normalized = name.lower()
        if normalized == "sphere":
            specs.append(
                ProblemSpec(
                    name="Sphere-30D",
                    objective=sphere,
                    bounds=[(-5.12, 5.12)] * 30,
                    metadata={"family": "benchmark", "dimension": 30},
                )
            )
        elif normalized == "rastrigin":
            specs.append(
                ProblemSpec(
                    name="Rastrigin-30D",
                    objective=rastrigin,
                    bounds=[(-5.12, 5.12)] * 30,
                    metadata={"family": "benchmark", "dimension": 30},
                )
            )
        elif normalized == "landing":
            landing_problem = build_urban_logistics_instance(
                task_count=18,
                pad_count=2,
                seed=base_seed + 1000,
                dynamic_ratio=0.35,
                emergency_ratio=0.2,
            )
            specs.append(
                ProblemSpec(
                    name="UrbanLanding-18Tasks-2Pads",
                    objective=landing_problem.evaluate,
                    bounds=landing_problem.bounds,
                    metadata={
                        "family": "landing",
                        "task_count": landing_problem.task_count,
                        "pad_count": landing_problem.pad_count,
                    },
                )
            )
        elif normalized in {"dataset", "uav", "uav_dataset"}:
            for scenario_id in DEFAULT_SCENARIOS:
                specs.append(build_dataset_problem_spec(scenario_id))
        elif name.upper() in DEFAULT_SCENARIOS:
            specs.append(build_dataset_problem_spec(name.upper()))
        else:
            raise ValueError(f"unsupported problem name: {name}")
    return specs


def build_algorithm_registry(
    objective: Callable[[Sequence[float]], Any],
    bounds: Sequence[tuple[float, float]],
    seed: int,
) -> Dict[str, Callable[[], Any]]:
    numeric_objective = objective_value_only(objective)

    return {
        "ABC": lambda: ArtificialBeeColony(
            objective=numeric_objective,
            bounds=bounds,
            config=ABCConfig(food_number=30, max_cycles=300, limit=50, seed=seed),
        ),
        "Gbest-ABC": lambda: GbestArtificialBeeColony(
            objective=objective,
            bounds=bounds,
            config=GbestABCConfig(
                food_number=30,
                max_cycles=300,
                limit=50,
                gbest_weight=1.0,
                seed=seed,
            ),
        ),
        "MABC": lambda: ModifiedArtificialBeeColony(
            objective=objective,
            bounds=bounds,
            config=MABCConfig(
                food_number=30,
                max_cycles=300,
                limit=50,
                mutation_factor=0.6,
                crossover_rate=0.85,
                best_weight=0.4,
                seed=seed,
            ),
        ),
        "DE": lambda: DifferentialEvolution(
            objective=objective,
            bounds=bounds,
            config=DEConfig(
                population_size=40,
                max_cycles=300,
                mutation_factor=0.5,
                crossover_rate=0.9,
                seed=seed,
            ),
        ),
        "GWO": lambda: GreyWolfOptimizer(
            objective=objective,
            bounds=bounds,
            config=GWOConfig(population_size=30, max_cycles=300, seed=seed),
        ),
        "HHO": lambda: HarrisHawksOptimizer(
            objective=objective,
            bounds=bounds,
            config=HHOConfig(population_size=30, max_cycles=300, seed=seed),
        ),
        "SAES-ABC": lambda: SAESArtificialBeeColony(
            objective=objective,
            bounds=bounds,
            config=SAESABCConfig(
                food_number=30,
                max_cycles=300,
                limit=50,
                seed=seed,
                improvement_window=5,
                improvement_threshold=1e-4,
                diversity_high_threshold=0.22,
                diversity_low_threshold=0.06,
                feasible_ratio_threshold=0.35,
                stagnation_threshold=20,
                exploration_scale=1.2,
                balance_scale=0.8,
                exploitation_scale=0.35,
                best_guidance=0.55,
                restart_ratio=0.25,
                restart_noise=0.15,
                elite_ratio=0.2,
                long_jump_scale=0.25,
            ),
        ),
    }


def normalize_result(result: Any) -> tuple[float, float, float, int, int, Dict[str, Any]]:
    if hasattr(result, "best_evaluation"):
        evaluation = result.best_evaluation
        extra: Dict[str, Any] = {}
        context = getattr(evaluation, "context", {}) or {}
        if isinstance(context, dict):
            for key in [
                "total_weighted_deviation",
                "total_weighted_lateness",
                "total_weighted_earliness",
                "emergency_deviation",
                "total_violation",
                "pad_count",
            ]:
                if key in context and isinstance(context[key], (int, float)):
                    extra[key] = float(context[key])
        if hasattr(result, "state_history"):
            extra["state_counts"] = dict(Counter(result.state_history))
        if hasattr(result, "metrics_history") and result.metrics_history:
            last_metric = result.metrics_history[-1]
            extra["last_metrics"] = {
                "diversity": getattr(last_metric, "diversity", None),
                "improvement_rate": getattr(last_metric, "improvement_rate", None),
                "stagnation_cycles": getattr(last_metric, "stagnation_cycles", None),
                "feasible_ratio": getattr(last_metric, "feasible_ratio", None),
            }
        return (
            float(evaluation.value),
            float(evaluation.raw_objective if evaluation.raw_objective is not None else evaluation.value),
            float(evaluation.penalty),
            int(1 if evaluation.feasible else 0),
            int(result.evaluations),
            extra,
        )

    best_value = float(result.best_value)
    return best_value, best_value, 0.0, 1, int(result.evaluations), {}


def extract_convergence_history(result: Any, fallback_best: float) -> List[float]:
    history = getattr(result, "convergence_history", None)
    if not history:
        return [float(fallback_best)]
    return [float(value) for value in history]


def run_comparison(
    problems: Sequence[ProblemSpec],
    repeats: int,
    base_seed: int,
) -> List[RunRecord]:
    records: List[RunRecord] = []

    for problem_index, problem in enumerate(problems):
        for repeat in range(repeats):
            run_seed = base_seed + problem_index * 100 + repeat
            registry = build_algorithm_registry(problem.objective, problem.bounds, run_seed)

            for algorithm_name, builder in registry.items():
                optimizer = builder()
                start = time.perf_counter()
                result = optimizer.optimize()
                runtime = time.perf_counter() - start

                best_value, raw_objective, penalty, feasible, evaluations, extra = normalize_result(result)
                convergence_history = extract_convergence_history(result, best_value)
                records.append(
                    RunRecord(
                        problem=problem.name,
                        algorithm=algorithm_name,
                        repeat=repeat + 1,
                        seed=run_seed,
                        best_value=best_value,
                        raw_objective=raw_objective,
                        penalty=penalty,
                        feasible=feasible,
                        evaluations=evaluations,
                        runtime_seconds=runtime,
                        extra={**problem.metadata, **extra},
                        convergence_history=convergence_history,
                    )
                )

                print(
                    f"[{problem.name}] repeat={repeat + 1}/{repeats} "
                    f"{algorithm_name:10s} best={best_value:.6f} "
                    f"feasible={feasible} time={runtime:.3f}s"
                )

    return records


def write_raw_csv(records: Sequence[RunRecord], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "problem",
                "algorithm",
                "repeat",
                "seed",
                "best_value",
                "raw_objective",
                "penalty",
                "feasible",
                "evaluations",
                "runtime_seconds",
                "extra_json",
            ]
        )
        for record in records:
            writer.writerow(
                [
                    record.problem,
                    record.algorithm,
                    record.repeat,
                    record.seed,
                    f"{record.best_value:.10f}",
                    f"{record.raw_objective:.10f}",
                    f"{record.penalty:.10f}",
                    record.feasible,
                    record.evaluations,
                    f"{record.runtime_seconds:.6f}",
                    json.dumps(record.extra, ensure_ascii=False),
                ]
            )


def write_convergence_runs_csv(records: Sequence[RunRecord], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["problem", "algorithm", "repeat", "seed", "cycle", "best_value"])
        for record in records:
            for cycle, value in enumerate(record.convergence_history):
                writer.writerow(
                    [
                        record.problem,
                        record.algorithm,
                        record.repeat,
                        record.seed,
                        cycle,
                        f"{value:.10f}",
                    ]
                )


def build_summary_rows(records: Sequence[RunRecord]) -> List[Dict[str, Any]]:
    grouped: Dict[tuple[str, str], List[RunRecord]] = {}
    for record in records:
        grouped.setdefault((record.problem, record.algorithm), []).append(record)

    summary_rows: List[Dict[str, Any]] = []
    for (problem, algorithm), group in sorted(grouped.items()):
        best_values = [item.best_value for item in group]
        raw_values = [item.raw_objective for item in group]
        penalties = [item.penalty for item in group]
        feasibles = [item.feasible for item in group]
        runtimes = [item.runtime_seconds for item in group]
        evaluations = [item.evaluations for item in group]

        summary_rows.append(
            {
                "problem": problem,
                "algorithm": algorithm,
                "runs": len(group),
                "best_min": min(best_values),
                "best_mean": statistics.mean(best_values),
                "best_std": statistics.stdev(best_values) if len(best_values) > 1 else 0.0,
                "raw_mean": statistics.mean(raw_values),
                "penalty_mean": statistics.mean(penalties),
                "feasible_rate": statistics.mean(feasibles),
                "runtime_mean": statistics.mean(runtimes),
                "eval_mean": statistics.mean(evaluations),
            }
        )
    return summary_rows


def write_summary_csv(summary_rows: Sequence[Dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "problem",
                "algorithm",
                "runs",
                "best_min",
                "best_mean",
                "best_std",
                "raw_mean",
                "penalty_mean",
                "feasible_rate",
                "runtime_mean",
                "eval_mean",
            ]
        )
        for row in summary_rows:
            writer.writerow(
                [
                    row["problem"],
                    row["algorithm"],
                    row["runs"],
                    f"{row['best_min']:.10f}",
                    f"{row['best_mean']:.10f}",
                    f"{row['best_std']:.10f}",
                    f"{row['raw_mean']:.10f}",
                    f"{row['penalty_mean']:.10f}",
                    f"{row['feasible_rate']:.6f}",
                    f"{row['runtime_mean']:.6f}",
                    f"{row['eval_mean']:.2f}",
                ]
            )


def write_summary_markdown(summary_rows: Sequence[Dict[str, Any]], output_path: Path) -> None:
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for row in summary_rows:
        grouped.setdefault(row["problem"], []).append(row)

    lines = [
        "# 算法对比实验结果汇总",
        "",
        "下表为 `ABC / Gbest-ABC / MABC / DE / GWO / HHO / SAES-ABC` 的批量对比结果。",
        "",
    ]

    for problem, rows in grouped.items():
        lines.append(f"## {problem}")
        lines.append("")
        lines.append("| 算法 | 运行次数 | Best(min) | Best(mean) | Std | Feasible Rate | Time Mean(s) | Eval Mean |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for row in rows:
            lines.append(
                "| {algorithm} | {runs} | {best_min:.6f} | {best_mean:.6f} | {best_std:.6f} | {feasible_rate:.3f} | {runtime_mean:.4f} | {eval_mean:.2f} |".format(
                    **row
                )
            )
        lines.append("")

    output_path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run unified comparison experiments for ABC-family and swarm intelligence algorithms."
    )
    parser.add_argument(
        "--problems",
        nargs="+",
        default=["sphere", "rastrigin", "landing"],
        help="Problems to run: sphere rastrigin landing dataset D1 D2 D3 D4 D5",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=30,
        help="Number of repeated runs for each problem-algorithm pair.",
    )
    parser.add_argument(
        "--base-seed",
        type=int,
        default=42,
        help="Base random seed for repeated experiments.",
    )
    parser.add_argument(
        "--output-prefix",
        default="algorithm_comparison",
        help="Prefix of exported result files in the current directory.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    problems = build_problem_suite(args.problems, args.base_seed)
    records = run_comparison(problems=problems, repeats=args.repeats, base_seed=args.base_seed)

    raw_path = CURRENT_DIR / f"{args.output_prefix}_raw.csv"
    convergence_runs_path = CURRENT_DIR / f"{args.output_prefix}_convergence_runs.csv"
    summary_path = CURRENT_DIR / f"{args.output_prefix}_summary.csv"
    markdown_path = CURRENT_DIR / f"{args.output_prefix}_summary.md"

    write_raw_csv(records, raw_path)
    write_convergence_runs_csv(records, convergence_runs_path)
    summary_rows = build_summary_rows(records)
    write_summary_csv(summary_rows, summary_path)
    write_summary_markdown(summary_rows, markdown_path)

    print()
    print("Saved files:")
    print(f"  Raw CSV: {raw_path}")
    print(f"  Per-run convergence CSV: {convergence_runs_path}")
    print(f"  Summary CSV: {summary_path}")
    print(f"  Summary MD: {markdown_path}")


if __name__ == "__main__":
    main()
