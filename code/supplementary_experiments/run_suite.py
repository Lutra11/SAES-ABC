from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Sequence


CODE_DIR = Path(__file__).resolve().parents[1]
COMPARISON_DIR = CODE_DIR / "AlgorithmComparison"
for path in (CODE_DIR, COMPARISON_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from AlgorithmComparison.run_algorithm_comparison import (  # noqa: E402
    build_algorithm_registry,
    build_dataset_problem_spec,
)
from landing_time_window import build_urban_logistics_instance  # noqa: E402
from saes_abc import SAESABCConfig, SAESArtificialBeeColony  # noqa: E402

from supplementary_experiments.ablation_variants import ABLATION_VARIANTS  # noqa: E402
from supplementary_experiments.discrete_operators import ProblemAwareDiscreteSAES  # noqa: E402
from supplementary_experiments.exact_small_instance import (  # noqa: E402
    exhaustive_decoder_optimum,
    relative_gap,
    slice_problem,
)
from supplementary_experiments.protocol import (  # noqa: E402
    ExperimentRecord,
    execute_optimizer,
    summarize_records,
    write_records,
    write_summary,
)
from supplementary_experiments.rolling_horizon import rolling_horizon_optimize  # noqa: E402


DEFAULT_OUTPUT = CODE_DIR / "Results" / "supplementary"
DEFAULT_CONFIG = SAESABCConfig()


SENSITIVITY_LEVELS: Dict[str, Sequence[float | int]] = {
    "diversity_high_threshold": [0.16, 0.22, 0.28],
    "diversity_low_threshold": [0.03, 0.06, 0.10],
    "feasible_ratio_threshold": [0.20, 0.35, 0.50],
    "stagnation_threshold": [10, 20, 30],
    "best_guidance": [0.35, 0.55, 0.75],
    "restart_ratio": [0.10, 0.25, 0.40],
    "restart_noise": [0.05, 0.15, 0.30],
    "elite_ratio": [0.10, 0.20, 0.30],
    "employed_candidate_pool": [1, 2, 3],
    "onlooker_candidate_pool": [1, 2, 4],
}


def seed_for(base_seed: int, scenario_index: int, repeat_index: int) -> int:
    return base_seed + scenario_index * 1000 + repeat_index


def save(records: List[ExperimentRecord], output_dir: Path, prefix: str) -> None:
    write_records(records, output_dir / f"{prefix}_raw.csv")
    write_summary(summarize_records(records), output_dir / f"{prefix}_summary.csv")


def run_main_comparison(args: argparse.Namespace) -> None:
    records: List[ExperimentRecord] = []
    for scenario_index, scenario in enumerate(args.scenarios):
        spec = build_dataset_problem_spec(scenario)
        for repeat_index in range(args.repeats):
            seed = seed_for(args.base_seed, scenario_index, repeat_index)
            registry = build_algorithm_registry(spec.objective, spec.bounds, seed)
            for algorithm, builder in registry.items():
                records.append(
                    execute_optimizer(
                        experiment="main_equal_fe" if args.fe_budget else "main_fixed_cycles",
                        scenario=scenario,
                        algorithm=algorithm,
                        variant="full",
                        repeat=repeat_index + 1,
                        seed=seed,
                        optimizer_builder=lambda objective, builder=builder, algorithm=algorithm: (
                            build_algorithm_registry(objective, spec.bounds, seed)[algorithm]()
                        ),
                        objective=spec.objective,
                        evaluation_budget=args.fe_budget,
                        metadata=spec.metadata,
                    )
                )
    save(records, args.output_dir, "main_comparison")


def run_ablation(args: argparse.Namespace) -> None:
    records: List[ExperimentRecord] = []
    for scenario_index, scenario in enumerate(args.scenarios):
        spec = build_dataset_problem_spec(scenario)
        for repeat_index in range(args.repeats):
            seed = seed_for(args.base_seed, scenario_index, repeat_index)
            for variant, optimizer_class in ABLATION_VARIANTS.items():
                config = replace(DEFAULT_CONFIG, seed=seed)
                records.append(
                    execute_optimizer(
                        experiment="ablation",
                        scenario=scenario,
                        algorithm="SAES-ABC",
                        variant=variant,
                        repeat=repeat_index + 1,
                        seed=seed,
                        optimizer_builder=lambda objective, cls=optimizer_class, cfg=config: cls(
                            objective=objective, bounds=spec.bounds, config=cfg
                        ),
                        objective=spec.objective,
                        evaluation_budget=args.fe_budget,
                        metadata=spec.metadata,
                    )
                )
    save(records, args.output_dir, "ablation")


def run_sensitivity(args: argparse.Namespace) -> None:
    records: List[ExperimentRecord] = []
    for scenario_index, scenario in enumerate(args.scenarios):
        spec = build_dataset_problem_spec(scenario)
        for parameter, levels in SENSITIVITY_LEVELS.items():
            for level in levels:
                for repeat_index in range(args.repeats):
                    seed = seed_for(args.base_seed, scenario_index, repeat_index)
                    config = replace(DEFAULT_CONFIG, seed=seed, **{parameter: level})
                    records.append(
                        execute_optimizer(
                            experiment="sensitivity",
                            scenario=scenario,
                            algorithm="SAES-ABC",
                            variant=f"{parameter}={level}",
                            repeat=repeat_index + 1,
                            seed=seed,
                            optimizer_builder=lambda objective, cfg=config: SAESArtificialBeeColony(
                                objective=objective, bounds=spec.bounds, config=cfg
                            ),
                            objective=spec.objective,
                            evaluation_budget=args.fe_budget,
                            metadata={**spec.metadata, "parameter": parameter, "level": level},
                        )
                    )
    save(records, args.output_dir, "sensitivity")


def run_discrete_operator_comparison(args: argparse.Namespace) -> None:
    records: List[ExperimentRecord] = []
    variants = {
        "RandomKey-Continuous": SAESArtificialBeeColony,
        "RandomKey-ProblemAwarePermutation": ProblemAwareDiscreteSAES,
    }
    for scenario_index, scenario in enumerate(args.scenarios):
        spec = build_dataset_problem_spec(scenario)
        for repeat_index in range(args.repeats):
            seed = seed_for(args.base_seed, scenario_index, repeat_index)
            for variant, cls in variants.items():
                config = replace(DEFAULT_CONFIG, seed=seed)
                records.append(
                    execute_optimizer(
                        experiment="discrete_operator",
                        scenario=scenario,
                        algorithm="SAES-ABC",
                        variant=variant,
                        repeat=repeat_index + 1,
                        seed=seed,
                        optimizer_builder=lambda objective, cls=cls, cfg=config: cls(
                            objective=objective, bounds=spec.bounds, config=cfg
                        ),
                        objective=spec.objective,
                        evaluation_budget=args.fe_budget,
                        metadata=spec.metadata,
                    )
                )
    save(records, args.output_dir, "discrete_operator")


def run_robustness(args: argparse.Namespace) -> None:
    records: List[ExperimentRecord] = []
    grid = [
        (20, 1, 0.20, 0.10),
        (50, 2, 0.35, 0.20),
        (100, 2, 0.50, 0.30),
        (200, 3, 0.70, 0.40),
        (400, 4, 0.70, 0.40),
    ]
    for scenario_index, (tasks, pads, dynamic_ratio, emergency_ratio) in enumerate(grid):
        scenario = f"SYN-N{tasks}-P{pads}-D{dynamic_ratio:.2f}-E{emergency_ratio:.2f}"
        problem = build_urban_logistics_instance(
            task_count=tasks,
            pad_count=pads,
            seed=args.base_seed + 5000 + scenario_index,
            dynamic_ratio=dynamic_ratio,
            emergency_ratio=emergency_ratio,
        )
        for repeat_index in range(args.repeats):
            seed = seed_for(args.base_seed, scenario_index, repeat_index)
            config = replace(DEFAULT_CONFIG, seed=seed)
            records.append(
                execute_optimizer(
                    experiment="robustness",
                    scenario=scenario,
                    algorithm="SAES-ABC",
                    variant="Full",
                    repeat=repeat_index + 1,
                    seed=seed,
                    optimizer_builder=lambda objective, cfg=config: SAESArtificialBeeColony(
                        objective=objective, bounds=problem.bounds, config=cfg
                    ),
                    objective=problem.evaluate,
                    evaluation_budget=args.fe_budget,
                    metadata={
                        "task_count": tasks,
                        "pad_count": pads,
                        "dynamic_ratio": dynamic_ratio,
                        "emergency_ratio": emergency_ratio,
                    },
                )
            )
    save(records, args.output_dir, "robustness")


def run_exact(args: argparse.Namespace) -> None:
    source = build_dataset_problem_spec("D1")
    base_problem, _ = __import__("uav_dataset_scenarios").load_dataset_scenario_problem("D1")
    rows: List[Dict[str, Any]] = []
    for task_count in range(5, args.max_exact_tasks + 1):
        problem = slice_problem(base_problem, task_count)
        exact = exhaustive_decoder_optimum(problem, max_tasks=args.max_exact_tasks)
        for repeat_index in range(args.repeats):
            seed = args.base_seed + task_count * 100 + repeat_index
            config = replace(DEFAULT_CONFIG, seed=seed)
            result = SAESArtificialBeeColony(problem.evaluate, problem.bounds, config).optimize()
            rows.append(
                {
                    "task_count": task_count,
                    "repeat": repeat_index + 1,
                    "seed": seed,
                    "exact_value": exact.best_value,
                    "heuristic_value": result.best_value,
                    "relative_gap_percent": relative_gap(result.best_value, exact.best_value),
                    "permutations_evaluated": exact.permutations_evaluated,
                }
            )
    write_summary(rows, args.output_dir / "exact_small_instance.csv")


def run_dynamic(args: argparse.Namespace) -> None:
    rows: List[Dict[str, Any]] = []
    for scenario_index, scenario in enumerate(args.scenarios):
        problem, metadata = __import__("uav_dataset_scenarios").load_dataset_scenario_problem(scenario)
        for repeat_index in range(args.repeats):
            seed = seed_for(args.base_seed, scenario_index, repeat_index)

            def builder(objective, bounds, run_seed):
                return SAESArtificialBeeColony(
                    objective,
                    bounds,
                    replace(DEFAULT_CONFIG, seed=run_seed),
                )

            result = rolling_horizon_optimize(problem, builder, seed)
            rows.append(
                {
                    "scenario": scenario,
                    "repeat": repeat_index + 1,
                    "seed": seed,
                    **result.__dict__,
                }
            )
    write_summary(rows, args.output_dir / "dynamic_rolling_horizon.csv")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SAES-ABC supplementary experiment suite")
    parser.add_argument(
        "experiment",
        choices=["main", "ablation", "sensitivity", "discrete", "robustness", "exact", "dynamic"],
    )
    parser.add_argument("--scenarios", nargs="+", default=["D1", "D2", "D3", "D4", "D5"])
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--base-seed", type=int, default=2026)
    parser.add_argument("--fe-budget", type=int, default=18000)
    parser.add_argument("--max-exact-tasks", type=int, default=9)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dispatch = {
        "main": run_main_comparison,
        "ablation": run_ablation,
        "sensitivity": run_sensitivity,
        "discrete": run_discrete_operator_comparison,
        "robustness": run_robustness,
        "exact": run_exact,
        "dynamic": run_dynamic,
    }
    dispatch[args.experiment](args)


if __name__ == "__main__":
    main()

