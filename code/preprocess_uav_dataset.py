from __future__ import annotations

import argparse
from pathlib import Path

from uav_dataset_scenarios import (
    DEFAULT_DATASET_DIR,
    DEFAULT_PROCESSED_DIR,
    build_all_feature_tables,
    build_all_scenario_files,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Preprocess UAV trajectory CSV logs into SAES-ABC dataset scenarios."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=DEFAULT_DATASET_DIR,
        help="Directory containing the normalized UAV trajectory CSV files.",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=DEFAULT_PROCESSED_DIR,
        help="Directory for generated feature tables and scenario files.",
    )
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=None,
        help="Scenario ids to build, for example: D1 D3 D5. Default: all scenarios.",
    )
    parser.add_argument(
        "--base-seed",
        type=int,
        default=2026,
        help="Base seed used to derive deterministic scenario seeds.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Regenerate existing outputs.",
    )
    parser.add_argument(
        "--features-only",
        action="store_true",
        help="Only extract task-level feature tables from raw CSV logs.",
    )
    parser.add_argument(
        "--scenarios-only",
        action="store_true",
        help="Only build D1-D5 scenario files from existing feature tables.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.features_only and args.scenarios_only:
        raise ValueError("--features-only and --scenarios-only cannot be used together")

    if not args.scenarios_only:
        feature_outputs = build_all_feature_tables(
            dataset_dir=args.dataset_dir,
            processed_dir=args.processed_dir,
            scenarios=args.scenarios,
            force=args.force,
        )
        print("Feature tables:")
        for wind_case, path in feature_outputs.items():
            print(f"  {wind_case}: {path}")

    if not args.features_only:
        scenario_outputs = build_all_scenario_files(
            processed_dir=args.processed_dir,
            scenarios=args.scenarios,
            base_seed=args.base_seed,
            force=args.force,
        )
        print("Scenario files:")
        for scenario_id, paths in scenario_outputs.items():
            tasks_path, matrix_path, metadata_path = paths
            print(f"  {scenario_id}:")
            print(f"    tasks: {tasks_path}")
            print(f"    separation: {matrix_path}")
            print(f"    metadata: {metadata_path}")


if __name__ == "__main__":
    main()
