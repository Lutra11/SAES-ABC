from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def save_figure(output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output, dpi=300, bbox_inches="tight")
    print(output.resolve())


def plot_main(frame: pd.DataFrame, output: Path) -> None:
    required = {"scenario", "algorithm", "best_mean", "best_std"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    pivot = frame.pivot(index="scenario", columns="algorithm", values="best_mean")
    error = frame.pivot(index="scenario", columns="algorithm", values="best_std").reindex_like(pivot)
    pivot.plot(kind="bar", yerr=error, capsize=2, figsize=(11, 6), logy=True)
    plt.xlabel("Scenario")
    plt.ylabel("Mean objective value (log scale)")
    plt.title("Equal-FE comparison on D1-D5")
    plt.legend(title="Algorithm", ncol=2)
    save_figure(output)


def plot_ablation(frame: pd.DataFrame, output: Path) -> None:
    required = {"variant", "best_mean", "best_std"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    grouped = frame.groupby("variant", as_index=True).agg(
        best_mean=("best_mean", "mean"),
        best_std=("best_std", "mean"),
    ).sort_values("best_mean")
    grouped["best_mean"].plot(
        kind="barh",
        xerr=grouped["best_std"],
        capsize=2,
        figsize=(10, 6),
        color="#5B8FF9",
    )
    plt.xlabel("Mean objective value")
    plt.ylabel("Ablation variant")
    plt.title("SAES-ABC ablation study")
    save_figure(output)


def parse_level(variant: str, parameter: str) -> float:
    prefix = f"{parameter}="
    if not variant.startswith(prefix):
        raise ValueError(f"unexpected variant for {parameter}: {variant}")
    return float(variant[len(prefix) :])


def plot_sensitivity(frame: pd.DataFrame, parameter: str, output: Path) -> None:
    required = {"scenario", "variant", "best_mean", "best_std"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    subset = frame[frame["variant"].astype(str).str.startswith(f"{parameter}=")].copy()
    if subset.empty:
        raise ValueError(f"no rows found for parameter: {parameter}")
    subset["level"] = subset["variant"].map(lambda value: parse_level(str(value), parameter))
    fig, axis = plt.subplots(figsize=(9, 5.5))
    for scenario, group in subset.groupby("scenario"):
        ordered = group.sort_values("level")
        axis.errorbar(
            ordered["level"],
            ordered["best_mean"],
            yerr=ordered["best_std"],
            marker="o",
            capsize=3,
            label=str(scenario),
        )
    axis.set_xlabel(parameter)
    axis.set_ylabel("Mean objective value")
    axis.set_title(f"Parameter sensitivity: {parameter}")
    axis.legend(title="Scenario")
    axis.grid(alpha=0.25)
    save_figure(output)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot SAES-ABC supplementary experiment summaries")
    parser.add_argument("kind", choices=["main", "ablation", "sensitivity"])
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--parameter", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frame = pd.read_csv(args.input)
    if args.kind == "main":
        plot_main(frame, args.output)
    elif args.kind == "ablation":
        plot_ablation(frame, args.output)
    else:
        if not args.parameter:
            raise ValueError("--parameter is required for sensitivity plots")
        plot_sensitivity(frame, args.parameter, args.output)


if __name__ == "__main__":
    main()
