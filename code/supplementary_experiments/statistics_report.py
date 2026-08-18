from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd

try:
    from scipy import stats
except ImportError as exc:  # pragma: no cover - dependency checked at execution time
    raise SystemExit(
        "This report requires scipy. Install code/supplementary_experiments/requirements.txt first."
    ) from exc


def vargha_delaney_a12(sample_a: Sequence[float], sample_b: Sequence[float]) -> float:
    greater = 0.0
    for a in sample_a:
        for b in sample_b:
            greater += 1.0 if a > b else 0.5 if a == b else 0.0
    return greater / (len(sample_a) * len(sample_b))


def holm_adjust(pairs: Iterable[Tuple[str, float]], alpha: float = 0.05) -> List[Dict[str, float | str | bool]]:
    ordered = sorted(pairs, key=lambda item: item[1])
    m = len(ordered)
    rows: List[Dict[str, float | str | bool]] = []
    running_max = 0.0
    rejected_prefix = True
    for index, (name, p_value) in enumerate(ordered):
        threshold = alpha / (m - index)
        rejected = rejected_prefix and p_value <= threshold
        rejected_prefix = rejected
        adjusted = min(1.0, (m - index) * p_value)
        running_max = max(running_max, adjusted)
        rows.append(
            {
                "comparison": name,
                "p_raw": p_value,
                "holm_threshold": threshold,
                "p_holm": running_max,
                "reject": rejected,
            }
        )
    return rows


def analyze(raw_csv: Path, output_dir: Path, control: str = "SAES-ABC") -> None:
    frame = pd.read_csv(raw_csv)
    output_dir.mkdir(parents=True, exist_ok=True)

    block_columns = ["scenario", "repeat", "seed"]
    pivot = frame.pivot_table(index=block_columns, columns="algorithm", values="best_value", aggfunc="mean")
    pivot = pivot.dropna(axis=0)
    algorithms = list(pivot.columns)
    friedman = stats.friedmanchisquare(*(pivot[name].to_numpy() for name in algorithms))
    pd.DataFrame(
        [{"test": "Friedman", "statistic": friedman.statistic, "p_value": friedman.pvalue, "blocks": len(pivot)}]
    ).to_csv(output_dir / "friedman.csv", index=False, encoding="utf-8-sig")

    pair_rows = []
    holm_inputs = []
    control_values = pivot[control].to_numpy()
    for algorithm in algorithms:
        if algorithm == control:
            continue
        values = pivot[algorithm].to_numpy()
        result = stats.wilcoxon(control_values, values, zero_method="pratt", alternative="two-sided")
        a12 = vargha_delaney_a12(-control_values, -values)  # larger means control is better for minimization
        name = f"{control} vs {algorithm}"
        holm_inputs.append((name, float(result.pvalue)))
        pair_rows.append(
            {
                "comparison": name,
                "wilcoxon_statistic": float(result.statistic),
                "p_raw": float(result.pvalue),
                "A12_control_better": a12,
                "median_control": float(np.median(control_values)),
                "median_other": float(np.median(values)),
            }
        )
    holm = {row["comparison"]: row for row in holm_adjust(holm_inputs)}
    for row in pair_rows:
        row.update({key: value for key, value in holm[row["comparison"]].items() if key != "comparison"})
    pd.DataFrame(pair_rows).to_csv(output_dir / "wilcoxon_holm_effect.csv", index=False, encoding="utf-8-sig")

    ranks = pivot.rank(axis=1, method="average", ascending=True)
    ranks.mean(axis=0).sort_values().rename("mean_rank").to_csv(
        output_dir / "mean_ranks.csv", encoding="utf-8-sig"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("raw_csv", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--control", default="SAES-ABC")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    analyze(args.raw_csv, args.output_dir, args.control)

