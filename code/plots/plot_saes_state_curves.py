from __future__ import annotations

import argparse
import csv
import html
import math
import statistics
from pathlib import Path
from typing import Dict, List, Sequence

try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None


CURRENT_DIR = Path(__file__).resolve().parent
CODE_DIR = CURRENT_DIR.parent
RESULTS_DIR = CODE_DIR / "Results"

METRIC_SPECS = [
    ("diversity_Dg", "D^g Diversity", "#1f77b4"),
    ("improvement_rate_Rg", "R^g Improvement Rate", "#ff7f0e"),
    ("stagnation_Sg", "S^g Stagnation Cycles", "#2ca02c"),
    ("feasible_ratio_Fg", "F^g Feasible Ratio", "#d62728"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot SAES-ABC D^g/R^g/S^g/F^g state curves from exported CSV data."
    )
    parser.add_argument(
        "--input",
        default=str(RESULTS_DIR / "saes_d5_state_curves_raw.csv"),
        help="Input raw CSV exported by run_saes_state_curves.py.",
    )
    parser.add_argument(
        "--scenario",
        default="D5",
        help="Scenario id to plot.",
    )
    parser.add_argument(
        "--mode",
        choices=["mean", "repeat", "best"],
        default="mean",
        help="mean: average over all repeats; repeat: one repeat; best: the repeat with the best final objective.",
    )
    parser.add_argument(
        "--repeat",
        type=int,
        default=1,
        help="Repeat id used when mode=repeat.",
    )
    parser.add_argument(
        "--output-prefix",
        default=None,
        help="Output file prefix without extension. Defaults to code/Results/saes_<scenario>_state_curves_<mode>.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Figure dpi.",
    )
    parser.add_argument(
        "--show-std-band",
        action="store_true",
        help="Show mean +/- std shaded bands when mode=mean.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display the figure window after saving.",
    )
    return parser.parse_args()


def load_rows(path: Path, scenario: str) -> List[Dict[str, object]]:
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        rows: List[Dict[str, object]] = []
        for row in reader:
            if str(row["scenario"]).upper() != scenario.upper():
                continue
            rows.append(
                {
                    "scenario": str(row["scenario"]).upper(),
                    "problem": str(row["problem"]),
                    "repeat": int(row["repeat"]),
                    "seed": int(row["seed"]),
                    "generation": int(row["generation"]),
                    "cycle": int(row["cycle"]),
                    "state": str(row["state"]),
                    "best_value_after_generation": float(row["best_value_after_generation"]),
                    "diversity_Dg": float(row["diversity_Dg"]),
                    "improvement_rate_Rg": float(row["improvement_rate_Rg"]),
                    "stagnation_Sg": float(row["stagnation_Sg"]),
                    "feasible_ratio_Fg": float(row["feasible_ratio_Fg"]),
                }
            )
    if not rows:
        raise ValueError(f"no rows found for scenario {scenario} in {path}")
    return rows


def choose_best_repeat(rows: Sequence[Dict[str, object]]) -> int:
    grouped: Dict[int, List[Dict[str, object]]] = {}
    for row in rows:
        grouped.setdefault(int(row["repeat"]), []).append(row)

    best_repeat = -1
    best_value = math.inf
    for repeat, group in grouped.items():
        final_row = max(group, key=lambda item: int(item["generation"]))
        final_best = float(final_row["best_value_after_generation"])
        if final_best < best_value:
            best_value = final_best
            best_repeat = repeat
    if best_repeat < 0:
        raise ValueError("unable to choose the best repeat")
    return best_repeat


def build_mean_series(
    rows: Sequence[Dict[str, object]],
    metric_name: str,
) -> tuple[List[int], List[float], List[float]]:
    grouped: Dict[int, List[float]] = {}
    for row in rows:
        grouped.setdefault(int(row["generation"]), []).append(float(row[metric_name]))

    generations = sorted(grouped)
    means = [statistics.mean(grouped[generation]) for generation in generations]
    stds = [
        statistics.stdev(grouped[generation]) if len(grouped[generation]) > 1 else 0.0
        for generation in generations
    ]
    return generations, means, stds


def build_repeat_series(
    rows: Sequence[Dict[str, object]],
    repeat: int,
    metric_name: str,
) -> tuple[List[int], List[float]]:
    filtered = [row for row in rows if int(row["repeat"]) == repeat]
    if not filtered:
        raise ValueError(f"repeat {repeat} not found in the input CSV")
    filtered.sort(key=lambda row: int(row["generation"]))
    return (
        [int(row["generation"]) for row in filtered],
        [float(row[metric_name]) for row in filtered],
    )


def default_output_prefix(input_path: Path, scenario: str, mode: str, repeat: int) -> Path:
    scenario_lower = scenario.lower()
    if mode == "repeat":
        suffix = f"{mode}_r{repeat:02d}"
    else:
        suffix = mode
    return input_path.parent / f"saes_{scenario_lower}_state_curves_{suffix}"


def prepare_plot_data(
    rows: Sequence[Dict[str, object]],
    mode: str,
    repeat: int,
) -> tuple[str, int, Dict[str, Dict[str, List[float]]]]:
    if mode == "best":
        repeat = choose_best_repeat(rows)
        plot_mode_label = f"best repeat (r{repeat:02d})"
    elif mode == "repeat":
        plot_mode_label = f"repeat {repeat}"
    else:
        plot_mode_label = "mean over repeats"

    series: Dict[str, Dict[str, List[float]]] = {}
    for metric_name, _, _ in METRIC_SPECS:
        if mode == "mean":
            generations, values, stds = build_mean_series(rows, metric_name)
            series[metric_name] = {
                "generation": [float(value) for value in generations],
                "value": values,
                "std": stds,
            }
        else:
            generations, values = build_repeat_series(rows, repeat, metric_name)
            series[metric_name] = {
                "generation": [float(value) for value in generations],
                "value": values,
                "std": [0.0] * len(values),
            }

    return plot_mode_label, repeat, series


def render_svg_fallback(
    rows: Sequence[Dict[str, object]],
    mode: str,
    repeat: int,
    output_prefix: Path,
    show_std_band: bool,
) -> Path:
    plot_mode_label, repeat, series = prepare_plot_data(rows, mode, repeat)
    scenario = str(rows[0]["scenario"]).upper()

    width = 1200
    height = 820
    outer_margin = 40
    title_height = 50
    gap_x = 40
    gap_y = 40
    panel_width = (width - outer_margin * 2 - gap_x) / 2.0
    panel_height = (height - outer_margin * 2 - title_height - gap_y) / 2.0

    def format_points(points: Sequence[tuple[float, float]]) -> str:
        return " ".join(f"{x:.2f},{y:.2f}" for x, y in points)

    def nice_ticks(lower: float, upper: float, count: int = 5) -> List[float]:
        if upper <= lower:
            return [lower]
        step = (upper - lower) / max(1, count - 1)
        return [lower + index * step for index in range(count)]

    svg_parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        (
            '<text x="600" y="28" text-anchor="middle" '
            'font-family="DejaVu Sans, Arial, sans-serif" font-size="22" font-weight="700">'
            f'{html.escape(f"SAES-ABC state curves on {scenario} ({plot_mode_label})")}'
            "</text>"
        ),
    ]

    for index, (metric_name, label, color) in enumerate(METRIC_SPECS):
        col = index % 2
        row = index // 2
        panel_x = outer_margin + col * (panel_width + gap_x)
        panel_y = outer_margin + title_height + row * (panel_height + gap_y)
        plot_x = panel_x + 60
        plot_y = panel_y + 30
        plot_w = panel_width - 85
        plot_h = panel_height - 80

        generations = series[metric_name]["generation"]
        values = series[metric_name]["value"]
        stds = series[metric_name]["std"]
        x_min = min(generations)
        x_max = max(generations)

        if metric_name == "feasible_ratio_Fg":
            y_min, y_max = 0.0, 1.05
        else:
            y_min = 0.0
            max_value = max(values) if values else 0.0
            if mode == "mean" and show_std_band and stds:
                max_value = max(value + std for value, std in zip(values, stds))
            y_max = max(1.0, max_value * 1.08 if max_value > 0.0 else 1.0)

        def scale_x(value: float) -> float:
            if abs(x_max - x_min) <= 1e-12:
                return plot_x + plot_w / 2.0
            return plot_x + (value - x_min) / (x_max - x_min) * plot_w

        def scale_y(value: float) -> float:
            if abs(y_max - y_min) <= 1e-12:
                return plot_y + plot_h / 2.0
            return plot_y + plot_h - (value - y_min) / (y_max - y_min) * plot_h

        svg_parts.append(
            f'<rect x="{panel_x:.2f}" y="{panel_y:.2f}" width="{panel_width:.2f}" height="{panel_height:.2f}" '
            'fill="none" stroke="#d0d7de" stroke-width="1"/>'
        )
        svg_parts.append(
            (
                f'<text x="{panel_x + panel_width / 2.0:.2f}" y="{panel_y + 20:.2f}" text-anchor="middle" '
                'font-family="DejaVu Sans, Arial, sans-serif" font-size="16" font-weight="700">'
                f"{html.escape(label)}"
                "</text>"
            )
        )

        svg_parts.append(
            f'<line x1="{plot_x:.2f}" y1="{plot_y + plot_h:.2f}" x2="{plot_x + plot_w:.2f}" y2="{plot_y + plot_h:.2f}" '
            'stroke="#111827" stroke-width="1.2"/>'
        )
        svg_parts.append(
            f'<line x1="{plot_x:.2f}" y1="{plot_y:.2f}" x2="{plot_x:.2f}" y2="{plot_y + plot_h:.2f}" '
            'stroke="#111827" stroke-width="1.2"/>'
        )

        for tick_value in nice_ticks(y_min, y_max):
            tick_y = scale_y(tick_value)
            svg_parts.append(
                f'<line x1="{plot_x:.2f}" y1="{tick_y:.2f}" x2="{plot_x + plot_w:.2f}" y2="{tick_y:.2f}" '
                'stroke="#e5e7eb" stroke-width="1"/>'
            )
            svg_parts.append(
                (
                    f'<text x="{plot_x - 8:.2f}" y="{tick_y + 4:.2f}" text-anchor="end" '
                    'font-family="DejaVu Sans, Arial, sans-serif" font-size="10" fill="#374151">'
                    f"{tick_value:.2f}"
                    "</text>"
                )
            )

        for tick_value in nice_ticks(x_min, x_max):
            tick_x = scale_x(tick_value)
            svg_parts.append(
                f'<line x1="{tick_x:.2f}" y1="{plot_y + plot_h:.2f}" x2="{tick_x:.2f}" y2="{plot_y + plot_h + 5:.2f}" '
                'stroke="#111827" stroke-width="1"/>'
            )
            svg_parts.append(
                (
                    f'<text x="{tick_x:.2f}" y="{plot_y + plot_h + 18:.2f}" text-anchor="middle" '
                    'font-family="DejaVu Sans, Arial, sans-serif" font-size="10" fill="#374151">'
                    f"{int(round(tick_value))}"
                    "</text>"
                )
            )

        svg_parts.append(
            (
                f'<text x="{plot_x + plot_w / 2.0:.2f}" y="{panel_y + panel_height - 12:.2f}" text-anchor="middle" '
                'font-family="DejaVu Sans, Arial, sans-serif" font-size="11" fill="#111827">Generation</text>'
            )
        )
        svg_parts.append(
            (
                f'<text x="{panel_x + 18:.2f}" y="{plot_y + plot_h / 2.0:.2f}" text-anchor="middle" '
                'transform="rotate(-90 '
                f'{panel_x + 18:.2f} {plot_y + plot_h / 2.0:.2f})" '
                'font-family="DejaVu Sans, Arial, sans-serif" font-size="11" fill="#111827">Value</text>'
            )
        )

        line_points = [
            (scale_x(generation), scale_y(value))
            for generation, value in zip(generations, values)
        ]

        if mode == "mean" and show_std_band:
            upper_points = [
                (scale_x(generation), scale_y(value + std))
                for generation, value, std in zip(generations, values, stds)
            ]
            lower_points = [
                (scale_x(generation), scale_y(max(y_min, value - std)))
                for generation, value, std in zip(generations, values, stds)
            ]
            band_points = upper_points + list(reversed(lower_points))
            svg_parts.append(
                f'<polygon points="{format_points(band_points)}" fill="{color}" fill-opacity="0.16" stroke="none"/>'
            )

        svg_parts.append(
            f'<polyline points="{format_points(line_points)}" fill="none" stroke="{color}" stroke-width="2.2"/>'
        )

    svg_parts.append("</svg>")
    svg_path = output_prefix.with_suffix(".svg")
    svg_path.write_text("\n".join(svg_parts), encoding="utf-8")
    return svg_path


def plot_curves(
    rows: Sequence[Dict[str, object]],
    mode: str,
    repeat: int,
    output_prefix: Path,
    dpi: int,
    show_std_band: bool,
    show: bool,
) -> tuple[Path | None, Path]:
    if plt is None:
        svg_path = render_svg_fallback(
            rows=rows,
            mode=mode,
            repeat=repeat,
            output_prefix=output_prefix,
            show_std_band=show_std_band,
        )
        return None, svg_path

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["mathtext.fontset"] = "dejavusans"

    plot_mode_label, repeat, series = prepare_plot_data(rows, mode, repeat)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), dpi=dpi, sharex=True)
    axes = axes.ravel()

    for axis, (metric_name, label, color) in zip(axes, METRIC_SPECS):
        generations = series[metric_name]["generation"]
        values = series[metric_name]["value"]
        stds = series[metric_name]["std"]

        if mode == "mean":
            axis.plot(generations, values, color=color, linewidth=2.0)
            if show_std_band:
                lower = [value - std for value, std in zip(values, stds)]
                upper = [value + std for value, std in zip(values, stds)]
                axis.fill_between(generations, lower, upper, color=color, alpha=0.18)
        else:
            axis.plot(generations, values, color=color, linewidth=2.0)

        axis.set_title(label, fontsize=13)
        axis.set_xlabel("Generation", fontsize=11)
        axis.grid(False)
        axis.tick_params(labelsize=10)

        if metric_name == "feasible_ratio_Fg":
            axis.set_ylim(0.0, 1.05)
        elif metric_name == "stagnation_Sg":
            axis.set_ylim(bottom=0.0)
        else:
            axis.set_ylim(bottom=0.0)

    axes[0].set_ylabel("Value", fontsize=11)
    axes[2].set_ylabel("Value", fontsize=11)

    scenario = str(rows[0]["scenario"]).upper()
    title = f"SAES-ABC state curves on {scenario} ({plot_mode_label})"
    fig.suptitle(title, fontsize=15, y=0.98)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])

    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    png_path = output_prefix.with_suffix(".png")
    svg_path = output_prefix.with_suffix(".svg")
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight")
    fig.savefig(svg_path, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return png_path, svg_path


def main() -> None:
    args = parse_args()
    input_path = Path(args.input).resolve()
    rows = load_rows(input_path, args.scenario)

    if args.output_prefix:
        output_prefix = Path(args.output_prefix).resolve()
    else:
        output_prefix = default_output_prefix(
            input_path=input_path,
            scenario=args.scenario,
            mode=args.mode,
            repeat=args.repeat,
        )

    png_path, svg_path = plot_curves(
        rows=rows,
        mode=args.mode,
        repeat=args.repeat,
        output_prefix=output_prefix,
        dpi=args.dpi,
        show_std_band=args.show_std_band,
        show=args.show,
    )

    print("Saved figures:")
    if png_path is not None:
        print(f"  PNG: {png_path}")
    else:
        print("  PNG: skipped because matplotlib is not installed in the current environment")
    print(f"  SVG: {svg_path}")


if __name__ == "__main__":
    main()
