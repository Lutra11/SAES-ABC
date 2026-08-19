# SAES-ABC

**State-Aware Exploration–Exploitation Switching Artificial Bee Colony for dynamic UAV landing time-window scheduling.**

This repository provides the algorithm, processed scheduling scenarios, baseline implementations, reproducible experiment pipelines, and validated results used in the SAES-ABC study.

## Highlights

- **Adaptive search:** switches search behavior using population diversity, improvement, stagnation, and feasibility signals.
- **Scheduling model:** supports multiple landing pads, dynamic arrivals, time windows, priorities, energy constraints, and sequence-dependent safety separation.
- **Fair evaluation:** the main comparison uses the same objective-function evaluation budget (`FE = 18,000`) and 30 independent runs per setting.
- **Validated evidence:** 935 experiment jobs completed with 0 failures, producing 7,500 checked formal records.

## Repository

| Path | Contents |
|---|---|
| [`code/`](code/) | SAES-ABC, six baselines, experiment runners, statistics, and plotting tools |
| [`data/processed/scenarios/`](data/processed/scenarios/) | Ready-to-run D1–D5 scheduling instances |
| [`result/`](result/) | Consolidated data, statistical tests, figures, checksums, and validation records |
| [`result/99_reports/`](result/99_reports/) | Complete Word reports with tables, equations, figures, and analysis |

## Quick Start

```powershell
git clone https://github.com/Lutra11/SAES-ABC.git
cd SAES-ABC/code
python -m pip install -r requirements.txt

# Equal-FE comparison on D1-D5
python -m supplementary_experiments.run_suite main --fe-budget 18000 --repeats 30
```

The experiment package also covers sensitivity analysis, ablation, discrete operators, exact validation, dynamic rolling horizons, constraint handling, robustness, and empirical complexity. See [`code/README.md`](code/README.md) for the available reproduction commands.

## Results and Scope

The tracked results include raw consolidated records, summary tables, Friedman and Wilcoxon–Holm tests, effect sizes, and publication-ready figures. See the [experiment package](result/) or the [full results report](result/99_reports/SAES-ABC_%E5%85%A8%E9%87%8F%E5%AE%9E%E9%AA%8C%E7%BB%93%E6%9E%9C%E4%B8%8E%E7%A7%91%E7%A0%94%E7%BB%98%E5%9B%BE%E6%8A%A5%E5%91%8A.docx).

The fixed-FE evidence does **not** support uniform superiority over every baseline: HHO has the best overall mean rank (`1.5067`), while SAES-ABC has a mean rank of `4.05`. These reversals are retained to make the study's empirical boundaries explicit.

## Dataset

D1–D5 are scheduling instances derived from the public *UAV Delivery simulated dataset via ATS*. They are reproducible research scenarios, not real operational orders. Dataset provenance, preprocessing, scenario definitions, and citation details are documented in [`data/dataset.md`](data/dataset.md).
