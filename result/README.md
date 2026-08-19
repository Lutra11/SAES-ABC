# SAES-ABC experiment results

This directory contains the consolidated outputs of the manuscript revision experiments. Formal comparison runs use a shared objective-evaluation budget of `FE = 18,000` and 30 independent repetitions for each scenario-algorithm combination.

## Validation status

- 935 experiment jobs completed with 0 failures.
- 7,500 consolidated formal records were validated.
- Row counts, finite numeric values, and fixed-FE consumption checks passed for all eight experiment groups.
- The machine environment, job manifest, checksums, and validation report are stored in `00_execution_logs/`.

## Directory layout

- `01_main_equal_fe/`: equal-FE baseline comparison and statistical tests.
- `02_sensitivity/`: one-at-a-time parameter sensitivity.
- `03_ablation/`: ablation results and SAES-ABC state curves.
- `04_discrete_operators/`: encoding and discrete-operator comparison.
- `05_exact_validation/`: small-instance exhaustive-decoder validation.
- `06_dynamic_rolling/`: dynamic arrivals and rolling-horizon experiments.
- `07_constraint_handling/`: feasibility handling and recovery strategies.
- `08_robustness_complexity/`: robustness stress tests and empirical scaling.
- `99_reports/`: Word reports containing tables, scientific figures, equations, and analysis.

Each experiment directory tracks consolidated `data/` files and publication-ready `figures/`; the main comparison also includes `statistics/`. Repetitive per-run shard copies are excluded from Git because their status and output checksums are already represented by the consolidated records and manifest.

## Evidence boundary

The fixed-FE results do not support a claim that SAES-ABC is uniformly superior to every baseline. HHO has the best overall mean rank and the smallest mean objective on D2-D5. The reports retain these reversals as explicit method boundaries rather than suppressing them.
