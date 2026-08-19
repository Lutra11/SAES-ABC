<div align="center">

<h1>SAES-ABC</h1>

<h3>State-Aware Exploration–Exploitation Switching Artificial Bee Colony for Dynamic UAV Landing Time-Window Scheduling</h3>

<p>
  <a href="#method-at-a-glance">Method</a> ·
  <a href="#main-results">Results</a> ·
  <a href="#ablation-study">Ablation</a> ·
  <a href="#parameter-sensitivity">Sensitivity</a> ·
  <a href="#discrete-representation">Discrete Search</a> ·
  <a href="#dynamic-scheduling-and-constraint-handling">Dynamic Scheduling</a> ·
  <a href="#robustness-and-complexity">Complexity</a> ·
  <a href="#reproduction">Reproduction</a> ·
  <a href="data/dataset.md">Dataset</a>
</p>

<p>
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&amp;logoColor=white" alt="Python 3.12">
  <img src="https://img.shields.io/badge/NumPy-2.5-013243?logo=numpy&amp;logoColor=white" alt="NumPy 2.5">
  <img src="https://img.shields.io/badge/Protocol-Fixed%20FE-2E8B57" alt="Fixed objective-evaluation protocol">
  <img src="https://img.shields.io/badge/Validated%20jobs-935%2F935-0A7BBB" alt="935 of 935 jobs validated">
  <img src="https://img.shields.io/badge/Research%20data-Available-0A7BBB" alt="Research data available">
  <img src="https://img.shields.io/badge/License-Not%20specified-lightgrey" alt="License not specified">
</p>

</div>

SAES-ABC studies dynamic landing scheduling at urban low-altitude logistics hubs. The problem combines multiple landing pads, dynamic task announcements, asymmetric time-window penalties, task priorities, energy-related urgency, and sequence-dependent safety separation. The algorithm augments Artificial Bee Colony search with explicit state detection, state-specific candidate generation, elite learning, and directed restart.

This repository provides the implementation, six baseline algorithms, processed D1–D5 scenarios, reproducible experiment runners, consolidated formal records, statistical tests, scientific figures, validation logs, and complete Word reports.

## At a glance

| Item | Configuration |
|---|---|
| Primary task | Dynamic UAV landing time-window scheduling |
| Scheduling representation | Continuous random keys decoded into landing order and pad assignments |
| Scenarios | D1–D5; 20–200 tasks and 1–3 landing pads |
| Main comparison | ABC, Gbest-ABC, MABC, DE, GWO, HHO, and SAES-ABC |
| Confirmatory design | 5 scenarios × 7 algorithms × 30 independent runs |
| Fair-search budget | 18,000 objective-function evaluations per run |
| Additional evidence | Sensitivity, ablation, discrete operators, exact validation, rolling horizon, constraint handling, robustness, and complexity |
| Validation status | 935 jobs completed with 0 failures; 7,500 formal records checked |
| Result package | [Consolidated data, statistics, figures, checksums, and reports](result/) |

## Research question

Dynamic landing scheduling creates two coupled difficulties. First, the search space is permutation-like even when encoded as continuous random keys. Second, feasibility pressure and population diversity change substantially as scenario size and congestion increase. A fixed search operator can therefore over-explore easy cases, converge prematurely, or fail to recover feasible schedules in difficult cases.

SAES-ABC evaluates the following design proposition:

> Search behavior should adapt to population diversity, recent improvement, stagnation, and feasibility, rather than using one mutation pattern throughout the run.

The experiment package tests both the potential and the limits of this proposition through equal-budget baselines, state trajectories, module removals, parameter variation, exact small-instance checks, dynamic arrivals, constraint strategies, and scaling experiments.

## Method at a glance

~~~mermaid
flowchart LR
    A["UAV tasks, time windows, pads, and separation"] --> B["Random-key population"]
    B --> C["Greedy schedule decoder"]
    C --> D["Objective, violation, and feasibility evaluation"]
    D --> E["State metrics: diversity, improvement, stagnation, feasibility"]
    E --> F{"Search state"}
    F --> G["Exploration"]
    F --> H["Balance"]
    F --> I["Exploitation"]
    F --> J["Directed restart"]
    G --> K["State-specific candidate portfolio"]
    H --> K
    I --> K
    J --> K
    K --> L["Greedy selection, best refinement, and elite learning"]
    L --> B
    L --> M["Best decoded landing schedule"]
~~~

The implemented method contains five interacting mechanisms:

1. **State identification** uses population diversity, recent improvement, stagnation cycles, and the feasible-solution ratio.
2. **State-specific search** changes perturbation scale, guidance, and the number of modified dimensions for exploration, balance, and exploitation.
3. **Candidate portfolios** evaluate multiple long-jump, intensified, neighborhood, balance, or escape candidates before greedy selection.
4. **Best refinement and elite learning** combine the current best, feasible elite sources, differential information, and controlled noise.
5. **Directed restart** replaces exhausted sources with best-, elite-, opposition-, differential-, or feasibility-oriented candidates instead of purely random scouts.

The primary implementation is in [<code>saes_abc.py</code>](code/saes_abc.py), and the scheduling model and decoder are in [<code>landing_time_window.py</code>](code/landing_time_window.py).

## Main results

### Equal-FE comparison on D1–D5

![Equal-FE quality and feasibility comparison](result/01_main_equal_fe/figures/main_equal_fe_quality_feasibility.png)

All seven algorithms receive the same budget of 18,000 objective evaluations. Lower objective values and lower ranks are better.

| Algorithm | Overall mean rank |
|---|---:|
| **HHO** | **1.5067** |
| Gbest-ABC | 3.0833 |
| DE | 4.0133 |
| SAES-ABC | 4.0500 |
| GWO | 4.1233 |
| MABC | 5.6100 |
| ABC | 5.6133 |

The Friedman test detects a global difference across the algorithms (<code>χ² = 436.5334</code>, <code>p = 3.88 × 10⁻91</code>, 150 paired blocks). HHO has the best overall mean rank. Gbest-ABC provides the selected D1 winner, while HHO has the lowest mean objective on D2–D5.

SAES-ABC reaches the same D1 objective as Gbest-ABC and HHO and remains fully feasible on D1–D2. Its performance degrades on D3–D5, where its feasible rate is 0.4667, 0.6333, and 0.0000, respectively. The formal evidence therefore does **not** support a claim of uniform superiority over the baselines.

### Convergence behavior

![D5 equal-FE convergence](result/01_main_equal_fe/figures/D5_equal_fe_convergence.png)

The D5 convergence trace exposes the principal method boundary: state adaptation alone does not overcome severe feasibility pressure within the fixed budget. This result is retained alongside the successful small-instance and sensitivity evidence rather than being hidden by aggregate reporting.

Run-level values, scenario summaries, Friedman results, paired Wilcoxon–Holm tests, and Vargha–Delaney effect sizes are available in [<code>result/01_main_equal_fe/</code>](result/01_main_equal_fe/).

## Ablation study

<table>
<tr>
<td width="50%" align="center">
<img src="result/03_ablation/figures/ablation_results.png" alt="SAES-ABC ablation results" width="100%">
</td>
<td width="50%" align="center">
<img src="result/03_ablation/figures/saes_d5_state_curves_mean.png" alt="Mean SAES-ABC state curves on D5" width="100%">
</td>
</tr>
<tr>
<td valign="top"><strong>Module removals.</strong> Each variant uses the same five scenarios, 30 repetitions, and 18,000-evaluation budget.</td>
<td valign="top"><strong>State diagnostics.</strong> The recorded diversity, improvement, stagnation, and feasibility signals show when the controller changes search behavior.</td>
</tr>
</table>

| Variant | Mean rank | Feasible rate | Relative objective change vs. full |
|---|---:|---:|---:|
| **w/o-EliteLearning** | **2.4167** | 0.6867 | **−18.17%** |
| w/o-FeasibleRatio | 2.6633 | 0.6333 | +2.36% |
| w/o-DirectedRestart | 3.4467 | 0.6200 | +0.02% |
| Full | 3.5367 | 0.6200 | reference |
| w/o-RestartState | 3.7333 | 0.6200 | +1.65% |
| w/o-CandidatePool | 5.2100 | 0.4000 | +2985.16% |
| w/o-State | 6.9933 | 0.2000 | +183069.12% |

Removing state control causes the largest deterioration, and removing the candidate portfolio also harms feasibility and objective quality. However, removing elite learning improves the aggregate result and obtains the best mean rank. Elite learning is therefore not supported as a universally beneficial module in the current configuration.

## Parameter sensitivity

![SAES-ABC parameter sensitivity](result/02_sensitivity/figures/parameter_sensitivity.png)

Ten parameter families are varied one at a time on D2, D4, and D5. Nine remain within the predefined 5% stability band. The exception is <code>onlooker_candidate_pool</code>, whose tested levels produce a maximum absolute performance change of 39.15% and a feasible-rate change of 0.2111.

The evidence supports moderate robustness for most thresholds, restart settings, and elite ratios, but it also shows that onlooker portfolio size is a consequential design choice rather than a harmless implementation detail. Exact tested levels and recommended ranges are provided in [<code>sensitivity_parameter_summary.csv</code>](result/02_sensitivity/data/sensitivity_parameter_summary.csv).

## Discrete representation

![Discrete-operator comparison](result/04_discrete_operators/figures/discrete_operator_comparison.png)

| Representation or operator | Mean objective | Feasible rate | Mean Kendall distance |
|---|---:|---:|---:|
| **RandomKey-ProblemAwarePermutation** | **9,949.28** | **0.8000** | **0.1191** |
| Direct-Permutation ABC | 18,839.70 | 0.7867 | 0.1751 |
| RandomKey-Continuous | 22,791.79 | 0.6200 | 0.1566 |

The problem-aware permutation variant obtains the lowest aggregate objective, highest feasibility, and smallest mean Kendall distance in this comparison. The result suggests that encoding and neighborhood design remain at least as important as the state-switching controller.

## Exact validation

![Exact small-instance optimality gap](result/05_exact_validation/figures/exact_optimality_gap.png)

For 5–9 tasks, exhaustive enumeration evaluates up to 362,880 permutations. SAES-ABC reaches the exact decoder optimum in all 30 repetitions at every tested task count, giving a 100% optimum-hit rate and zero observed optimality gap. This validates the implementation on small cases; it does not imply exactness for the larger D1–D5 scenarios.

## Dynamic scheduling and constraint handling

<table>
<tr>
<td width="50%" align="center">
<img src="result/06_dynamic_rolling/figures/dynamic_rolling_horizon.png" alt="Dynamic rolling-horizon scheduling" width="100%">
</td>
<td width="50%" align="center">
<img src="result/07_constraint_handling/figures/constraint_handling.png" alt="Constraint-handling comparison" width="100%">
</td>
</tr>
<tr>
<td valign="top"><strong>Rolling horizon.</strong> FCFS, EDD, Rolling-HHO, and Rolling-SAES are evaluated as newly announced tasks trigger replanning.</td>
<td valign="top"><strong>Constraint handling.</strong> Discard, feasibility-first, penalty variants, and repair are compared under the same formal budget.</td>
</tr>
</table>

EDD remains feasible on all five dynamic scenarios. Rolling-HHO has the lowest mean objective on D1–D4 but loses feasibility on D5; Rolling-SAES also loses feasibility as pressure increases. These results separate objective quality from operational feasibility instead of treating a penalized scalar as the only outcome.

In the constraint study, **Repair** produces the highest feasible rate (0.7933) and conditional recovery rate (0.7417), compared with 0.6200 and 0.5440 for the full penalty strategy. Its mean runtime is 43.86 s, more than three times that of the full penalty variant (13.22 s), making the feasibility gain a clear computational trade-off.

## Robustness and complexity

![Robustness and empirical complexity](result/08_robustness_complexity/figures/robustness_complexity.png)

The stress tests vary task count, pad count, dynamic ratio, emergency ratio, time-window pressure, and penalty strength. Along the 20–400 task scaling path, mean runtime rises from 18.68 s to 560.72 s. A log–log fit gives

<p align="center"><strong>time ∝ n<sup>1.1277</sup></strong>, with <strong>R² = 0.9912</strong>.</p>

This is an empirical scaling law for the tested CPU implementation and fixed evaluation budget, not a worst-case complexity proof. Objective and feasibility also change with scenario pressure, so runtime scaling should not be interpreted as evidence of scheduling superiority.

## Experimental design

### D1–D5 scheduling scenarios

| Scenario | Source wind case | Tasks | Pads | Dynamic ratio | Emergency ratio | Window pressure |
|---|---|---:|---:|---:|---:|---|
| D1 | <code>20_0-0</code> | 20 | 1 | 0.20 | 0.10 | relaxed |
| D2 | <code>20_0-10</code> | 50 | 2 | 0.30 | 0.15 | medium |
| D3 | <code>20_90-10</code> | 100 | 2 | 0.35 | 0.20 | medium |
| D4 | <code>20_180-10</code> | 100 | 3 | 0.40 | 0.20 | tight |
| D5 | <code>20_270-10</code> | 200 | 3 | 0.50 | 0.30 | high pressure |

### Formal protocol

- **Budget:** 18,000 objective evaluations for equal-FE population comparisons.
- **Repetitions:** 30 independent runs per formal setting.
- **Main seed:** 2026, with deterministic scenario and repetition offsets.
- **Primary outputs:** objective, raw cost, penalty, feasibility, violation, runtime, evaluation count, convergence indicators, and memory observations.
- **Statistics:** Friedman test, paired Wilcoxon tests, Holm correction, mean ranks, and Vargha–Delaney A12 effect sizes.
- **Validation:** row counts, finite numeric values, evaluation-budget consumption, checksums, job status, and environment metadata.

### Verified execution environment

The formal experiment package was produced on Windows 11 with Python 3.12.13, NumPy 2.5.2, pandas 3.0.5, SciPy 1.18.0, and Matplotlib 3.11.1. The machine used an Intel Core i7-14700 with 20 physical cores, 16 GB RAM, and 12 worker processes.

An NVIDIA GeForce RTX 4060 Ti was available, but the sequential greedy decoder and optimizer used CPU execution. Parallelism was applied across independent repetitions, not inside a single optimizer run.

## Repository structure

~~~text
SAES-ABC/
├── code/
│   ├── saes_abc.py                    # State-aware ABC implementation
│   ├── landing_time_window.py         # Scheduling model and decoder
│   ├── uav_dataset_scenarios.py       # D1-D5 loading and construction
│   ├── AlgorithmComparison/           # Six baseline algorithms
│   ├── supplementary_experiments/     # Formal experiment runners
│   ├── Plot/                          # State-curve plotting tools
│   └── plots/                         # Unified result plotting entry points
├── data/
│   ├── dataset.md                     # Provenance and preprocessing guide
│   └── processed/scenarios/           # Ready-to-run D1-D5 inputs
├── img/                               # Manuscript and experiment graphics
├── result/
│   ├── 00_execution_logs/             # Manifest, checksums, and validation
│   ├── 01_main_equal_fe/              # Baselines and statistical tests
│   ├── 02_sensitivity/                # Parameter sensitivity
│   ├── 03_ablation/                   # Module removals and state curves
│   ├── 04_discrete_operators/         # Representation comparison
│   ├── 05_exact_validation/           # Exhaustive small-instance checks
│   ├── 06_dynamic_rolling/             # Rolling-horizon scheduling
│   ├── 07_constraint_handling/        # Feasibility and recovery strategies
│   ├── 08_robustness_complexity/      # Stress tests and empirical scaling
│   └── 99_reports/                    # Word reports and preprocessing figure
└── README.md
~~~

## Research data and reports

| Path | Contents |
|---|---|
| [<code>00_execution_logs</code>](result/00_execution_logs/) | Machine environment, 935-job manifest, checksums, validation checks, and analysis summary |
| [<code>01_main_equal_fe</code>](result/01_main_equal_fe/) | 1,050 main run records, summaries, paired statistics, and convergence data |
| [<code>02_sensitivity</code>](result/02_sensitivity/) | Parameter-level records, stability summaries, and sensitivity figure |
| [<code>03_ablation</code>](result/03_ablation/) | Full and module-removal records, state proportions, state curves, and figures |
| [<code>04_discrete_operators</code>](result/04_discrete_operators/) | Random-key and permutation comparisons with Kendall distance |
| [<code>05_exact_validation</code>](result/05_exact_validation/) | Exact optima, heuristic gaps, and optimum-hit rates for 5–9 tasks |
| [<code>06_dynamic_rolling</code>](result/06_dynamic_rolling/) | Dynamic replanning, offline references, regret, and plan changes |
| [<code>07_constraint_handling</code>](result/07_constraint_handling/) | Feasible rates, violations, recovery rates, and runtime trade-offs |
| [<code>08_robustness_complexity</code>](result/08_robustness_complexity/) | Stress-grid records and empirical runtime fit |
| [<code>99_reports</code>](result/99_reports/) | Full experimental report and Chapter 4 experimental-setting/data-preprocessing report |

Repetitive per-run shard copies are excluded from Git. Their completion status and merged-output checksums are retained in the manifest and validation records.

## Installation

~~~bash
git clone https://github.com/Lutra11/SAES-ABC.git
cd SAES-ABC/code
python -m venv .venv
~~~

<details>
<summary><strong>Windows PowerShell installation</strong></summary>

~~~powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_saes_abc_demo.py
~~~

</details>

<details>
<summary><strong>Linux or macOS installation</strong></summary>

~~~bash
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python run_saes_abc_demo.py
~~~

</details>

The core implementation depends on NumPy, pandas, SciPy, and Matplotlib. A GPU is not required by the current optimizer and decoder.

## Reproduction

### Run the equal-FE main comparison

Run from <code>code/</code>:

~~~bash
python -m supplementary_experiments.run_suite main \
  --scenarios D1 D2 D3 D4 D5 \
  --fe-budget 18000 \
  --repeats 30 \
  --base-seed 2026
~~~

Outputs are written to <code>code/Results/supplementary/</code> by default.

<details>
<summary><strong>Run sensitivity, ablation, and discrete-operator experiments</strong></summary>

~~~bash
python -m supplementary_experiments.run_suite sensitivity \
  --scenarios D2 D4 D5 --fe-budget 18000 --repeats 30 --base-seed 12026

python -m supplementary_experiments.run_suite ablation \
  --scenarios D1 D2 D3 D4 D5 --fe-budget 18000 --repeats 30

python -m supplementary_experiments.run_suite discrete \
  --scenarios D1 D2 D3 D4 D5 --fe-budget 18000 --repeats 30
~~~

</details>

<details>
<summary><strong>Run exact, dynamic, and robustness experiments</strong></summary>

~~~bash
python -m supplementary_experiments.run_suite exact \
  --max-exact-tasks 9 --repeats 30

python -m supplementary_experiments.run_suite dynamic \
  --scenarios D1 D2 D3 D4 D5 --repeats 30

python -m supplementary_experiments.run_suite robustness \
  --fe-budget 18000 --repeats 30
~~~

</details>

<details>
<summary><strong>Regenerate statistical tests and selected figures</strong></summary>

~~~bash
python supplementary_experiments/statistics_report.py \
  Results/supplementary/main_comparison_raw.csv \
  --output-dir Results/supplementary/statistics

python plots/plot_supplementary_results.py main \
  Results/supplementary/main_comparison_summary.csv \
  --output Results/supplementary/main_equal_fe.png
~~~

</details>

## Reproducibility safeguards

- All primary algorithms use the same objective-evaluation budget rather than nominal iteration counts.
- Formal settings use explicit base seeds, deterministic offsets, and independent repetitions.
- D1–D5 processed scenarios are versioned in the repository and do not require the large raw trajectory logs.
- The job manifest records experiment group, shard status, row counts, and completion state.
- SHA-256 checksums are published for the merged formal data files.
- Validation checks cover expected row counts, finite values, fixed-FE consumption, and scenario coverage.
- The machine environment and package versions are stored with the results.
- Statistical reports retain non-significant comparisons and effect sizes.
- Negative and mixed findings—including the HHO advantage, elite-learning reversal, and difficult-scenario feasibility losses—are reported explicitly.

## Dataset

The external source is the *UAV Delivery simulated dataset via Air Traffic Simulator (ATS)*. Raw trajectories are aggregated by UAV identifier into duration, distance, speed, heading, and terminal-state features. Deterministic rules then construct target landing times, time windows, announcement times, priorities, emergency indicators, energy urgency, pad counts, and sequence-dependent separation.

D1–D5 are therefore public-trajectory-driven scheduling instances, not real enterprise orders and not native landing-scheduling benchmarks. Full provenance, source links, preprocessing steps, field definitions, scenario construction, and the upstream citation are documented in [<code>data/dataset.md</code>](data/dataset.md).

## Citation

Bibliographic metadata will be updated when a public preprint or version of record becomes available.

~~~bibtex
@unpublished{saesabc2026,
  title  = {SAES-ABC: State-Aware Exploration--Exploitation Switching Artificial Bee Colony for Dynamic UAV Landing Time-Window Scheduling},
  author = {Anonymous Authors},
  year   = {2026},
  note   = {Manuscript under revision}
}
~~~

## License

No open-source license is currently included. Unless the authors add a <code>LICENSE</code> file, the code, data descriptors, result files, and figures remain under the authors' default copyright.
