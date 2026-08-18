# Paper-reproducibility code

## 1. Contents

| Path | Purpose |
|---|---|
| `saes_abc.py` | SAES-ABC 主算法、状态指标、状态切换、候选池、精英学习与定向重启 |
| `landing_time_window.py` | 动态着陆时间窗问题、随机键解码、目标值与约束惩罚 |
| `uav_dataset_scenarios.py` | 轨迹特征提取、D1-D5 构造与加载 |
| `preprocess_uav_dataset.py` | 数据预处理命令行入口 |
| `abc_basic.py` | 标准 ABC 基线 |
| `AlgorithmComparison/` | Gbest-ABC、MABC、DE、GWO、HHO 及统一对比实验 |
| `supplementary_experiments/` | 固定 FE、公平对比、消融、敏感性、离散、动态、鲁棒性与统计检验 |
| `Plot/` | 原有实验绘图脚本与笔记本 |
| `plots/` | 补充实验统一绘图入口 |

## 2. Environment

```powershell
cd code
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

推荐 Python 3.9 或更高版本。

## 3. Core and baseline experiments

```powershell
# 单次 SAES-ABC 示例
python run_saes_abc_demo.py

# D1-D5 统一固定迭代对比
python AlgorithmComparison/run_algorithm_comparison.py --problems D1 D2 D3 D4 D5 --repeats 30 --base-seed 2026

# 收敛速度记录
python AlgorithmComparison/run_dataset_convergence_speed.py --scenarios D1 D2 D3 D4 D5 --repeats 30

# 导出 D^g/R^g/S^g/F^g 状态轨迹
python AlgorithmComparison/run_saes_state_curves.py --scenario D5 --repeats 30
```

## 4. Supplementary experiments used by the revised manuscript

```powershell
# Equal-FE main comparison
python -m supplementary_experiments.run_suite main --fe-budget 18000 --repeats 30

# Parameter sensitivity
python -m supplementary_experiments.run_suite sensitivity --scenarios D2 D4 D5 --fe-budget 18000 --repeats 30

# Ablation study
python -m supplementary_experiments.run_suite ablation --fe-budget 18000 --repeats 30

# Continuous random keys vs problem-aware discrete operators
python -m supplementary_experiments.run_suite discrete --fe-budget 18000 --repeats 30

# Scale/dynamic/emergency robustness
python -m supplementary_experiments.run_suite robustness --fe-budget 18000 --repeats 30

# Exhaustive decoder optimum for 5-9 tasks
python -m supplementary_experiments.run_suite exact --max-exact-tasks 9 --repeats 30

# Event-triggered rolling-horizon scheduling
python -m supplementary_experiments.run_suite dynamic --scenarios D1 D2 D3 D4 D5 --repeats 30
```

默认输出位于 `code/Results/supplementary/`，该目录属于运行产物并由 `.gitignore` 排除。

## 5. Statistical tests

```powershell
python supplementary_experiments/statistics_report.py Results/supplementary/main_comparison_raw.csv --output-dir Results/supplementary/statistics
```

报告包括 Friedman 检验、SAES-ABC 相对各基线的配对 Wilcoxon 检验、Holm 校正、Vargha–Delaney A12 效应量和平均排名。

## 6. Plotting

```powershell
# 状态曲线
python Plot/plot_saes_state_curves.py --input Results/saes_d5_state_curves_raw.csv --scenario D5 --mode mean

# 补充实验主对比/消融/敏感性
python plots/plot_supplementary_results.py main Results/supplementary/main_comparison_summary.csv --output ../img/experiments/main_equal_fe.png
python plots/plot_supplementary_results.py ablation Results/supplementary/ablation_summary.csv --output ../img/experiments/ablation.png
python plots/plot_supplementary_results.py sensitivity Results/supplementary/sensitivity_summary.csv --parameter diversity_high_threshold --output ../img/experiments/sensitivity_diversity_high.png
```
