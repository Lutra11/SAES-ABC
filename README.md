# SAES-ABC

State-Aware Exploration–Exploitation Switching Artificial Bee Colony (SAES-ABC) for dynamic landing time-window scheduling at urban low-altitude logistics hubs.

本仓库汇总论文可复现材料，包括问题建模、SAES-ABC 算法、对比算法、数据预处理、主实验、补充实验、统计检验与论文插图。

## Repository structure

```text
SAES-ABC/
├─ data/                         # 数据说明与可直接复现的 D1-D5 场景
│  ├─ dataset.md
│  └─ processed/scenarios/
├─ code/                         # 论文全部算法与实验代码
│  ├─ AlgorithmComparison/       # ABC、Gbest-ABC、MABC、DE、GWO、HHO 对比
│  ├─ supplementary_experiments/# 固定 FE、消融、敏感性、离散、动态与统计检验
│  ├─ Plot/                      # 原有绘图脚本与实验笔记本
│  └─ plots/                     # 补充实验统一绘图入口
└─ img/
   ├─ paper/                     # 论文 SVG 插图
   └─ experiments/               # 实验结果图
```

## Quick start

```powershell
cd code
python -m pip install -r requirements.txt

# 固定函数评价预算的 D1-D5 主对比
python -m supplementary_experiments.run_suite main --fe-budget 18000 --repeats 30

# 参数敏感性与消融实验
python -m supplementary_experiments.run_suite sensitivity --scenarios D2 D4 D5 --repeats 30
python -m supplementary_experiments.run_suite ablation --fe-budget 18000 --repeats 30
```

处理后的 D1-D5 场景已放在 `data/processed/scenarios/`，无需下载原始大日志即可运行论文场景。若需从原始轨迹重新构建场景，请参阅 [data/dataset.md](data/dataset.md)。完整命令见 [code/README.md](code/README.md)。

## Reproducibility scope

- 主公平性协议使用相同 objective-function evaluation budget（FE）。
- 主对比、参数调优、消融、离散算子、小规模精确验证、滚动时域、约束处理、鲁棒性与统计检验均提供独立入口。
- 所有随机实验均支持显式种子与独立重复次数。
- `data/processed/scenarios/` 是由公开 UAV 轨迹仿真数据构造的调度实例，不是企业真实运营订单。

## Dataset citation

```bibtex
@inproceedings{rigoni2022delivery,
  title={Delivery with UAVs: a simulated dataset via ATS},
  author={Rigoni, Giulio and Pinotti, Cristina M and Bhumika and Das, Debasis and Das, Sajal K},
  booktitle={2022 IEEE 95th Vehicular Technology Conference (VTC2022-Spring)},
  pages={1--6},
  year={2022},
  organization={IEEE}
}
```
