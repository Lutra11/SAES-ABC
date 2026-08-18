# SAES-ABC 补充实验代码（未执行）

本目录为中文修订稿新增实验的代码框架。当前仅完成代码编写与静态对齐，未执行任何实验，因此论文中的对应结果表均保留“待运行”单元格。

## 实验入口

```powershell
# 固定函数评价预算主对比
python run_suite.py main --fe-budget 18000 --repeats 30

# 消融实验
python run_suite.py ablation --fe-budget 18000 --repeats 30

# 参数敏感性
python run_suite.py sensitivity --scenarios D2 D4 D5 --repeats 30

# 随机键连续算子 vs 问题特定排列算子
python run_suite.py discrete --repeats 30

# 规模、动态比例与紧急任务比例鲁棒性
python run_suite.py robustness --repeats 30

# 5-9 任务穷举最优性差距
python run_suite.py exact --max-exact-tasks 9 --repeats 30

# 事件触发滚动时域动态到达
python run_suite.py dynamic --scenarios D1 D2 D3 D4 D5 --repeats 30
```

运行时应从本目录启动，或保证 `code` 和 `code/AlgorithmComparison` 在 `PYTHONPATH` 中。输出默认写入 `code/Results/supplementary/`。

## 统计检验

安装 `requirements.txt` 后，对主实验原始结果运行：

```powershell
python statistics_report.py ..\Results\supplementary\main_comparison_raw.csv --output-dir ..\Results\supplementary\statistics
```

输出 Friedman 检验、SAES-ABC 相对各基线的 Wilcoxon-Holm 结果、Vargha-Delaney A12 效应量和平均排名。

## 论文口径

- 固定迭代协议用于描述实现级运行表现，不用于排除额外评价次数的影响。
- 固定函数评价次数协议是主公平性协议。
- 消融实验使用相同数据、种子、评价预算和参数搜索预算。
- 参数选择应在调参场景/种子上完成，最终 D1-D5 报告集不得继续调参。
- 小规模“精确最优”是同一贪婪解码器下对全部排列的穷举最优，并非一般混合整数模型的全局最优；论文中必须保留这一边界。
- 动态实验采用事件触发滚动时域并冻结已执行决策，与当前一次性离线 announced_at 实验明确区分。
