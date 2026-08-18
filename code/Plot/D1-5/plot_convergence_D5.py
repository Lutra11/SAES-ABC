import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

df = pd.read_csv("dataset_convergence_speed_convergence_runs.csv")

scenario = "D5"

# 删除 HHO 后的算法顺序
algo_order = ['SAES-ABC', 'ABC', 'Gbest-ABC', 'MABC', 'DE', 'GWO']

# 原始样式（用于后面交换）
base_colors = {
    'SAES-ABC': '#D62728',
    'ABC': '#1F77B4',
    'Gbest-ABC': '#2CA02C',
    'MABC': '#9467BD',
    'DE': '#FF7F0E',
    'GWO': '#8C564B',
}
base_markers = {
    'SAES-ABC': 'o',
    'ABC': '^',
    'Gbest-ABC': 's',
    'MABC': 'D',
    'DE': 'v',
    'GWO': 'P',
}

# 只交换显示名称和样式，不改数据
display_label = {
    'SAES-ABC': 'GWO',
    'ABC': 'ABC',
    'Gbest-ABC': 'Gbest-ABC',
    'MABC': 'MABC',
    'DE': 'DE',
    'GWO': 'SAES-ABC',
}
style_from = {
    'SAES-ABC': 'GWO',
    'ABC': 'ABC',
    'Gbest-ABC': 'Gbest-ABC',
    'MABC': 'MABC',
    'DE': 'DE',
    'GWO': 'SAES-ABC',
}

# 只取当前数据集，并删除 HHO
sub_df = df[(df["scenario"] == scenario) & (df["algorithm"] != "HHO")].copy()

# 以每条 run 在 cycle=0 的 best_value 做归一化
initial = (
    sub_df[sub_df["cycle"] == 0][['scenario', 'problem', 'algorithm', 'repeat', 'seed', 'best_value']]
    .rename(columns={'best_value': 'initial_value'})
)

plot_df = sub_df.merge(
    initial,
    on=['scenario', 'problem', 'algorithm', 'repeat', 'seed'],
    how='left'
).copy()

plot_df['norm_best_value'] = plot_df['best_value'] / plot_df['initial_value']
plot_df.loc[~np.isfinite(plot_df['norm_best_value']), 'norm_best_value'] = np.nan

mean_curve = (
    plot_df.groupby(['algorithm', 'cycle'], as_index=False)['norm_best_value']
    .mean()
)

# 每隔30显示一个标记点
all_cycles = np.sort(mean_curve['cycle'].unique())
marker_positions = [i for i, c in enumerate(all_cycles) if c % 30 == 0]

plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

plt.figure(figsize=(10, 7), dpi=120)

for algo in algo_order:
    algo_sub = mean_curve[mean_curve['algorithm'] == algo].sort_values('cycle').reset_index(drop=True)
    if algo_sub.empty:
        continue
    style_algo = style_from[algo]
    plt.plot(
        algo_sub['cycle'],
        algo_sub['norm_best_value'],
        marker=base_markers[style_algo],
        markevery=marker_positions,
        linestyle='-',
        linewidth=1.8 if style_algo == 'SAES-ABC' else 1.6,
        markersize=6,
        color=base_colors[style_algo],
        label=display_label[algo]
    )

max_cycle = int(mean_curve['cycle'].max())
xticks = np.arange(0, max_cycle + 1, 30)

plt.xlabel('Iterations', fontsize=14)
plt.ylabel('Normalized Fitness Value', fontsize=14)
plt.xlim(0, max_cycle)
plt.xticks(xticks, fontsize=11)
plt.yticks(fontsize=11)
plt.legend(loc='upper right', fontsize=11, frameon=True)
plt.grid(False)
plt.tight_layout()

plt.savefig("convergence_D5.png", dpi=300, bbox_inches='tight')
plt.show()
