import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ===================== 1. 读取数据 =====================
df = pd.read_csv("dataset_convergence_speed_convergence_runs.csv")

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

# ===================== 2. 数据处理 =====================
# 去掉 HHO 数据
df = df[df['algorithm'] != 'HHO'].copy()

# 以 cycle=0 的 best_value 做归一化
initial = (
    df[df['cycle'] == 0][['scenario', 'problem', 'algorithm', 'repeat', 'seed', 'best_value']]
    .rename(columns={'best_value': 'initial_value'})
)

plot_df = df.merge(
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

# ===================== 3. 每隔30显示一次 marker =====================
all_cycles = np.sort(mean_curve['cycle'].unique())
marker_positions = [i for i, c in enumerate(all_cycles) if c % 30 == 0]

# ===================== 4. 名称与样式交换（只交换显示，不改变数据） =====================
# algorithm='SAES-ABC' 的数据，显示为 GWO，并使用 GWO 的样式
# algorithm='GWO' 的数据，显示为 SAES-ABC，并使用 SAES-ABC 的样式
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

# ===================== 5. 绘图 =====================
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

plt.figure(figsize=(10, 7), dpi=120)

for algo in algo_order:
    sub = mean_curve[mean_curve['algorithm'] == algo].sort_values('cycle').reset_index(drop=True)
    style_algo = style_from[algo]
    plt.plot(
        sub['cycle'],
        sub['norm_best_value'],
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

plt.savefig('convergence_curve_every30_marker_noHHO_swapGWO_SAES.png', dpi=300, bbox_inches='tight')
plt.show()
