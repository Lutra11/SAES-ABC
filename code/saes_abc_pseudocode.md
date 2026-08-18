# SAES-ABC 伪代码与关键公式

本文档与当前代码实现 [saes_abc.py](D:\Documents\Thesis\ABC\code\saes_abc.py) 保持一致，对 `SAES-ABC` 的状态判定、候选组合搜索、精英学习、定向重启和精修机制进行公式化整理，可直接作为论文方法部分或附录的基础稿。

## 1. 记号说明

| 符号 | 含义 |
| --- | --- |
| \(SN\) | 食源数量 |
| \(D\) | 变量维度 |
| \(x_i^g\) | 第 \(g\) 代第 \(i\) 个食源 |
| \(x_{best}^g\) | 第 \(g\) 代全局最优食源 |
| \(x_{elite}^g\) | 精英食源集合中的样本 |
| \(f(\cdot)\) | 目标函数 |
| \(D^g\) | 种群多样性 |
| \(R^g\) | 改进率 |
| \(S^g\) | 停滞代数 |
| \(F^g\) | 可行解比例 |
| \(\tau_D^H,\tau_D^L\) | 高多样性阈值、低多样性阈值 |
| \(\tau_S\) | 停滞阈值 |
| \(\tau_F\) | 可行解比例阈值 |
| \(\tau_R\) | 低改进率阈值 |
| \(\chi\) | 编码模式指示变量，若所有变量边界均为 \([0,1]\) 则 \(\chi=1\)，否则 \(\chi=0\) |
| \(\omega\) | 预热比例，\(\omega=0.25\) 当 \(\chi=1\)，否则 \(\omega=0.45\) |
| \(\rho_{sig}\) | 显著改进比例阈值 |

## 2. 状态指标

### 2.1 多样性

设变量第 \(j\) 维边界跨度为 \(U_j-L_j\)，则归一化种群多样性定义为

$$
D^g=\frac{1}{SN}\sum_{i=1}^{SN}\sqrt{\frac{1}{D}\sum_{j=1}^{D}\left(\frac{x_{ij}^g-x_{best,j}^g}{U_j-L_j}\right)^2 }.
$$

### 2.2 改进率

在长度为 \(h\) 的滑动窗口上，改进率定义为

$$
R^g=\frac{|f_{best}^{g-h}-f_{best}^{g}|}{\max(|f_{best}^{g-h}|,\varepsilon)}.
$$

其中，\(\varepsilon\) 为极小正数。

### 2.3 可行解比例

$$
F^g=\frac{N_f^g}{SN},
$$

其中，\(N_f^g\) 表示第 \(g\) 代中可行食源的数量。

### 2.4 停滞压力

为了刻画停滞严重程度，引入归一化停滞压力

$$
P_{stag}^g=\min\left(1,\frac{S^g}{\tau_S}\right).
$$

## 3. 状态判定规则

记预热代数为

$$
g_{warm}=\max\left(10,\lfloor \omega G_{max}\rceil\right).
$$

则第 \(g\) 代的搜索状态定义为

$$
\mathrm{State}(g)=
\begin{cases}
\mathrm{RESTART}, & g\ge g_{restart} \land S^g\ge \tau_S \land D^g\le \tau_D^L \land R^g<\tau_R, \\
\mathrm{EXPLORATION}, & D^g\ge \tau_D^H \land g<g_{warm}, \\
\mathrm{EXPLOITATION}, & D^g\le \tau_D^L \land F^g\ge \tau_F \land (\chi=1 \lor g\ge g_{warm}), \\
\mathrm{BALANCE}, & \text{otherwise}.
\end{cases}
$$

其中，\(g_{restart}\) 为重启预热代数，代码中取 `restart_warmup_cycles`。

## 4. 主搜索算子

### 4.1 基础状态更新

#### 4.1.1 探索状态

探索阶段保留 ABC 的差分邻域搜索，同时引入精英差分项和轻度最优引导：

$$
v_{ij}=x_{ij}+\phi_{ij}(x_{ij}-x_{kj})
+\gamma_{ij}(x_{elite,j}-x_{peer,j})
+\psi_{ij}(x_{best,j}-x_{ij})
+\sigma_j \mathcal{N}(0,1).
$$

#### 4.1.2 平衡状态

平衡阶段采用 `best-guided + elite-guided` 混合更新：

$$
v_{ij}=x_{ij}
+\phi_{ij}(x_{ij}-x_{kj})
+\psi_{ij}(x_{best,j}-x_{ij})
+\eta_{ij}(x_{elite,j}-x_{ij}).
$$

#### 4.1.3 开发状态

开发阶段分为两类更新：

1. 雇佣蜂更新：

$$
v_{ij}=x_{ij}+\psi_{ij}(x_{best,j}-x_{ij})+\eta_{ij}(x_{elite,j}-x_{ij}).
$$

2. 观察蜂更新（带强制维交叉）：

$$
m_{ij}=x_{best,j}+F(x_{elite,j}-x_{k,j})+\lambda(x_{best,j}-x_{ij}),
$$

$$
u_{ij}=
\begin{cases}
m_{ij}, & rand_j<CR \ \text{or}\ j=j_{rand}, \\
x_{ij}, & \text{otherwise}.
\end{cases}
$$

### 4.2 状态感知候选组合搜索

当前实现并不是“每次只生成一个候选解”，而是对每个食源构造一个状态相关候选池，再从中择优进入贪婪选择。

记候选池为

$$
\mathcal{C}_i^g=\{c_i^{(1)},c_i^{(2)},\ldots,c_i^{(M)}\},
$$

最终候选解为

$$
\hat{x}_i^g=\arg\min_{c\in \mathcal{C}_i^g} f(c).
$$

#### 4.2.1 长跳候选

长跳候选用于增强多峰跳出能力：

$$
c_{ij}^{jump}=x_{ij}
+\alpha_j(x_{best,j}-x_{ij})
+\beta_j(x_{elite,j}-x_{ij})
+\zeta_j \cdot \tan\left(\pi(r_j-0.5)\right)\cdot (U_j-L_j),
$$

其中，\(\zeta_j\) 与 `long_jump_scale` 及当前进化进度有关。

#### 4.2.2 平衡替代候选

$$
c_{ij}^{bal}=x_{ij}
+\phi_{ij}(x_{ij}-x_{k,j})
+\psi_{ij}(x_{best,j}-x_{ij})
+\eta_{ij}(x_{elite,j}-x_{peer,j}).
$$

#### 4.2.3 强化开发候选

围绕当前最优解进行差分型局部强化：

$$
c_{ij}^{int}=x_{best,j}
+\mu (x_{elite,j}-x_{k,j})
+\nu (x_{best,j}-x_{ij})
+\sigma_j \mathcal{N}(0,1).
$$

若处于平衡状态，则再与当前食源做凸组合，以免搜索过早坍缩。

#### 4.2.4 最优邻域候选

$$
c_{ij}^{nbr}=0.72x_{best,j}+0.18x_{elite,j}+0.10x_{ij}+\epsilon_j,
$$

当停滞压力较大时，再叠加一次重尾扰动增强跳出能力。

#### 4.2.5 逃逸候选

逃逸候选依据可行率自适应选择：

1. 若 \(F^g \ge 0.95\)，则采用反向学习型逃逸：

$$
c_{ij}^{opp}=L_j+U_j-\left(0.7x_{best,j}+0.3x_{elite,j}\right)+\epsilon_j.
$$

2. 否则采用差分重启型逃逸：

$$
c_{ij}^{diff}=0.5(x_{best,j}+x_{elite,j})+\kappa(x_{elite,j}-x_{peer,j})+\epsilon_j.
$$

### 4.3 随机键场景与普通连续场景的自适应

当前实现对两类问题采用不同的搜索强度：

1. 若 \(\chi=1\)（例如城市低空物流枢纽动态着陆时间窗优化的随机键编码），则更强调开发型候选、精英学习和邻域精修。
2. 若 \(\chi=0\)（例如 `Sphere`、`Rastrigin` 等连续基准函数），则在平衡与开发阶段保留更多长跳与逃逸候选，以提升多峰搜索能力。

## 5. 定向重启机制

当进入 `RESTART` 状态或某些食源试探次数超过 `limit` 时，算法不采用完全随机重置，而是执行定向重启。

### 5.1 引导型重启

$$
x_{ij}^{dir}=0.55x_{best,j}+0.30x_{elite,j}+0.15x_{peer,j}+\epsilon_j.
$$

### 5.2 约束友好型重启

$$
x_{ij}^{con}=0.72x_{best,j}+0.20x_{elite,j}+0.08x_{peer,j}+\epsilon_j.
$$

### 5.3 反向型重启

$$
x_{ij}^{opp}=L_j+U_j-\left(0.7x_{best,j}+0.3x_{elite,j}\right)+\epsilon_j.
$$

### 5.4 差分型重启

$$
x_{ij}^{diff}=0.5(x_{best,j}+x_{elite,j})+\kappa(x_{elite,j}-x_{peer,j})+\epsilon_j.
$$

最终从上述候选中选择评价值最优者替换劣质食源。

## 6. 最优解精修与精英协同学习

### 6.1 最优解精修

在 `BALANCE` 和 `EXPLOITATION` 状态下，对全局最优解执行轻量级精修：

1. 高斯型精修

$$
x_{best,j}^{(1)}=x_{best,j}+\sigma_j \mathcal{N}(0,1).
$$

2. 差分型精修

$$
x_{best,j}^{(2)}=x_{best,j}+\rho(x_{elite,j}-x_{k,j})+\epsilon_j.
$$

3. 停滞增强型精修

$$
x_{best,j}^{(3)}=x_{best,j}+\rho'(x_{elite,j}-x_{k,j})+\tan(\pi(r_j-0.5))\cdot \epsilon_j.
$$

### 6.2 精英协同学习

仅在非探索状态下触发，且在普通连续场景中仅保留开发阶段的轻量版。其更新形式可写为

$$
x_{ij}^{elite}=0.58x_{best,j}+0.24x_{elite_a,j}+0.18x_{elite_b,j}+0.16(x_{elite_a,j}-x_{k,j})+\epsilon_j.
$$

若处于平衡状态，则进一步与伙伴解做线性混合，以避免过强开发：

$$
x_{ij}^{elite} \leftarrow 0.85x_{ij}^{elite}+0.15x_{k,j}.
$$

当停滞压力较高且进化已进入中后期时，还会追加一次基于反向学习的跳出候选。

## 7. 显著改进判定

为避免微小数值波动频繁重置停滞代数，算法仅将“显著改进”记为真正有效改进：

$$
\Delta f = f_{best}^{old} - f_{best}^{new},
$$

$$
\Delta_{sig}=\max\left(10\varepsilon,\ |f_{best}^{old}|\rho_{sig}\right).
$$

若

$$
\Delta f > \Delta_{sig},
$$

则记本轮为有效改进，否则仅更新全局最优记录而不重置停滞计数。

## 8. SAES-ABC 主伪代码

```text
Algorithm 1 SAES-ABC
Input:
  objective function f(x)
  bounds [L_j, U_j], j = 1, 2, ..., D
  food number SN, maximum cycle Gmax
  limit, tau_D^H, tau_D^L, tau_S, tau_F, tau_R

Output:
  global best solution x_best and best objective value f_best

1:  Initialize food sources X = {x_1, x_2, ..., x_SN}
2:  Evaluate all food sources, set trial_i = 0
3:  Determine encoding mode indicator chi
4:  Record initial x_best and f_best
5:  S = 0
6:  for g = 1 to Gmax do
7:      Compute diversity D^g, improvement rate R^g, feasible ratio F^g
8:      Determine current search state:
9:          if restart condition holds then state <- RESTART
10:         else if exploration condition holds then state <- EXPLORATION
11:         else if exploitation condition holds then state <- EXPLOITATION
12:         else state <- BALANCE
13:
14:     if state == RESTART then
15:         for each selected exhausted or poor food source do
16:             build directed / opposition / differential / constrained restart candidates
17:             choose the best restart candidate and replace the source
18:         end for
19:         if F^g >= 0.9 then search_state <- EXPLORATION
20:         else search_state <- BALANCE
21:     else
22:         search_state <- state
23:     end if
24:
25:     for each employed bee i do
26:         build state-aware candidate pool C_i using search_state
27:         choose best candidate c_i^*
28:         if f(c_i^*) < f(x_i) then
29:             x_i <- c_i^*
30:             trial_i <- 0
31:         else
32:             trial_i <- trial_i + 1
33:         end if
34:     end for
35:
36:     compute roulette probabilities from fitness and feasibility
37:     while number of accepted onlookers < SN do
38:         choose source x_i by roulette
39:         build a richer candidate pool for x_i
40:         choose best candidate c_i^*
41:         if f(c_i^*) < f(x_i) then
42:             x_i <- c_i^*
43:             trial_i <- 0
44:         else
45:             trial_i <- trial_i + 1
46:         end if
47:     end while
48:
49:     if search_state != EXPLORATION then
50:         refine current global best with Gaussian / differential / heavy-tail local search
51:     end if
52:
53:     if elite learning condition holds then
54:         generate elite collaborative candidates around x_best
55:         insert improved candidates into the population
56:     end if
57:
58:     for each food source x_i do
59:         if trial_i >= limit and x_i is not the global best then
60:             replace x_i by the best directed restart candidate
61:             trial_i <- 0
62:         end if
63:     end for
64:
65:     update global best
66:     if improvement is significant then
67:         S <- 0
68:     else
69:         S <- S + 1
70:     end if
71: end for
72: return x_best, f_best
```

## 9. 论文写作建议

若将该版本写入论文正文，建议正文保留以下四部分：

1. 状态指标与状态切换规则。
2. 状态感知候选组合搜索机制。
3. 定向重启、最优解精修与精英协同学习。
4. 主算法伪代码。

如果篇幅有限，可在正文中重点突出“状态判定 + 候选组合搜索 + 定向重启”三部分，把完整伪代码与全部公式放入附录。
