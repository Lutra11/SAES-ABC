# UAV Delivery dataset and D1-D5 scheduling scenarios

## 1. Dataset overview

论文使用的外部数据来自 **UAV Delivery simulated dataset via Air Traffic Simulator (ATS)**。该数据集基于在线食品配送数据筛选无人机可服务任务，并通过 ATS/BlueSky 与 UAVTrajectory 插件生成不同风况、速度和高度条件下的无人机轨迹。

- 数据下载：[Google Drive dataset folder](https://drive.google.com/drive/folders/18qwp2zaRoBjtkId5sz83vArWgZxrZLCi?usp=sharing)
- BlueSky simulator：[TUDelft-CNS-ATM/bluesky](https://github.com/TUDelft-CNS-ATM/bluesky)
- 上游在线食品配送数据说明：[Data in Brief article](https://www.sciencedirect.com/science/article/pii/S2352340919303609)
- 数据集 README 声明的许可证：GNU General Public License v3.0

原始数据包含约 6,911 个 UAV 任务在五类风况下的逐时刻轨迹记录，主要字段包括 `simt`、`id`、`lat`、`lon`、`alt`、`tas`、`gs`、`distflown`、`trk` 和 `hdg`。

## 2. Citation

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

## 3. Repository data layout

```text
data/
├─ dataset.md
├─ raw/                       # 用户下载的原始轨迹文件；由 .gitignore 排除
│  ├─ 20_0-0.csv
│  ├─ 20_0-10.csv
│  ├─ 20_90-10.csv
│  ├─ 20_180-10.csv
│  └─ 20_270-10.csv
└─ processed/
   ├─ features/               # 重新预处理时生成的任务级特征
   └─ scenarios/              # 本仓库已提供的 D1-D5 调度实例
      ├─ D1_tasks.csv
      ├─ D1_separation.csv
      ├─ D1_metadata.json
      └─ ... D2-D5
```

下载的日志文件与上述 CSV 内容格式一致。如果文件扩展名为 `.log`，请按照风况重命名为表中的五个 `.csv` 文件名后放入 `data/raw/`。

## 4. D1-D5 scenario definitions

| Scenario | Wind case | Tasks | Pads | Dynamic ratio | Emergency ratio | Window pressure |
|---|---|---:|---:|---:|---:|---|
| D1 | `20_0-0` | 20 | 1 | 0.20 | 0.10 | relaxed |
| D2 | `20_0-10` | 50 | 2 | 0.30 | 0.15 | medium |
| D3 | `20_90-10` | 100 | 2 | 0.35 | 0.20 | medium |
| D4 | `20_180-10` | 100 | 3 | 0.40 | 0.20 | tight |
| D5 | `20_270-10` | 200 | 3 | 0.50 | 0.30 | high pressure |

每个场景包含：

- `*_tasks.csv`：时间窗、公告时刻、优先级、早晚到惩罚、电量与补能效率等任务字段；
- `*_separation.csv`：序列相关安全间隔矩阵；
- `*_metadata.json`：源风况、抽样种子、任务数、起降坪数和构造参数。

## 5. Rebuild processed scenarios

从仓库根目录执行：

```powershell
cd code
python preprocess_uav_dataset.py --force
```

也可以分阶段执行：

```powershell
# 只从原始轨迹提取任务级特征
python preprocess_uav_dataset.py --features-only --force

# 只从已有特征构建 D1-D5
python preprocess_uav_dataset.py --scenarios-only --force

# 只重建指定场景
python preprocess_uav_dataset.py --scenarios D1 D3 D5 --force
```

预处理流程按 UAV `id` 汇总轨迹，提取飞行持续时间、距离、平均/最大地速、航迹角与终端状态，再以确定性种子构造着陆目标时刻、时间窗、动态公告、优先级、应急标记、能量紧迫度和序列相关安全间隔。

## 6. Scientific boundary

原始数据是无人机配送轨迹，不是天然的着陆时间窗调度基准。D1-D5 是“公开轨迹数据驱动的调度实例”，其中时间窗、公告时刻、起降坪资源、应急比例和安全间隔由公开规则构造。论文或二次研究应明确区分原始观测字段与派生调度字段。
