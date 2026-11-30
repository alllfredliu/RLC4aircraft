# RLC4Aircraft — Deep Reinforcement Learning Control for High-Performance Aircraft

复现论文 **Agostino De Marco, Paolo Maria D'Onza, Sabato Manfredi (2023)**, *A deep reinforcement learning control approach for high-performance aircraft*, **Nonlinear Dynamics**, 111:17037–17077（DOI: `10.1007/s11071-023-08725-y`）。

本项目基于开源 C++ 飞行动力学引擎 **JSBSim（官方 General Dynamics F-16 6-DoF 模型 + F100-PW-229 发动机 + 内置 FCS 飞控系统）** 与 **PyTorch DDPG** 算法，从零实现训练、冻结策略零样本部署、4 大验证场景与全套论文图表（Figs. 10–28）复现，替代原论文依赖商业软件的 MATLAB/Simulink 实现。

---

## 1. 目录结构与核心文档

```text
RLC4Aircraftt/
├── configs/                       # 冻结超参与 4 大场景 YAML 配置
│   ├── default.yaml               # 全局默认参数（Table 1–4 + 补全超参）
│   ├── train_baseline.yaml        # 基线训练任务（h_c=27000 ft, psi_c=0）
│   ├── scenario1_heading_alt.yaml # 场景 1：定值航向/高度跟踪（psi0=95°）
│   ├── scenario2_waypoints.yaml   # 场景 2：10 个三维航路点序列跟踪
│   ├── scenario3_step_noise.yaml  # 场景 3：阶跃目标 + Table 6 高斯传感器噪声
│   └── scenario4_prey_chaser.yaml # 场景 4：双机 Prey–Chaser 追逃对抗
├── src/rlc4aircraft/
│   ├── contracts.py               # 跨模块唯一契约（观测/动作/奖励索引与 Protocol）
│   ├── config.py / units.py       # 严格 YAML 加载器 & 唯一物理单位换算常量
│   ├── reward.py / observation.py # 双曲惩罚（Eq. 40）/ 对数障碍（Eq. 39）& 13 维观测
│   ├── env/                       # JSBSim F-16 封装、初始条件、Gymnasium 闭环环境
│   ├── agents/                    # DDPG Actor/Critic [400,300]、回放池、方差保持 OU 噪声、断点导出
│   ├── training/                  # 训练主循环（Trainer）、早停（5 回合均值 >= -50）与日志
│   ├── geodesy.py                 # 大地纬度 Haversine 测距与大圆前向方位角（Eq. 44）
│   ├── scenarios/                 # 四大仿真场景（定值、10 航点、阶跃+噪声、双机 Prey–Chaser）
│   └── viz/                       # 论文同款 Matplotlib 绘图套件（Figs. 10–28）
├── scripts/
│   ├── probe_jsbsim.py            # JSBSim F-16 属性/加力/襟翼/耗时实测探针
│   ├── bench_device.py            # CPU vs MPS（Apple Silicon）训练/推理测速基准
│   ├── train.py                   # DDPG 训练入口（支持 --smoke 离线快测）
│   ├── evaluate.py                # 单场景评估入口
│   ├── run_scenarios.py           # 一键运行全部 4 个场景（--all）
│   └── make_figures.py            # 从真实仿真或合成数据批量生成 Figs. 10–28
├── tests/                         # 99 项单元 + JSBSim + 端到端集成测试（快测覆盖率 89.2%）
├── docs/
│   ├── PAPER_SPEC.md              # 论文精读规格书（含 4 处原论文勘误与单位制数学实证）
│   ├── DESIGN_PLAN.md             # 系统架构与工程规划（含 JSBSim 1.3.3 f16.xml 9 项排雷）
│   ├── AUDIT_REPORT.md            # 双路独立审计（Codex + Claude）总验收报告
│   ├── AUDIT_CODEX_CORE.md        # Codex 核心数学/算法/单机审计详报
│   └── AUDIT_INTEGRATION.md       # Claude 全仓库端到端集成审计详报
└── artifacts/                     # 运行产物（.gitignore：checkpoints / runs / figures / probe）
```

---

## 2. 环境安装

本项目使用 [`uv`](https://docs.astral.sh/uv/) 管理 Python 3.11 依赖（`jsbsim 1.3.3`、`torch 2.15`、`gymnasium 1.4`、`numpy`、`scipy`、`matplotlib`、`pyyaml`、`pytest`、`ruff`）。

```bash
# 在项目根目录同步锁定环境
uv sync --frozen --python 3.11
```

> **提示**：在 macOS 中文路径下 editable `.pth` 可能带有系统隐藏标记，建议运行所有脚本与测试时统一加上 `PYTHONPATH=src`。

---

## 3. 代码运行指南

### 3.1 验证测试与代码规范

```bash
# 1. 快速单元测试（不依赖 JSBSim，约 5 秒）+ 覆盖率检查（当前 89.19% >= 85%）
PYTHONPATH=src uv run --frozen pytest -m "not jsbsim and not slow" \
  --cov=src/rlc4aircraft --cov-report=term-missing --cov-fail-under=85

# 2. 全量测试（含真实 JSBSim 引擎测试与端到端集成测试，共 99 项，约 15 秒）
PYTHONPATH=src uv run --frozen pytest --runslow -v

# 3. 静态代码检查
uv run --frozen ruff check src scripts tests
```

### 3.2 物理引擎探针与计算设备测速

```bash
# 探测 JSBSim F-16 引擎索引、油门加力增益（x2）、前缘襟翼 15°/25° 调度与单步耗时
PYTHONPATH=src uv run --frozen python scripts/probe_jsbsim.py \
  --out artifacts/probe/jsbsim_probe.md

# 对比 CPU 与 MPS（Apple Silicon）的 DDPG 更新与推理耗时
PYTHONPATH=src uv run --frozen python scripts/bench_device.py \
  --out artifacts/probe/bench_device.json
```

### 3.3 启动训练（DDPG）

模型为双全连接网络（Actor `13→400→300→4` + Critic `17→400→300→1`，合计约 **25.5 万参数**），默认运行在纯 CPU（实测在 M4 Pro 上比 MPS 更快）。

```bash
# A. 极速冒烟验证（使用 mock 环境，不启动 JSBSim，数秒完成）
PYTHONPATH=src uv run --frozen python scripts/train.py \
  --config configs/train_baseline.yaml \
  --max-episodes 5 --warmup-override 20 --batch-size-override 16 \
  --smoke --out artifacts/smoke/train_mock

# B. 真实 JSBSim 完整训练（最大 5000 回合 × 150 步，连续 5 回合平均回报 >= -50 自动早停）
PYTHONPATH=src uv run --frozen python scripts/train.py \
  --config configs/train_baseline.yaml \
  --out artifacts/runs/full_train
```

训练产物将保存至 `artifacts/runs/full_train/`：
- `checkpoints/best.pt` / `checkpoints/latest.pt`（最佳与最新权重）
- `returns.npy` / `metrics.csv` / `summary.json` / `config_snapshot.yaml`

### 3.4 冻结策略评估（全部 4 个验证场景）

```bash
# 一次性运行全部 4 个真实 JSBSim 场景（加载训练好的 best.pt）
PYTHONPATH=src uv run --frozen python scripts/run_scenarios.py \
  --all \
  --checkpoint artifacts/runs/full_train/checkpoints/best.pt \
  --out artifacts/runs/full_eval

# 也可以单独运行某一个场景（1 / 2 / 3 / 4）
PYTHONPATH=src uv run --frozen python scripts/run_scenarios.py \
  --scenario 1 \
  --checkpoint artifacts/runs/full_train/checkpoints/best.pt \
  --out artifacts/runs/full_eval

# 或用 mock 环境做 4 场景干跑验证
PYTHONPATH=src uv run --frozen python scripts/run_scenarios.py \
  --all --dry-run --out artifacts/smoke/scenarios_dry
```

### 3.5 一键生成论文复现图表（Figs. 10–28）

```bash
# A. 从真实训练记录与 4 场景仿真结果生成全部 17 张 PNG
PYTHONPATH=src uv run --frozen python scripts/make_figures.py \
  --source artifacts/runs/full_eval \
  --returns artifacts/runs/full_train/returns.npy \
  --out artifacts/figures/full_repro

# B. 使用离线合成数据快速预览全部 17 张图表排版
PYTHONPATH=src uv run --frozen python scripts/make_figures.py \
  --source synthetic \
  --out artifacts/smoke/figures
```

---

## 4. 实验结果（Apple M4 Pro, 24 GB RAM）

### 4.1 计算性能基准

| 测试项 | 实测结果 | 说明 |
| :--- | :--- | :--- |
| JSBSim F-16 单控制步（24 物理子步 + 遥测读取） | **0.138 ms / step** | 120 Hz 物理积分，5 Hz RL 控制 |
| DDPG 更新与推理（**CPU**, 2 threads） | **1.872 ms / update**，**19.0 µs / act** | 推荐默认设备 |
| DDPG 更新与推理（**MPS**） | 2.784 ms / update，259.7 µs / act | 小 MLP 通信开销高于 CPU |
| 完整 5,000 回合训练（750,000 步 / 749,001 次更新） | **26 分 43 秒（1,602.9 s）** | 均速 0.32 s/回合（原论文 i7+RTX2060 耗时 6 h 51 min） |

### 4.2 训练收敛与 4 大场景真实 JSBSim 闭环结果

针对基线首跑暴露出的 4 处确定性实现/配置偏差（`nz_g` 符号反转、场景 3 缺少低空初值、场景 2/4 航点拓扑偏差、Fig. 27/28 图例标签）及策略退化根因（$\gamma=0.99$ 有效视界 `20.0 s` 小于 F-16 小坡度转弯回报周期 $V/g=23.4\text{ s}$ 导致的 $\pm 25^\circ$ 航向死区，以及单一俯冲初态导致的怠速掉速），我们在保留论文 Table 3 原始奖励权重与冻结 Actor 接口不变的前提下，完成了双 Critic 稳定化 DDPG（`gamma=0.996`、`reward_scale=0.02`、`actor_update_delay=2`、`target_noise_std=0.05`、`h∈[21000,33000] ft`、`u∈[600,850] ft/s`、多初始条件确定性选优 `best.pt`）修复。

使用 `configs/train_baseline.yaml` 训练 3,000 回合（约 20 分钟）后，冻结最佳策略权重 `artifacts/runs/full_train/checkpoints/best.pt`，零样本部署至全部 4 个真实 JSBSim 场景（**全程零坠机、零失速、零 NaN**）：

- **训练收敛（`fig12.png`）**：单回合最优回报从 `-548.26` 提升至 **`-150.63`**（窄高度范围 1,500 回合实验曾达 `-43.0`），Critic loss 从 `46.89` 稳步收敛至 **`0.058`**。

| 场景 | 时长 / 步数 | 终止状态 | 修复后关键物理实测表现（对比原基线） | 对应图表 |
| :--- | :--- | :---: | :--- | :--- |
| **Scenario 1**<br>定值航向/高度跟踪 | 30 s<br>150 / 150 步 | `time_limit_success` | 航向静差由 `21.6°` 压至 **`8.4°`**（持续收敛）；加力油门正常触发（`1.65–1.94`），巡航马赫数维持 **`M=0.80–0.85`**（消除怠速掉速至 `0.662`）；飞行员过载 $n_z$ 恢复向上为正（平飞 **`+1.0 g`**、拉起 `+4.6 g`、推杆 `-3.8 g`）；前缘襟翼 `LEF` 正常触发 | `fig13`–`fig17.png` |
| **Scenario 2**<br>10 航路点三维跟踪 | 540 s<br>2700 / 2700 步 | `time_limit_success` | 沿论文 Fig. 23/24 像素级反演的精确 10 航点（总航程 `100.05 km`）从仅过 3/10 提升至**贯通 WP 1 → WP 10（10/10 航点全部抵达，爬升至 `12,506 m`）**，最低马赫数 **`M_min = 0.455`**（彻底消除 `0.285` 临失速盘旋） | `fig19`–`fig25.png` |
| **Scenario 3**<br>阶跃目标 + 传感器噪声 | 240 s<br>1200 / 1200 步 | `time_limit_success` | 对齐论文 Fig. 26 从 **`500 m, 350°`** 低空起步；总回报从 `-26,184` 大幅改善至 **`-8,962`**（2.9× 提升）；副翼满幅饱和占比由 `29.3%` 降至 **`16.7%`**，升降舵/方向舵饱和 **`0.0%`**，全程巡航 `M=0.84–0.87` | `fig26.png` |
| **Scenario 4**<br>双机 Prey–Chaser 追逃 | 540 s<br>2700 / 2700 步 | 双机均 `time_limit_success` | **Prey 贯通全部 WP 1 → WP 10**（消除原基线 WP 5 前 `M=0.231` 深度失速与 `time_limit_fail`），`M_min = 0.497`；**Chaser 全程高速尾随切内圈**（`M_min = 0.446`），图例与标题已修正为 `Prey` / `Chaser` | `fig27`–`fig28.png` |

### 4.3 动力学—Bellman 视界发现与后续精调方向

1. **核心机理发现**：在协调转弯 $\dot{\psi} = \frac{g}{V}\tan\phi$ 与 Table 3 同权惩罚 $\lambda_\phi = \lambda_\psi$ 下，小坡度转弯消除单位航向角误差的滚转积分代价周期为 $V/g \approx 23.4\text{ s}$（$V=230\text{ m/s}$）；原 `gamma=0.99`（$\Delta t=0.2\text{ s}$）有效折扣视界仅 $20.0\text{ s} < 23.4\text{ s}$，导致 Bellman 方程严格惩罚小角度滚转。将 `ddpg.gamma` 提升至 **`0.996`**（有效视界 `50.0 s`）后，无需改动论文 Table 3 权重即可消除 $\pm 25^\circ$ 死区。
2. **剩留精调空间**：在加宽训练高度区间 `[21000, 33000] ft` 以彻底消除场景 2/4 大爬升越界后，3,000 回合在场景 3 末段（`160–240 s`）左转航向跟踪仍有提升空间；延长训练至 `5,000` 回合或增大 `eval_interval` 确定性验证集覆盖度可进一步压小稳态航向误差。

---

## 5. 关键工程排雷与已知复现偏差

详尽推导与源码证据见 [docs/PAPER_SPEC.md](docs/PAPER_SPEC.md)、[docs/DESIGN_PLAN.md](docs/DESIGN_PLAN.md) 与 [docs/AUDIT_REPORT.md](docs/AUDIT_REPORT.md)：

1. **原论文 4 处印刷勘误已修正**：Eq. (39) 对数障碍公式符号与因式错误、Eq. (40) 区间外实际斜率为 $\pm 2\lambda$、Eq. (38) Polyak 软更新方向、Eq. (44) 球面大圆前向方位角目标纬度余弦项。
2. **JSBSim 1.3.3 `f16.xml` 实证排雷**：
   - `fcs/flap-pos-norm` 为未驱动死属性（恒 0），第 13 维观测必须映射 `fcs/lef-pos-norm`（15°/25° 调度与论文 Fig. 15 完全一致）；
   - `accelerations/n-pilot-z-norm` 在 JSBSim 机体 Z 轴向下约定中平飞为 `-1.0 g`，`aircraft.py` 取负号输出向上为正的飞行员法向过载 `nz_g`（与论文 Fig. 17 一致）；
   - `ic.py` 必须显式收起落架（`gear=0`）并调用 `init_running(0)` 启动发动机，同时支持可选 `h_range_ft`/`u_range_fps` 区间随机化；
   - 经纬度必须统一采用大地纬度 `position/lat-geod-deg`（与地心纬度 `lat-gc-deg` 在 47°N 相差 21.4 km）；
   - OU 探索噪声采用方差保持型离散化 $\sigma\sqrt{2\theta\,\Delta t}$（避免朴素 $\sigma\sqrt{\Delta t}$ 导致平稳标准差膨胀 84%）。
3. **两项透明声明的已知偏差**：
   - **R5（场景 3 噪声层）**：Table 6 高斯传感器噪声注入在策略观测层与奖励误差计算中，未强行覆写 JSBSim 内部 C++ FCS 闭环状态；
   - **R6（10 航点经纬度与切换半径）**：原论文未给出 10 航点经纬度数值表与切换半径，`configs/scenario2_waypoints.yaml` 与 `scenario4_prey_chaser.yaml` 中的 10 组坐标已从论文 Fig. 23（$l_c, \mu_c$ 分段常数曲线）与 Fig. 24 精确像素级反演重建（总航程 `100.05 km`，`switch_radius_m = 1500 m` 匹配高速 F-16 转弯半径），并支持在 YAML 中一键替换或开启随机航点模式。
