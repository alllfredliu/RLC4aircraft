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
├── tests/                         # 94 项单元 + JSBSim + 端到端集成测试（快测覆盖率 89.5%）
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
# 1. 快速单元测试（不依赖 JSBSim，约 5 秒）+ 覆盖率检查（当前 89.47% >= 85%）
PYTHONPATH=src uv run --frozen pytest -m "not jsbsim and not slow" \
  --cov=src/rlc4aircraft --cov-report=term-missing --cov-fail-under=85

# 2. 全量测试（含真实 JSBSim 引擎测试与 9 项端到端集成测试，共 94 项，约 15 秒）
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

使用 `configs/train_baseline.yaml` 默认超参完整训练 5,000 回合后，冻结最佳策略权重 `artifacts/runs/full_train/checkpoints/best.pt`，零样本部署至全部 4 个真实 JSBSim 场景（**全程零坠机、零 NaN**）：

- **训练曲线（`fig12.png`）**：50 回合移动平均回报从初期 `-5699.4` 稳步收敛至 `-948.9`，单回合最优回报 **`-548.26`**，Critic loss 稳定收敛无发散。

| 场景 | 时长 / 步数 | 终止状态 | 关键物理实测表现 | 对应图表 |
| :--- | :--- | :---: | :--- | :--- |
| **Scenario 1**<br>定值航向/高度跟踪 | 30 s<br>150 / 150 步 | `time_limit_success` | 高度从 `9144 m` 平滑俯冲收敛至 **`8219.5 m`**（目标 `8229.6 m`，**稳态误差仅 10.1 m / 33 ft**）；航向 `95° → 21.6°`；加力油门触发至 `2.0`，前缘襟翼 `LEF` 触发至 `25°`（`1.0`） | `fig13`–`fig17.png` |
| **Scenario 2**<br>10 航路点三维跟踪 | 255 s<br>1275 / 1275 步 | `time_limit_success` | 自主依序通过 **WP 1 → WP 2 → WP 3**（在 `6277–7841 m` 间连续完成爬升/俯冲与大角度转向），随后在 WP 4 附近盘旋 | `fig19`–`fig25.png` |
| **Scenario 3**<br>阶跃目标 + 传感器噪声 | 240 s<br>1200 / 1200 步 | `time_limit_success` | 仅在 9 km 高空训练，却在 Table 6 高斯噪声下成功跨包线俯冲至 **`500 m`** 稳飞、80 s 阶跃爬升至 **`2000 m`**、160 s 阶跃回落至 **`495.5 m`**（误差 **4.5 m**） | `fig26.png` |
| **Scenario 4**<br>双机 Prey–Chaser 追逃 | 255 s<br>1275 / 1275 步 | 全程完赛 | 两架独立 JSBSim F-16 共享同一冻结权重：Chaser 从初始 `6060.5 m` 抵近至 **`min_range = 187.9 m`**，进入尾后 1 km / 20° 视锥 `3.0 s`，完整复现超冲后盘旋重新占尾机动（`overshoot_count = 1`） | `fig27`–`fig28.png` |

### 4.3 现象诊断与进一步精调建议

本轮基线首跑在**高度跟踪精度与跨包线抗噪鲁棒性**上已高度复现论文表现（10 m 高空稳态误差、4.5 m 低空带噪阶跃误差、双机抵近 188 m），主要残留差距是**约 21° 的航向稳态静差**（导致训练停在 `avg50 ≈ -1000` 平台期未触发 `-50` 早停，以及场景 2 在 WP 4 盘旋）。根因定位如下：
1. 默认 `noise.sigma_min: 0.02` 在第 1,535 回合即锁死探索噪声下限，未能像论文后期持续衰减至 `~0.002` 进行精细微调；
2. 固定 `actor_lr: 1e-3` 配合 Table 3 中滚转角 $\epsilon_\phi$ 与航向角 $\epsilon_\psi$ 同权重惩罚，在小航向误差区间（$<25^\circ$）易停留在“保持平翼、不愿压坡度转弯”的局部极小。

如需进一步将航向静差压至 `< 3°` 并贯通全部 10 个航点，可在 `configs/train_baseline.yaml` 中尝试：
- 将 `noise.sigma_min` 降至 `0.002`（或 `0.0`）；
- 将 `ddpg.actor_lr` 降至 `3e-4` 并适当提高 `observation.scale[3]`（航向误差缩放系数，增强小角误差分辨率）。

---

## 5. 关键工程排雷与已知复现偏差

详尽推导与源码证据见 [docs/PAPER_SPEC.md](docs/PAPER_SPEC.md)、[docs/DESIGN_PLAN.md](docs/DESIGN_PLAN.md) 与 [docs/AUDIT_REPORT.md](docs/AUDIT_REPORT.md)：

1. **原论文 4 处印刷勘误已修正**：Eq. (39) 对数障碍公式符号与因式错误、Eq. (40) 区间外实际斜率为 $\pm 2\lambda$、Eq. (38) Polyak 软更新方向、Eq. (44) 球面大圆前向方位角目标纬度余弦项。
2. **JSBSim 1.3.3 `f16.xml` 实证排雷**：
   - `fcs/flap-pos-norm` 为未驱动死属性（恒 0），第 13 维观测必须映射 `fcs/lef-pos-norm`（15°/25° 调度与论文 Fig. 15 完全一致）；
   - `ic.py` 必须显式收起落架（`gear=0`）并调用 `init_running(0)` 启动发动机；
   - 经纬度必须统一采用大地纬度 `position/lat-geod-deg`（与地心纬度 `lat-gc-deg` 在 47°N 相差 21.4 km）；
   - OU 探索噪声采用方差保持型离散化 $\sigma\sqrt{2\theta\,\Delta t}$（避免朴素 $\sigma\sqrt{\Delta t}$ 导致平稳标准差膨胀 84%）。
3. **两项透明声明的已知偏差**：
   - **R5（场景 3 噪声层）**：Table 6 高斯传感器噪声注入在策略观测层与奖励误差计算中，未强行覆写 JSBSim 内部 C++ FCS 闭环状态；
   - **R6（10 航点经纬度）**：原论文未给出 10 个航点的经纬度数值表，`configs/scenario2_waypoints.yaml` 中的坐标为对照 Fig. 24 的几何反演重建（总航程 64.96 km，约 255 s），支持在 YAML 中一键替换或开启随机航点模式。
