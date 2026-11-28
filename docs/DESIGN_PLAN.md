# 工程设计规划书（Design Plan）— Stage 2

> **目标论文**：A. De Marco, P. M. D'Onza, S. Manfredi (2023). *A deep reinforcement learning control approach for high-performance aircraft*. **Nonlinear Dynamics** 111:17037–17077. DOI `10.1007/s11071-023-08725-y`
> **事实基准**：`docs/PAPER_SPEC.md`（下称 **SPEC**），本文件与之一一对应，凡冲突处均已逐条标注。
> **本文档角色**：Stage 3 三个并行 Codex Worker 的**唯一实现契约**。凡本文档未写明者，Worker 不得自行发挥；应提回主控。
> **作者**：Stage 2 架构设计（Claude / Orca worker `task_a9ed40c7d9a0`）

---

## 0. 执行摘要与关键发现（先读这一节）

本阶段除完成 SPEC 第 6.2 节 8 项缺省定型外，还**直接对磁盘上真实的 `jsbsim` 1.3.3 包与其 `aircraft/f16/f16.xml` 做了逐行核查**（本机 `uv` 缓存：`~/.cache/uv/archive-v0/Ybdn5JM5vu53PY8f/jsbsim/`）。其中 4 项发现足以改变实现方案，必须先读：

| 编号 | 发现 | 影响 |
| :--- | :--- | :--- |
| **F1** | `f16.xml` 第 860 行的 `pure_gain name="fcs/throttle1"` 以 `<gain>2</gain>` 把 `fcs/throttle-cmd-norm` 映射为 `fcs/throttle-pos-norm`。**SPEC 的 T4 假设得到实证，加力映射无需探测即可确定**。 | 油门 `[0,1] → [0,2]`，`≥1` 触发加力（`F100-PW-229.xml` 有 `<augmented>1</augmented>`,`<augmethod>2</augmethod>`）。测试只需做**回归验证**，不必做探索性探测。 |
| **F2** | `f16.xml` **从未驱动 `fcs/flap-pos-norm`**。该属性只存在于 C++ 二进制注册表中（`_jsbsim.so` 中可见 `fcs/flap-pos-norm` / `fcs/flap-pos-rad` / `fcs/flap-cmd-norm`），默认恒为 `0.0`。若按 SPEC 的 T5 首选名实现第 13 维观测，将得到一个**恒为 0 的死输入**——静默失效，且训练仍能跑完，极难察觉。 | **T5 定性为陷阱**。第 13 维必须映射到 `fcs/lef-pos-norm`（前缘襟翼）。见 §2.5。 |
| **F3** | 前缘襟翼（LEF）在 `f16.xml` 中是 `switch`：`aero/alpha-rad > 0.0873`（5°）→ `0.262 rad`（15°）；`> 0.2618`（15°）→ `0.436 rad`（25°）。经 `gain 2.293578` 归一化后 `fcs/lef-pos-norm ∈ {0, 0.601, 1.000}`。这一 **15°/25° 双档调度与 SPEC 引述的论文 Fig. 15「俯冲期前缘襟翼自动偏转至 15°–25°」逐字吻合**。 | 这是「论文用的正是这份官方 `f16.xml`」的强证据。同时说明：**后缘襟翼 TEF 在本训练包线内基本不动作**（TEF 触发条件 `velocities/vc-kts < 250`，而 30 000 ft / M0.75 处压缩性修正后的 CAS ≈ 270–283 kt > 250 kt，见 §2.5 计算），故 δ̃_f 取 LEF 才与论文图示一致。 |
| **F4** | JSBSim 同时提供 `position/lat-geod-deg`（大地纬度）与 `position/lat-gc-deg`（地心纬度）。在 47°N 两者相差 **0.192° ≈ 21.4 km**。 | 场景 2/4 的 Haversine 与 Eq. 44 大圆航向**必须用 geodetic**（`lat-geod-deg` 配 `long-gc-deg`；WGS-84 下大地经度与地心经度同值，故经度只有一个 gc 名）。混用将造成约 20 km 的系统性横向偏差——表现得像「控制器有稳态误差」，实为坐标系 Bug。 |

**其余 4 项高价值发现**（详见对应章节）：

- **F5｜奖励必须在死区内显式钳零**。按 Eq. 40 的 `sqrt` 形式数值求值，当 `τ=0` 时死区内会因浮点相消产生 **高达 `1.39e-17` 的正值**（在 10 001 个采样点上出现 294 次）。这违反 SPEC 3.3 的「$r(x)\le 0$ 严格非正」不变量。→ 规定 `τ == 0` 时走**解析分段线性闭式**，仅在 `τ > 0` 时走 `sqrt` 形式（§2.2.3）。
- **F6｜SPEC 的 Fig. 10 数值与 Table 3 的 τ 不自洽**。用 `λ=1, x∈[-2,2]` 复算 `r(5)`：`τ=0 → −6.000`，`τ=0.5 → −6.0592 ≈ SPEC 所述 −6.06`。故 Fig. 10 插图用的是 `τ≈0.5`，而 Table 3 训练全用 `τ=0`。→ 两者都实现，`fig10` 预设 `τ=0.5` 复现插图，训练保持 `τ=0`（§2.2.4）。
- **F7｜观测索引顺序 ≠ 奖励索引顺序**。Eq. 43 的观测为 `(ε_h, ε_φ, ε_θ, ε_ψ, ε_p, ε_q, …)`，而 Eq. 41 的奖励为 `(ε_h, ε_p, ε_q, ε_φ, ε_θ, ε_ψ)`。这是极高频的索引错位 Bug。→ 契约层用**命名元组**而非裸下标传递（§3.2）。
- **F8｜`R_T = −1000` 必须是「终步加性惩罚 + terminated」，不能回写总回报**。回写总回报在在线 MDP 中不可实现，且破坏 Bellman 一致性。→ §2.4 给出精确语义与 Gymnasium 映射。
- **F9｜OU 噪声离散化必须用方差保持型**。朴素式 $x_{k+1}=x_k+\theta(\mu-x_k)dt+\sigma\sqrt{dt}\mathcal N$ 的平稳标准差是 $1.84\sigma$（实测 0.3697 对 0.2），使实际探索噪声**超出设计值 84%**。→ 必须用 $\sigma\sqrt{2\theta\,dt}$，此时平稳标准差恰为 $\sigma$（§2.3-B）。

---

## 1. 技术栈与仓库目录结构

### 1.1 `pyproject.toml`（由主控在 Stage 2→3 落盘，三个 Worker **只读**）

```toml
[project]
name = "rlc4aircraft"
version = "0.1.0"
description = "Reproduction of De Marco et al. (2023), Nonlinear Dynamics — DDPG for F-16 heading/altitude control"
requires-python = ">=3.11,<3.13"
dependencies = [
    "jsbsim>=1.3.3,<2.0",
    "numpy>=1.26,<3.0",
    "scipy>=1.11,<2.0",
    "torch>=2.4,<3.0",
    "gymnasium>=1.0,<2.0",
    "matplotlib>=3.8,<4.0",
    "pyyaml>=6.0,<7.0",
]

[dependency-groups]
dev = [
    "pytest>=8.0,<10.0",
    "pytest-cov>=5.0",
    "ruff>=0.6",
]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["src/rlc4aircraft"]

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-q --strict-markers"
markers = [
    "jsbsim: requires the real jsbsim engine (slow, skipped unless --runslow)",
    "slow: long-running integration test",
]
filterwarnings = ["error::RuntimeWarning"]

[tool.ruff]
line-length = 110
target-version = "py311"
src = ["src", "tests"]
```

**Python 版本约束依据（本机实证）**：`uv` 缓存中的 wheel 为 `jsbsim-1.3.3-cp311-cp311-macosx_10_9_universal2.whl`；本机 `uv python list` 仅提供 `cpython-3.11.18-macos-aarch64-none`。因此锁 `>=3.11,<3.13`，并在 Stage 3 首日由主控执行 `uv sync --python 3.11` 固化 `uv.lock`。若某 Worker 需要更高版本 Python，**必须提回主控**，不得自行放宽。

> **注意**：`jsbsim` 是 CPU-only 的 C++ 扩展（`_jsbsim.so`），无 CUDA/MPS 后端。这是 §2.7 设备策略的根本约束。

### 1.2 目录树与文件所有权

三个 Codex Worker 的文件所有权**完全正交，零重叠**。`contracts.py` / `config.py` / `units.py` / `pyproject.toml` / `configs/*.yaml` 由**主控**写入并冻结，Worker 只读。

```
RLC4Aircraftt/
├── pyproject.toml                    # [MAIN]  冻结
├── uv.lock                           # [MAIN]  冻结
├── README.md                         # [MAIN]
├── configs/                          # [MAIN]  全部 YAML 冻结
│   ├── default.yaml                  #   全局默认（含 §2 全部定型超参）
│   ├── train_baseline.yaml           #   覆盖：5000 ep / 150 step / 早停
│   ├── scenario1_heading_alt.yaml
│   ├── scenario2_waypoints.yaml
│   ├── scenario3_step_noise.yaml
│   └── scenario4_prey_chaser.yaml
├── src/rlc4aircraft/
│   ├── __init__.py                   # [MAIN]
│   ├── contracts.py                  # [MAIN]  ★ 唯一接口契约，§3
│   ├── config.py                     # [MAIN]  YAML→dataclass 装载器
│   ├── units.py                      # [MAIN]  ft/m, rad/deg, kt 常量与换算
│   │
│   ├── reward.py                     # [Codex-1]
│   ├── observation.py                # [Codex-1]
│   ├── env/                          # [Codex-1] 整个包
│   │   ├── __init__.py
│   │   ├── properties.py             #   JSBSim 属性名常量表（§2.5/§2.6）
│   │   ├── aircraft.py              #   FGFDMExec 薄封装（1 个实例 = 1 架 F-16）
│   │   ├── jsbsim_env.py            #   Gymnasium Env
│   │   └── ic.py                    #   初始条件构造（Table 1）
│   │
│   ├── agents/                       # [Codex-2] 整个包
│   │   ├── __init__.py
│   │   ├── networks.py              #   Actor / Critic
│   │   ├── replay_buffer.py
│   │   ├── noise.py                 #   OU / Gaussian 探索噪声
│   │   ├── ddpg.py                  #   agent: act / update / soft_update
│   │   └── checkpoint.py
│   ├── training/                     # [Codex-2] 整个包
│   │   ├── __init__.py
│   │   ├── trainer.py               #   主训练循环
│   │   └── callbacks.py             #   早停 / 日志 / 曲线落盘
│   │
│   ├── geodesy.py                    # [Codex-3]
│   ├── scenarios/                    # [Codex-3] 整个包
│   │   ├── __init__.py
│   │   ├── base.py                  #   ScenarioProtocol 实现基类
│   │   ├── waypoints.py             #   场景 2 + Eq.44/45
│   │   ├── step_noise.py            #   场景 3 + Table 6 噪声注入
│   │   ├── prey_chaser.py           #   场景 4（双机）
│   │   └── noise.py                 #   传感器噪声发生器
│   └── viz/                          # [Codex-3] 整个包
│       ├── __init__.py
│       ├── style.py
│       ├── figures.py               #   Figs. 10/12/13–17/19–26
│       └── tracks.py                #   Figs. 24/25/28 轨迹图
├── scripts/
│   ├── probe_jsbsim.py               # [Codex-1] F-16 属性实测报告
│   ├── train.py                      # [Codex-2]
│   ├── bench_device.py               # [Codex-2] CPU vs MPS 测速
│   ├── evaluate.py                   # [Codex-3] 单场景评估
│   ├── run_scenarios.py              # [Codex-3] 四大场景批量跑
│   └── make_figures.py               # [Codex-3] 论文图表复现
├── tests/
│   ├── conftest.py                   # [MAIN] 共享 fixture（--runslow 开关、FakeFlightEnv）
│   ├── test_contracts.py             # [MAIN] 契约不变量（索引/单位/维度）
│   ├── test_units.py                 # [Codex-1]
│   ├── test_reward.py                # [Codex-1]
│   ├── test_observation.py           # [Codex-1]
│   ├── test_env_jsbsim.py            # [Codex-1] 标记 @pytest.mark.jsbsim
│   ├── test_networks.py              # [Codex-2]
│   ├── test_replay.py                # [Codex-2]
│   ├── test_noise.py                 # [Codex-2]
│   ├── test_ddpg.py                  # [Codex-2]
│   ├── test_trainer.py               # [Codex-2]
│   ├── test_geodesy.py               # [Codex-3]
│   ├── test_scenarios.py             # [Codex-3]
│   └── test_viz.py                   # [Codex-3]
├── docs/
│   ├── PAPER_SPEC.md                 # 只读（永不修改）
│   ├── DESIGN_PLAN.md                # 本文件
│   └── STAGE3_HANDOFF.md             # [MAIN] 给三个 Worker 的分派单
└── artifacts/                        # 运行产物，全部 .gitignore
    ├── checkpoints/
    ├── runs/
    ├── figures/
    └── probe/
```

**并行安全的关键设计**：Codex-1 拥有 `env/**`、`observation.py`、`reward.py`；Codex-2 拥有 `agents/**`、`training/**`；Codex-3 拥有 `geodesy.py`、`scenarios/**`、`viz/**`。三者**没有任何共享可写文件**。Codex-2 与 Codex-3 对环境的全部依赖都通过 `contracts.py` 中的 `FlightEnvProtocol` 表达，并用 `tests/conftest.py` 提供的 `FakeFlightEnv` 做单元测试——**因此在 Codex-1 尚未交付前即可完成并自测**。

---

## 2. 论文缺省超参定型（逐条回应 SPEC §6.2）

### 2.1 项 1：Actor / Critic 网络架构

| 项 | 定型值 | 依据 |
| :--- | :--- | :--- |
| Actor 隐层 | `[400, 300]` | 论文用 MATLAB RL Toolbox 的 `DDPGAgent`；其连续动作空间默认结构为 Actor `[400,300]`、Critic `[400,300]`。这是与论文工具链一致的**唯一有据可依**的选择，优于 SPEC 举例的 `[256,256]`。 |
| Critic 隐层 | `[400, 300]` | 同上。状态输入与动作输入在**第一层之前拼接**（MATLAB 做法），而非双流。 |
| 激活函数 | `ReLU`（隐层） | MATLAB 默认 `relu`。 |
| Actor 输出 | `tanh` → 仿射映射至动作域 | 见下表 |
| Critic 输出 | 线性（无激活） | $Q\in\mathbb{R}$ |
| 隐层初始化 | PyTorch `nn.Linear` 默认（$U(-1/\sqrt{f_{in}}, 1/\sqrt{f_{in}})$） | 简单、稳定、可复现 |
| **输出层初始化** | **$U(-3\times10^{-3}, 3\times10^{-3})$（Actor 与 Critic 均是）** | 标准 DDPG 技巧。Actor 输出初值 ≈0 ⇒ **初始策略输出零杆位、零油门**。对 30 000 ft 起始的 F-16 这是**安全性硬需求**：若输出层用默认初始化，未训练策略会立刻给出大幅滚转指令，导致前若干回合全部坠机，浪费回放池。 |

**动作映射（精确公式，实现必须逐字照抄）**：

```
a_norm = tanh(z)                       # z = actor 输出, a_norm ∈ (-1, 1)^4
a_norm = clamp(a_norm, -1 + 1e-6, 1 - 1e-6)   # 防止 atanh/边界退化，见 §3.3

δ̃_a = a_norm[0]                       # ∈ [-1, 1]
δ̃_e = a_norm[1]                       # ∈ [-1, 1]
δ̃_r = a_norm[2]                       # ∈ [-1, 1]
δ̃_T = 0.5 * (a_norm[3] + 1.0)         # ∈ [0, 1]
```

> **为何 `δ̃_T` 用仿射而非 `abs`/`sigmoid`**：仿射保持「零杆位 ⇒ 50% 油门」的初始语义，与 §2.1 的输出层小初始化配合，使未训练策略处于近似巡航推力。用 `sigmoid` 会把初值压到 0.5 附近但梯度在饱和区偏小；用 `abs` 会引入在 0 处的不可导点。仿射是 MATLAB 对有界动作的标准做法。

### 2.2 项 2：观测特征缩放（与奖励解耦）

**问题量化**：初始 `|ε_h| = 3000 ft`，而 `|ε_φ|,|ε_θ|,α,β ~ O(0.1 rad)`，量级差 **约 $10^4$**。若直接喂原始值，Actor 第一层对 `ε_h` 的梯度将比角度项大四个数量级，等价于一个病态条件数的优化问题。

**核心设计决策（解耦）**：**缩放只发生在观测投影层，奖励永远使用原始物理单位（ft / rad / rad·s⁻¹）。** 两者从**同一个** `ErrorState` 数据类投影而来，杜绝「缩放值泄漏进奖励」或「原始值误入网络」：

```
                     ┌──────────────────────┐
   JSBSim telemetry  │  ErrorState (RAW)    │   ε_h[ft], ε_φ[rad], ε_p[rad/s], ...
  ──────────────────▶│  ★ 唯一真值，带单位  │
                     └──────┬────────┬──────┘
                            │        │
              obs_scale 投影 │        │ reward（恒用 RAW）
                            ▼        ▼
                     obs[13] ∈ ℝ   r ≤ 0  (Σ 6 通道)
```

**为什么用「固定仿射缩放」而不是 RunningNorm / LayerNorm**：
1. **冻结策略跨场景零样本部署**是论文的核心卖点。RunningNorm 的统计量依赖场景分布，一旦在场景 3（500 m 低空）或场景 4 中 drift，同一份权重会因归一化统计量不同而表现不同——直接破坏「同一策略、零重训」这一可复现性前提。固定缩放**保证观测映射与场景无关**。
2. LayerNorm 作用在 13 维混合语义向量上，会把「油门指令」与「高度误差」归一化到同等强度，破坏物理语义。
3. 固定缩放可离线验证、可写死进 checkpoint，复现性最强。

**定型缩放向量**（`configs/default.yaml` 的 `observation.scale`）：

| idx | 名称 | 单位 | scale | 满量程含义 |
| :---: | :--- | :--- | :---: | :--- |
| 0 | `eps_h` | ft | `1/2000` | ±2000 ft = 终止阈值 ⇒ 归一化 ±1.0 |
| 1 | `eps_phi` | rad | `1/π` | ±π = 最大可能角误差 ⇒ ±1.0 |
| 2 | `eps_theta` | rad | `1/π` | 同上 |
| 3 | `eps_psi` | rad | `1/π` | 同上（wrap 后） |
| 4 | `eps_p` | rad/s | `1/1.0` | ±1 rad/s（≈57°/s，远超 FCS 滚转率上限） |
| 5 | `eps_q` | rad/s | `1/1.0` | 同上 |
| 6 | `alpha` | rad | `1/0.5` | 0.5 rad ≈ 28.6°，接近 FCS 的 30° 防失速限幅 |
| 7 | `beta` | rad | `1/0.5` | |
| 8 | `delta_T` | norm | `1.0` | 已在 [0,1] |
| 9 | `delta_a` | norm | `1.0` | 已在 [-1,1] |
| 10 | `delta_e` | norm | `1.0` | 同上 |
| 11 | `delta_r` | norm | `1.0` | 同上 |
| 12 | `delta_f` | norm | `1.0` | LEF norm ∈ [0, 1] |

- **偏移**：全部 `0.0`（`χ` 各分量本身已是「误差」或「零均值化指令」，无需再减均值）。
- **裁剪**：`observation.clip: 2.0`（`None` 可关闭）。理由：`ε_h` 在终止前可短暂超过 2000 ft（例如坠机前），无界输入会让 Critic 在巨大输入上外推。裁剪到 ±2 只影响极端离群点，正常工况永不触发（可加断言统计裁剪率）。
- **`ε_ψ` 必须先用 `wrap_to_pi` 包裹再缩放**（SPEC T2）。顺序不可颠倒。

**验收不变量**：`test_observation.py` 必须断言
`assert np.allclose(obs, raw * scale)` 且 `clip` 生效前后对 `|raw*scale| ≤ 2` 的样本**逐位相同**。

### 2.3 项 3：DDPG 完整超参表

**A. 论文原值（SPEC Table 2/4，不可改）**

| 参数 | 值 | 备注 |
| :--- | :--- | :--- |
| 采样周期 $\Delta t$ | `0.2` s | 5 Hz 控制 |
| 每回合最大步数 | `150` | ⇒ 30.0 s |
| mini-batch | `256` | |
| Actor lr（Adam） | `1e-3` | |
| Critic lr（Adam） | `1e-3` | |
| 梯度裁剪（L2 norm，两者） | `1.0` | `torch.nn.utils.clip_grad_norm_` |
| 噪声标准差衰减 | `1e-5`（每 env step 乘性：$\sigma \leftarrow \sigma(1-10^{-5})$） | |
| 最大回合数 | `5000` | |
| 早停判据 | 连续 5 回合均值 $\ge -50$ | |
| 奖励 $\lambda,\ x_{\min},\ x_{\max},\ \tau$ | 见 SPEC Table 3（$\tau=0$） | |

**B. 缺失超参补全（本阶段定型）**

| 参数 | 定型值 | 依据与敏感性 |
| :--- | :--- | :--- |
| 折扣因子 $\gamma$ | **`0.99`** | 有效视界 $1/(1-\gamma)=100$ 步 = 20 s，与 30 s 回合、$\Delta t=0.2$ s 匹配。$\gamma^{150}=0.221$，末端折扣温和。$\gamma=0.995$ 会把视界拉到 200 步（40 s > 回合长度），末端需要靠终止惩罚承担目标，噪声更大。 |
| 目标网络软更新 $\tau_{\text{polyak}}$ | **`1e-3`** | 标准 DDPG。按每 env step 更新 1 次、~2900 回合收敛，时间常数 1000 次更新 ≈ 6.7 回合，平滑且不过慢。**注意符号**：SPEC E4 指出 Eq. 38 下标有误，必须实现 $\theta'\leftarrow\tau\theta+(1-\tau)\theta'$。 |
| 回放池容量 | **`1_000_000`** | 5000×150 = 750 000 步 < 1e6 ⇒ 全程不淘汰，最大程度去相关。内存估算：每条 `13×4 + 4×4 + 4 + 4 + 1`（按 float32 存 obs/next_obs/act/rew/done，加 episode 归属）= **约 168 B/条 ⇒ 168 MB**，24 GB RAM 下可接受。若 Stage 4 报告内存压力，降为 `5e5`（84 MB）。 |
| `warmup_steps` | **`1000`** | ≈6.7 回合。低于 batch 数×若干倍的策略更新会让早期 $Q$ 对极少数样本过拟合。MATLAB 默认行为是「回放池满 batch 才开始学」，1e3 略保守。 |
| `updates_per_step` | **`1`** | 论文耗时 6 h 51 m / 2889 回合 ≈ 8.5 s/回合，反推每次环境步约 1 次更新，与 DDPG 常规一致。 |
| 探索噪声类型 | **`ou`**（Ornstein–Uhlenbeck），保留 `gaussian` 选项作消融 | 论文用的是 MATLAB RL Toolbox，其对连续动作空间的 `DDPGAgent` 默认探索噪声即 OU（含 `StandardDeviationDecayRate`）。这与 SPEC「每步乘性衰减 $1-10^{-5}$」的描述完全对应——**乘性逐环境步衰减是 MATLAB OU 噪声的固有语义**，而非高斯噪声。故默认 OU 才是对论文的忠实还原。 |
| OU 参数 | $\theta=0.15$，$\mu=0$，`dt = 0.2`（= $\Delta t$） | 离散 OU（**方差保持型**）：$x_{k+1}=x_k+\theta(\mu-x_k)dt+\sigma\sqrt{2\theta\,dt}\,\mathcal{N}(0,1)$。此形式下平稳标准差恰为 $\sigma$（校验：$\theta=0.15,dt=0.2$ ⇒ $\text{var}/\sigma^2=1.0153$，$\text{std}/\sigma=1.0076$），故 $\sigma_0=0.2$ 确实意味着动作空间 ±0.2 的抖动。$\theta=0.15$ ⇒ 时间常数 6.7 s，与 30 s 回合相称，能产生持续数秒的机动指令而非高频抖动。**若误用朴素式 $x_{k+1}=x_k+\theta(\mu-x_k)dt+\sigma\sqrt{dt}\,\mathcal{N}$，平稳标准差会变成 $1.84\sigma$**（实测 0.3697 对 0.2），**噪声超出设计值 84%**，这是常见实现错误，`test_ou_stationarity` 专门拦截。 |
| $\sigma_0$ | **`0.2`**（在归一化动作空间） | 满量程 [-1,1] 的 20%。SPEC 建议 0.2–0.3，取保守端。 |
| $\sigma_{\min}$ | **`0.02`** | 衰减到底仍保留 2% 抖动，避免训练后段完全确定性导致回放池分布退化。 |
| 噪声应用位置 | **归一化动作空间**（`a_norm` 上加），**之后**再映射到物理动作并裁剪 | 因为 `δ̃_T ∈[0,1]` 与 `δ̃_{a,e,r} ∈[-1,1]` 尺度不同。若在物理空间加同方差噪声，油门噪声只有一半幅度。见 §3.3 的 `NoiseProtocol`。 |
| 噪声衰减数值校核 | $\sigma_0(1-10^{-5})^{150\times2889}=0.2\times(0.01312)=2.62\times10^{-3}$；而 $\sigma_{\min}=0.02$ 在**第 230 257 个环境步**（约第 1535 回合）即被触及 | 在论文收敛点（2889 回合）$\sigma$ 已被 `σ_min` 钳在 0.02，噪声实质消失——**与论文「收敛后行为平滑」的现象自洽**。注意：**默认配置下 `σ_min` 会在中途接管**，若 Stage 4 希望噪声一直衰减到接近 0，需把 `sigma_min` 降到 `1e-3` 或 `0.0`（均 YAML 可调）。 |

**C. 训练循环伪代码（Codex-2 必须照此实现）**

```
for episode in 1..max_episodes:
    obs ← env.reset(seed=episode_seed)
    ep_ret ← 0
    for t in 0..max_steps-1:
        a_norm_clean ← agent.act(obs, deterministic=True)
        noise_vec    ← noise.sample() if total_steps >= warmup_steps else zeros(4)
        a_norm       ← clip(a_norm_clean + noise_vec, -1, 1)   # see 2.3-B: noise lives in norm space
        a_phys       ← map_action_norm_to_physical(a_norm)
        next_obs, r, terminated, truncated, info ← env.step(a_phys)
        buffer.push(obs, a_norm, r, next_obs, terminated)   # ★ store a_norm, NOT a_phys
        obs ← next_obs;  ep_ret += r
        total_steps += 1
        noise.decay()                                  # sigma <- max(sigma*(1-decay), sigma_min)
        if total_steps >= warmup_steps:
            for _ in range(updates_per_step):
                agent.update(buffer.sample(batch_size))   # includes soft_update() inside
        if terminated or truncated:
            break
    log(ep_ret, t+1)
    if len(returns) >= 5 and mean(returns[-5:]) >= -50.0:
        break   # early stop
```

> **探索噪声在 warmup 期间为 0**：前 `warmup_steps` 步回放池不满、不更新，此时若仍加噪声只会污染早期数据分布且无收益。但从 `warmup_steps` 起噪声从 `σ0` **重新开始**衰减（`noise.reset()` 在 `total_steps == warmup_steps` 时调用一次），使 §2.3-B 的衰减预算与「实际探索步数」对齐。

> **★ 关键**：回放池存 `a_norm`（tanh 后的归一化动作）而非 `a_phys`。Critic 学习的是 $\mu(s)$ 的输出空间，若存物理动作会与 Actor 输出域错位。`a_norm` 可用 `a_phys` + 逆映射唯一还原，故 `info` 里同时给出两者。

### 2.4 项 5：终止条件与 $R_T=-1000$ 的 MDP 精确语义

这是全篇**最容易写错**的一节。定型如下。

**四个互斥的回合结束原因**（`info["termination_reason"]` 取值）：

| reason | 触发条件 | Gymnasium 标志 | 是否 bootstrap |
| :--- | :--- | :--- | :---: |
| `"time_limit_success"` | $t = T-1$（第 150 步）且 $|\epsilon_h| \le 2000$ ft | `truncated=True, terminated=False` | **是**（$\text{mask}=1$） |
| `"time_limit_fail"` | $t = T-1$ 且 $|\epsilon_h| > 2000$ ft | **`terminated=True, truncated=False`** | **否**（$\text{mask}=0$） |
| `"crash"` | $h \le h_{\min}$（默认 `50 ft`）或 `NaN`/`Inf` 出现 | `terminated=True` | 否 |
| `"lost_control"` | $V_T < v_{\min}$（默认 `50 ft/s`）或 $|h| > h_{\max}$（默认 `60 000 ft`） | `terminated=True` | 否 |

**奖励注入（Bellman 无偏的唯一正确写法）**：

```python
# 每步：r_k = Σ_{i=1..6} r(χ_i)          —— 严格 ≤ 0，见 §2.2 与 F5
# 终步：仅在 time_limit_fail 时追加，且标记 terminated
if reason == "time_limit_fail":
    r_k += terminal_penalty        # terminal_penalty = -1000.0
if reason == "crash":
    r_k += crash_penalty           # crash_penalty  = -1000.0（独立常量，便于分别调参）
```

**为什么必须「加性 + terminated」而不能「把总回报改写成 −1000」**：
- 在线训练时，总回报只有在回合结束后才知道，改写它无法参与当时那一次 `buffer.push` 的 $r$ 值，只能事后遍历回放池改写——引入离线后处理，破坏「experience replay 中 (s,a,r,s') 的 r 就是环境真实反馈」的一致性。若忘了同步改写 `next_obs` 的终止标志，$Q$ 目标会变成 $r_{\text{原始}}+\gamma\max Q'$，**系统性高估**，训练后期出现回报崩塌。
- 加性写法给出精确目标 $y = r_{149} + (-1000)$，配合 $\text{mask}=0$ 使 $y=r_{149}-1000$，Bellman backup **数学无偏**。
- 因此 `test_ddpg.py` 必须断言：对 `terminated=True` 的样本，$y$ **不含** $\gamma\max_{a'}Q'$ 项（可在 mock 上注入已知 $Q'$ 验证）。

**与 Fig. 12「$R_T=-1000$」的对应关系（需在主控/审计层明确记录）**：加性写法下回合总回报为 $\sum_{k=0}^{149} r_k - 1000$。对**失败**回合，前 149 步惩罚通常已达数百至数千，故总回报量级在 $-1000$ 至 $-4000$。论文文字说的「$R_T=-1000$」应理解为**该失败惩罚项的标志性量级**，而非总回报的精确值。`configs/default.yaml` 提供：

```yaml
reward:
  terminal_penalty: -1000.0
  # 若 Stage 4 审计坚持要求总回报恰为 -1000，可切到 "clamp"，但会破坏 Bellman 一致性，
  # 默认关闭；该选项仅用于与论文曲线"图形对齐"，不用于训练。
  terminal_penalty_mode: "additive"   # additive | clamp_return  (clamp_return 仅用于画图复现)
```

**为什么 `time_limit_success` 必须 truncate 而非 terminate**：30 s 后飞机**并没有进入吸收态**，它继续存在。标记 terminated 会让 $\gamma\max Q'$ 在每个成功回合末被清零，人为压低所有接近目标的状态值估计，等价于把「30 s 后世界结束」编码进价值函数。这是 Gymnasium 分 `terminated`/`truncated` 的正是原因。

**早停保护阈值定型**（SPEC §6.2.5）：
- `h_min = 50.0 ft`（论文飞行包线下限远高于此，正常工况不触发；取 50 而非 100，避免场景 3 的 500 m 低空段因瞬时下沉误触）
- `v_min = 50.0 ft/s`（15.2 m/s。F-16 失速速度约 130 kt ≈ 219 ft/s，取 50 只捕获真正失控）
- `h_max = 60_000 ft`
- 三者均可在 YAML 覆盖；`terminate_on_guard: true` 默认开启。

### 2.5 项 6/T5：JSBSim 属性映射与实测规范（**含 F1/F2/F3/F4 实证结论**）

#### 2.5.1 动作 → JSBSim 输入属性（4 路，已实证）

| idx | 动作 | JSBSim 输入属性 | 智能体范围 | 内部 FCS 链（引自真实 `f16.xml`） |
| :---: | :--- | :--- | :--- | :--- |
| 0 | `δ̃_a` | `fcs/aileron-cmd-norm` | `[-1,1]` | `+ fcs/roll-rate-pid(kp3.0,ki5e-4,kd-1.25e-3)` → `summer` → **`clipto ±1`** → `fcs/roll-rate-command` → `aerosurface_scale ±0.375 rad` → `fcs/aileron-pos-rad` |
| 1 | `δ̃_e` | `fcs/elevator-cmd-norm` | `[-1,1]` | `+ pitch-trim` → **`clipto [-1, +0.44]`**（9G/4G 非对称限幅）→ `elevator-scheduler`（α 调度表）→ g-load PID（kp0.3,ki0.025）→ `clipto ±1` → `kinematic 0.3s` → `aerosurface_scale ±0.436 rad` → `fcs/elevator-pos-rad` |
| 2 | `δ̃_r` | `fcs/rudder-cmd-norm` | `[-1,1]` | `+ yaw-trim` → yaw-load PID（kp0.1055）→ `clipto ±1` → `kinematic 0.4s` → `aerosurface_scale ±0.524 rad` → `fcs/rudder-pos-rad` |
| 3 | `δ̃_T` | `fcs/throttle-cmd-norm` | `[0,1]` | **`pure_gain ×2`** → `fcs/throttle-pos-norm ∈ [0,2]`（≥1 进加力） |

**实证换算**：`±0.375 rad = ±21.49°`（副翼）、`±0.436 rad = ±24.98°`（升降舵）、`±0.524 rad = ±30.02°`（方向舵）。SPEC §2.3 表中「副翼 ≈ ±21.5°」与实物一致。

**FCS 使能门限**（来自真实 XML，用于解释低空场景行为）：滚转 PID `vc < 20 kt` 停用；俯仰 PID `vc < 5 kt` 停用；偏航 PID `vc < 10 kt` 停用。

#### 2.5.2 13 维观测中的第 13 维 `δ̃_f`（**F2/F3，本阶段最重要的纠错**）

**结论：第 13 维使用 `fcs/lef-pos-norm`（前缘襟翼），默认不得使用 `fcs/flap-pos-norm`。**

依据链：
1. `fcs/flap-pos-norm` 在 `f16.xml` 中**从未被任何 `<output>` 写入**。C++ 侧确实注册了该属性（存在于 `_jsbsim.so` 字符串表），默认 `0.0` 且永不变。用它作观测 ⇒ **恒为 0 的死输入**，网络白拿一个无效维度，且**不会报错**。
2. 真实 LEF 调度（`f16.xml` 第 806–831 行）：

   ```xml
   <switch name="fcs/lef-pos-rad">
     <default value="0.0"/>
     <test logic="AND" value="-0.0349">  fcs/gear-wow eq 1  &  gear/gear-pos-norm gt 0 </test>
     <test logic="AND" value="0.436">    gear/gear-pos-norm eq 0 & aero/alpha-rad gt 0.2618 </test>   <!-- α>15° → 25° -->
     <test logic="AND" value="0.262">    fcs/gear-wow eq 0 & aero/alpha-rad gt 0.0873 </test>        <!-- α>5°  → 15° -->
     <test logic="AND" value="-0.0349">  velocities/mach gt 0.9 </test>
   </switch>
   <pure_gain name="fcs/lef-pos-norm"><input>fcs/lef-pos-rad</input><gain>2.293578</gain></pure_gain>
   ```
   ⇒ `fcs/lef-pos-norm ∈ {0.000 (−2° 收起), 0.601 (15°), 1.000 (25°)}`（校验：`0.262×2.293578 = 0.6009`，`0.436×2.293578 = 0.9999`）。
3. **SPEC §5.1 引述的论文 Fig. 15 现象「俯冲期前缘襟翼自动偏转至 15°–25°」被上式逐字复现**——α 在俯冲中跨越 5° 与 15° 两个阈值，恰好落在 15°/25° 两档。这是「论文用的正是官方 `f16.xml`」的直接证据，也确认 δ̃_f 指 LEF。
4. 为什么不是 TEF：TEF 触发条件是 `velocities/vc-kts < 250`（⇒ `fcs/tef-pos-rad = 0.349 rad = 20°`）。在 30 000 ft / M0.75，ISA 下 $T=228.7$ K、$p=30090$ Pa、$\sigma=0.374$，TAS = 442 kt，**压缩性修正后的 CAS ≈ 283 kt > 250 kt** ⇒ **TEF 不展开**。故训练包线内 TEF 恒 0，无法复现 Fig. 15。（旁证：`fcs/tef-pos-norm` 经 `gain 2.864789`，`0.349×2.864789=1.000`。）

**配置项**（`observation.flap_channel`）：

| 取值 | 实现的观测值 | 用途 |
| :--- | :--- | :--- |
| `"lef"`（**默认**） | `fcs/lef-pos-norm` | 与论文 Fig. 15 一致 |
| `"tef"` | `fcs/tef-pos-norm` | 消融 / 场景 3 低空段（h=500 m 时 CAS 可低于 250 kt，TEF 会展开） |
| `"both"` | `clip(lef_norm + tef_norm, -1, 1)` | 全域覆盖，但会偏离论文语义 |

> **`tef_norm` 在场景 3 会非零**：500 m / ~180 m/s TAS 时 CAS ≈ 175 kt < 250 ⇒ TEF = 20°。这意味着**若 `flap_channel="tef"`，训练分布（恒 0）与部署分布（0 或 20°）会失配**。这正是默认选 `lef` 的第二个理由；`lef` 在两处都随 α 变化，分布更稳。

#### 2.5.3 输出遥测属性表（供 `env/properties.py` 逐字定义）

全部已用 `strings _jsbsim.so` 在真实二进制上核验存在：

| 物理量 | 属性名 | 单位 | 备注 |
| :--- | :--- | :--- | :--- |
| 高度（SL） | `position/h-sl-ft` | ft | **主用**。`position/h-sl-meters` 亦存在 |
| 纬度 | `position/lat-geod-deg` | deg | **必须用 geodetic**（F4） |
| 经度 | `position/long-gc-deg` | deg | WGS-84 下大地经度 = 地心经度，无歧义 |
| 滚转/俯仰/航向 | `attitude/phi-rad`, `attitude/theta-rad`, `attitude/psi-rad` | rad | `attitude/heading-true-rad` 为真航向别名 |
| 机体速度 | `velocities/u-fps`, `velocities/v-fps`, `velocities/w-fps` | ft/s | |
| 角速率 | `velocities/p-rad_sec`, `velocities/q-rad_sec`, `velocities/r-rad_sec` | rad/s | |
| 攻角/侧滑角 | `aero/alpha-rad`, `aero/beta-rad` | rad | |
| 马赫数 | `velocities/mach` | — | |
| 校正空速 | `velocities/vc-kts` | kt | TEF/LEF 门限判据 |
| 法向过载 | `accelerations/n-pilot-z-norm` | g | Fig. 17 用 |
| 航迹倾角 | `flight-path/gamma-rad` | rad | |
| 动压 | `aero/qbar-psf` | psf | |
| 前后缘襟翼 | `fcs/lef-pos-norm`, `fcs/tef-pos-norm` | norm | §2.5.2 |
| 舵面（rad） | `fcs/aileron-pos-rad`, `fcs/elevator-pos-rad`, `fcs/rudder-pos-rad` | rad | 左右副翼另有 `left/right-aileron-pos-rad` |
| 舵面（norm） | `fcs/left-aileron-pos-norm`, `fcs/elevator-pos-norm`, `fcs/rudder-pos-norm` | norm | |
| 油门 | `fcs/throttle-pos-norm` | — | ∈[0,2]，>1 为加力 |
| 减速板 | `fcs/speedbrake-pos-rad`, `fcs/speedbrake-pos-deg` | rad/deg | |
| 推力 | `propulsion/engine[0]/thrust-lbs` | lbf | 探测用 |
| 仿真时刻 | `simulation/sim-time-sec` | s | |
| 时间步 | `simulation/dt` | s | |

> **`propulsion/engine[0]/...` 索引**：JSBSim 属性名用方括号索引。C++ 侧模板为 `propulsion/engine[#]/thrust-lbs`。Stage 3 的 `probe_jsbsim.py` 必须**先打印 `get_property_catalog()` 中所有 `propulsion/engine` 开头的项**确认真实索引（0 起还是 1 起），再写死。这是 `probe_jsbsim.py` 的必做项。

#### 2.5.4 物理积分步长（SPEC T3）

- **定型**：`dt_sim = 1/120 s`，每 RL 步 **24 个物理子步**，合计 0.2 s。
- 依据：$1/120 = 8.33$ ms，远小于 F-16 短周期 $\approx 1/1.5$ Hz 与 FCS 的 `kinematic` 速率限制时间常数（副翼 0.3 s / 升降舵 0.3 s / 方向舵 0.4 s），也小于 JSBSim FCS 内 PID 的数值稳定要求。$1/60$ 亦可（12 子步）——`configs/default.yaml` 暴露 `physics_dt: 0.008333333333` 与 `substeps: 24`，两者**必须满足 `physics_dt * substeps == control_dt` 的断言**（`test_env_jsbsim.py` 校验）。
- **不可用单步 0.2 s 直接积分**：F-16 在 30 000 ft、M0.75 时推力响应与舵面速率限制的时间尺度为百毫秒级，0.2 s 的显式积分会引起数值发散或自激振荡。
- 积分器沿用 `f16.xml` 默认（不手动改 `simulation/integrator/*`，其合法值为 0–5，默认即 Adams–Bashforth 类多步法）。`probe_jsbsim.py` 应打印 4 个 `simulation/integrator/*` 的实际值存档。

#### 2.5.5 初始条件（Table 1）——**绝不能用 `reset00.xml`**

`f16.xml` 同目录的 `reset00.xml` 是**跑道起飞态**：`altitude = 5.5 ft`、`psi = 180°`、`uvw = 0`。若误用，飞机从地面静止开始，所有回合立即 `crash`。

**定型 IC**（`env/ic.py`）：

| 量 | 值 | 属性设置方式 |
| :--- | :--- | :--- |
| `h` | 30 000 ft | `ic/h-sl-ft` 或 `fdm["ic/h-sl-ft"]` |
| `u` | 750 ft/s | `ic/vt-fps` = 750 且 `ic/alpha-rad = ic/beta-rad = 0` |
| `v, w` | 0, 0 | 由 α=β=0 + `vt-fps` 唯一确定 |
| 纬度 | 47.0° N | `ic/lat-geod-deg` |
| 经度 | 122.0° E | `ic/long-gc-deg` |
| `φ, θ` | 0°, 0° | `ic/phi-rad`, `ic/theta-rad` |
| `ψ` | $\mathcal{U}(0, 360°)$，`reset(seed)` 控制 | `ic/psi-true-rad` |
| 角速率 | 0 | `ic/p-rad_sec` 等 = 0 |
| 油门初值 | `fcs/throttle-cmd-norm = 0.5` | 避免 `run_ic` 瞬间推力为 0 导致速度下跌 |

**实现顺序（必须严格）**：
```
fdm = jsbsim.FGFDMExec(jsbsim.get_default_root_dir())
fdm.set_dt(physics_dt)
fdm.load_model("f16")              # 会一并加载 engine/F100-PW-229.xml
set all ic/* properties
fdm.run_ic()                        # 初始化但不积分（dt=0）
```
**禁止**在 `run_ic()` 之后、第一次 `run()` 之前读 `position/*`（此时为 `run_ic` 的稳态值，可用）；也禁止依赖 `ic/` 属性的读取（`ic/*` 是**只写**语义，写入后读取无意义）。所有状态一律从 `position/*` / `attitude/*` / `velocities/*` 读取。

**平飞配平问题（重要风险，R3）**：Table 1 给的是机体系 $u=750$ ft/s、$v=w=0$、$\theta=0$、$\phi=0$，这不是配平态——升力 $L = \frac12\rho V^2 S C_L$，在 30 000 ft、$V=750$ ft/s 下需 $C_L \approx 0.27$，对应 α 约 $2$–$3°$。故**回合开始后飞机会轻微下沉与抬头**。论文同样如此（其策略需主动拉杆维持）。因此：
- **不要**在 `reset()` 里调用 `fdm.get_ic().trim_requested()` 做全配平——那会改变初始 α，偏离 Table 1。
- 但**必须**在 `probe_jsbsim.py` 中做一次「零动作自由响应」记录：`a = [0,0,0,0.5]` 保持 30 s 不施控，记录 $h(t)$、$\theta(t)$、$\alpha(t)$。若 30 s 内下沉超过 2000 ft，说明 IC 或油门初值需修正（可作为设计回归基线存档到 `artifacts/probe/free_response.csv`）。

### 2.6 项 7：场景 2/3/4 补全设计

#### 2.6.0 基线训练任务与场景 1（SPEC Sect. 4.1 / 4.2.1）——**此前易漏，此处补齐**

训练任务（Sect. 4.1）与验证场景 1（Sect. 4.2.1）**共用同一个定值参考**，二者仅初值/时长不同。这是**整篇复现的核心任务**，Codex-1 的 `env` 与 Codex-2 的 `trainer` 都依赖它，故必须先钉死。

**参考指令（恒定，不随时间变化）**：

| 量 | 值 | 说明 |
| :--- | ---: | :--- |
| $h_c$ | **`27000.0` ft**（8 229.6 m） | SPEC Table 1 目标态 |
| $\psi_c$ | **`0.0` rad**（0°，正北） | SPEC Table 1 目标态 |
| $\phi_c,\ \theta_c$ | `0.0`, `0.0` rad | 机翼/机身水平 |
| $p_c,\ q_c$ | `0.0`, `0.0` rad/s | 无滚转/俯仰速率 |

> **单位陷阱**：$h_c$ 必须在**环境内部保持 ft**（与 `position/h-sl-ft` 同单位），不得中途转 m。8 229.6 m 仅用于绘图轴标签。`configs/default.yaml` 的 `command:` 块给 ft。

**训练回合（`train_baseline.yaml`）**：

```yaml
command:                       # 恒定参考
  h_c_ft: 27000.0
  psi_c_rad: 0.0
  phi_c_rad: 0.0
  theta_c_rad: 0.0
  p_c_rad_s: 0.0
  q_c_rad_s: 0.0
scenario:
  name: scenario1
  duration_s: 30.0             # = 150 步 × 0.2 s
  psi0_random: true            # 训练/场景1均：ψ(0) ~ U(0, 360°)
```

**为什么训练与场景 1 都随机化 $\psi(0)$**：SPEC Table 1 明确 $\psi$ 为 $\mathcal{U}(0,360°)$。这迫使策略学会**任意初始航向下都能转回 0°**，是跨包线泛化能力的来源，也是场景 2/3/4 零样本部署成立的前提。**不得**为了「让曲线好看」而把 $\psi(0)$ 固定。

**场景 1 与训练的唯一差异**：场景 1 用**典型测试初值 $\psi(0)\approx 95°$**（SPEC §5.1 指定的代表值），以复现 Figs. 13–17 的那一条具体轨迹；训练则用随机 $\psi(0)$。故 `scenario1_heading_alt.yaml` 为：

```yaml
inherit: default.yaml
scenario:
  name: scenario1
  duration_s: 30.0
  psi0_random: false
  psi0_deg: 95.0               # 复现 Figs. 13-17
  policy:
    deterministic: true        # 冻结策略，无探索噪声
    noise: false
```

**验收判据（供 Stage 4 对照论文 Figs. 14–17，SPEC §5.1）**：
- $t\in[0,12]$ s 完成**左转 + 俯冲**（因 $\psi(0)=95°$，需向左转 95° 到 0°）；
- $t\gtrsim 15$ s 后 $h\to 8\,230$ m、$\psi,\phi,\theta\to 0°$、$\beta\to 0°$、$\alpha\to\sim0.7°$；
- $t\in[12,22]$ s 内 `fcs/throttle-pos-norm > 1.0`（进加力）；
- $M\in[0.65, 0.91]$，$n_{z,\text{pilot}}\in[-3.5,+4.5]$ g；
- `fcs/lef-pos-deg`（或 `lef-pos-norm` 换算）在俯冲期落在 **15°–25°**（即 `lef-pos-norm ∈ {0.601, 1.0}`，见 §2.5.2）。

> 这些**不是硬断言**（不训练到论文水平就达不到），而是 **Stage 4 的定性核对清单**。`test_viz.py` 只验证绘图函数能跑通，不验证物理量落入上述区间。

#### 2.6.1 场景 2：10 航路点三维序列跟踪

**切换半径 $R_{\text{wp}}$**：定型 **`800 m`**（`scenario2.switch_radius_m: 800.0`）。归一化网格上的可调范围为 500–1000 m。参考点：47°N 处 0.0072° 纬度 ≈ 800.6 m。

**Haversine 距离（`geodesy.haversine_m`）**——定型用球面平均半径 $R = 6\,371\,000$ m：

$$a=\sin^2\!\frac{\Delta\phi}{2}+\cos\phi_1\cos\phi_2\sin^2\!\frac{\Delta\lambda}{2},\qquad d=2R\arcsin\sqrt{a}$$

**大圆前向方位角（`geodesy.initial_bearing_deg`）**——按 SPEC 勘误 **E3**，默认采用**标准**形式（乘 `cos φ₂` 即目标纬度余弦），并保留 `compat_printed=True` 开关复现印刷版：

$$\psi_c=\operatorname{atan2}\big(\sin\Delta\lambda\cos\phi_2,\ \cos\phi_1\sin\phi_2-\sin\phi_1\cos\phi_2\cos\Delta\lambda\big)\bmod 360°$$

**10 航点固定序列（对齐 Fig. 24）**。SPEC 只给了 10 个高度值，未给经纬度。本阶段按「总航程 ≈ 250 s × 250 m/s ≈ 62 km」「空域落在 47°00′–47°22′N / 121°45′–122°05′E」「航向有 7 个明显不同的转弯、含 ≥2 次大角度折返」三个约束做了几何反演，**得到下表（默认 `waypoints.fixed`）**：

| # | 纬度 (°N) | 经度 (°E) | 高度 $h_c$ (m) | 段长 (m) | 段航向 (°) | Δh (m) |
| :---: | :--- | :--- | ---: | ---: | ---: | ---: |
| 起点 | 47.0000 | 122.0000 | (9 144) | — | — | — |
| 1 | 47.0350 | 122.0300 | 7 382 | 4 508 | 30.3 | −1 762 |
| 2 | 47.0700 | 122.0700 | 6 277 | 4 933 | 37.9 | −1 105 |
| 3 | 47.1200 | 122.0350 | 7 841 | 6 159 | 334.5 | +1 564 |
| 4 | 47.0900 | 121.9650 | 6 871 | 6 261 | 237.8 | − 970 |
| 5 | 47.1450 | 121.9350 | 8 588 | 6 523 | 339.7 | +1 717 |
| 6 | 47.2000 | 122.0000 | 8 481 | 7 845 | 38.8 | − 107 |
| 7 | 47.1650 | 122.0600 | 10 150 | 5 976 | 130.6 | +1 669 |
| 8 | 47.2300 | 122.0450 | 10 421 | 7 316 | 351.1 | + 271 |
| 9 | 47.2800 | 121.9700 | 12 157 | 7 934 | 314.5 | +1 736 |
| 10 | 47.2450 | 121.8850 | 11 506 | 7 503 | 238.8 | − 651 |

总航程 **64.96 km** ⇒ 250–260 m/s 下 **250–260 s**，与 SPEC 的「约 255 s」吻合。空域包络：纬 47.0000–47.2800（31 km）、经 121.8850–122.0700（14 km），位于论文的 40.8 km × 25.3 km 空域之内。**这仍是从图表反演的估算，不是论文原始坐标**；`scenario2.random.enabled` 提供随机生成器，`fixed` 序列的最终校准由 Stage 3 对照 Fig. 24 完成（列为 R6 风险）。

> 注：SPEC §5.2 称空域「约 40 km × 40 km」，但按其自给的 47°00′–47°22′N、121°45′–122°05′E 计算实为 **40.8 km × 25.3 km**（经度跨度在 47°N 处收缩 $\cos 47° = 0.682$）。本设计按后者。

**随机航点生成器**（`WaypointGenerator`）：
- 采样：以起点为中心、`radius_max_m = 12000` 的圆盘内均匀采样下一航点（拒绝采样保证 $\ge$ `min_leg_m = 3000`）；
- 高度：$\mathcal{U}(2000, 12500)$ m（覆盖论文 7382–12157 m 并留裕度），单段 $|\Delta h| \le 2000$ m；
- 种子：`np.random.default_rng(seed)`，种子写入 `info`。

**Eq. 45 误差更新**：$\epsilon_h = h_{c,i}-h$，$\epsilon_\psi = \text{wrap\_to\_pi}(\psi_{c,i}-\psi)$。高度与航向均用**当前活动航点**。

#### 2.6.2 场景 3：阶跃参考 + Table 6 高斯噪声

**阶跃参考**（`scenario3.steps`，总 240 s，完全照 SPEC）：

| 时段 | $h_c$ | $\psi_c$ |
| :--- | ---: | ---: |
| [0, 80) s | 500 m | 350° |
| [80, 160) s | 2 000 m | 60° |
| [160, 240] s | 500 m | 350° |

**噪声注入位置（本阶段定型，并明确与论文的差异）**：

- **只做观测层注入**（`scenarios/noise.py`），**不注入 JSBSim 内部 FCS**。
- **顺序（关键）**：噪声先加到原始状态，再计算误差与观测。即
  ```
  h_noisy = h + N(0, σ_h)        # σ_h = 1.0 m
  ε_h = h_c - h_noisy            # ← 噪声因此进入奖励
  ψ_noisy = wrap(ψ + N(0,σ_ψ));  ε_ψ = wrap(ψ_c - ψ_noisy)
  α_noisy, β_noisy 直接作为 obs[6], obs[7]
  p_noisy, q_noisy → ε_p, ε_q；φ, θ 同理
  ```
- **单位纪律（SPEC T1 陷阱）**：Table 6 的 σ 以 **米/弧度** 给出。$h$ 噪声 $\sigma=1.0$ m 必须先在**米制**产生，再转 ft 参与 $\epsilon_h$：`h_noisy_ft = h_ft + N(0,1.0)/0.3048`。若直接从 ft 侧加 1.0，噪声会被低估 3.28 倍。`test_scenarios.py` 必须统计 10 000 样本的样本方差并断言 $\sigma_{\text{recovered}} = 3.281 \pm 5\%$ ft。
- **与论文的差异（必须在本文档与最终报告中标明）**：SPEC §5.3 注记「原论文称也反馈至 FCS」。论文的 MATLAB 实现可以在 Simulink 层面对 FCS 输入做扰动；本复现用 JSBSim 内建 C++ `<flight_control>`，其传感链不可从 Python 外部注入。若强行用 property 扰动 `aero/alpha-rad` 等**状态属性**，JSBSim 下一子步会立即用真实气动力重算覆盖，扰动无效且会制造自相矛盾的状态。故：
  > **声明**：场景 3 的噪声施加在「智能体的观测通道」，即 RL 策略看到的量被污染，而飞机的内环 FCS 仍使用真实状态。这保留论文的**核心验证意图**（策略对传感器噪声的鲁棒性），但不复现「FCS 反馈也被污染」这一枝节。此偏差须写入 Stage 4 报告的「已知偏差」表。

**噪声通道表**（`scenarios.noise.channels`）：

| 通道 | 单位 | σ² | σ | 注入方式 |
| :--- | :--- | ---: | ---: | :--- |
| `p, q, r` | rad/s | 0.01 | 0.1 | 加性高斯 |
| `h` | m | 1.0 | 1.0 | 加性高斯（米制，后转 ft） |
| `psi, theta, phi` | rad | 0.01 | 0.1 | 加性高斯，`psi` 结果 wrap |
| `alpha, beta` | rad | 0.01 | 0.1 | 加性高斯 |

噪声序列用独立 `np.random.default_rng(seed + stream_id)`，保证与航向/航点随机数解耦。

#### 2.6.3 场景 4：双机 Prey–Chaser

- **架构**：**2 个独立 `FGFDMExec` 实例**（同一进程内），各自一个 `F16Aircraft` 封装；**同一个冻结策略对象**（`policy.eval()`、无噪声）分别前向计算两次。**不得共享 `FGFDMExec` 实例**。
- **初始偏置（定型）**：Prey 用 Table 1 的 IC（ψ 固定为 `prey_psi0_deg = 0`）。Chaser 在 Prey 初始位置基础上：

  | 量 | 值 | 说明 |
  | :--- | :--- | :--- |
  | 位置偏置 | 沿初始航向反方向 **6 000 m**，横向 **−800 m**（右偏） | 形成「尾后偏右」的待机位 |
  | 高度偏置 | **−300 m** | 略低于 Prey，迫使策略爬升追击；也避免初始即为完美尾随 |
  | 速度 | 750 ft/s（同 Prey） | |
  | 航向 | 与 Prey 同向 | |

  均可在 YAML 覆盖（`scenario4.chaser.offset_n_m`, `offset_e_m`, `offset_h_m`）。
- **虚拟航点采样频率**：定型 **每控制步 = 5 Hz**（`scenario4.chaser.target_update_hz: 5.0`）。理由：论文追求「主动切内圈」，需要及时的目标信息；1 Hz 会让 Chaser 在 Prey 急转时明显滞后，反而无法复现「切内圈」现象。可选 1 Hz 做消融。
- **Chaser 参考生成**：把 Prey 当前位置当成虚拟航点，套用 Eq. 44/45：
  ```
  ψ_c^{chaser} = initial_bearing(chaser_pos → prey_pos)
  h_c^{chaser} = h_prey          (+ optional lead: 见下)
  ε_ψ = wrap(ψ_c - ψ_chaser);  ε_h = h_c - h_chaser
  ```
- **可选前置瞄准点（默认关闭）**：`lead_time_s: 0.0`。若设为 >0，虚拟航点取 Prey 的**速度外推点**（前向 `v_prey × lead_time`）。默认 0，忠实论文。
- **Prey 引导**：完全复用场景 2 的 10 航点逻辑（与 Fig. 28 一致，航点高度同 §2.6.1 表）。
- **统计指标**（`info` 与报告）：
  - `range_m`（两机三维距离）时序、`min_range_m`、`time_in_cone_s`（距离 < 1 000 m 且视线角 < 20°）；
  - `overshoot_count`（`range` 出现局部极小后 30 s 内回升 > 2 000 m 记一次）；
  - `mean_range_m`、`range_p95_m`。
- **判定**：不设「成功/失败」二值结论，只输出上述连续指标（论文为定性展示）。

### 2.7 项 8：Apple M4 Pro 计算设备策略

**结论：默认 `cpu`。`mps` 仅作对照实验。**

| 事实 | 推演 |
| :--- | :--- |
| `jsbsim` 是 CPU-only C++ 扩展 | 物理仿真**不可能**上 GPU/MPS |
| 网络规模 | Actor `13→400→300→4` = 5 600 + 120 300 + 1 204 = **127 104** 参数；Critic `(13+4)→400→300→1` = 6 800 + 120 300 + 301 = **127 801** 参数（合计 254 905） |
| 单次前向 + 反向（batch 256） | CPU 上约 **0.3–0.6 ms**；MPS 上因 kernel launch 与主机↔设备拷贝（统一内存但仍需同步）约 **1–3 ms**，且**小张量并行度不足** |
| 每 env step 的物理开销 | 24 子步 × ~0.1–0.2 ms ≈ **2.4–4.8 ms**（Python↔C++ 属性读写占主导） |
| **结论** | 物理已是瓶颈，MPS 只会额外增加约 1–2 ms/步的同步开销 ⇒ **纯 CPU 更快** |

**定型**：
```yaml
device:
  torch_device: "cpu"       # auto | cpu | mps
  torch_num_threads: 2      # 小 MLP 用 2 线程；>4 反而因线程争用变慢
```
- `"auto"` 的解析规则：若模型总参数 < 1e6 ⇒ `cpu`；否则 `mps`（为将来更大网络留口）。
- `scripts/bench_device.py`（Codex-2）必须输出：`cpu` vs `mps` 各跑 200 次 `update()` 的 wall time、2000 次 `act()` 的 wall time，落盘 `artifacts/probe/bench_device.json`。**测速结果是 Stage 4 的验收证据之一。**
- **禁止**为提速而多进程并行跑多个 `FGFDMExec`：24 GB RAM 下每实例约几百 MB，技术上可行，但会破坏「固定种子 ⇒ 可复现」的确定性（进程调度顺序影响跨进程 RNG 协调），且 150 步回合本身很短，加速收益不确定。若需加速，走「单进程内批量环境（vectorized env）」路线，列为**非目标（out of scope）**。

---

## 3. 公共接口契约

> 由主控在 Stage 2→3 边界落盘为 `src/rlc4aircraft/contracts.py`、`config.py`、`units.py`。三个 Codex Worker **只读**。任何 Worker 认为需要修改契约，必须**提回主控**，不得自行改签名或加字段。

### 3.1 `units.py`（常量）

```python
"""Unit conversion constants. NO function should hard-code these numbers elsewhere."""
FT_PER_M     = 3.280839895013123      # 1 m = 3.28084 ft
M_PER_FT     = 0.3048
RAD_PER_DEG  = math.pi / 180.0
DEG_PER_RAD  = 180.0 / math.pi
KT_PER_MPS   = 1.9438444924406046     # 1 m/s = 1.94384 kt
FPS_PER_MPS  = 3.280839895013123
EARTH_RADIUS_M = 6_371_000.0          # spherical mean radius used by geodesy
G_STANDARD   = 9.80665                # m/s^2
```

### 3.2 `contracts.py`（完整蓝图）

```python
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal, Mapping, Protocol, Sequence, runtime_checkable

import numpy as np

# =============================================================================
# 1. Dimension constants and index orders  (SPEC Eq. 20, 41, 43)
# =============================================================================

OBS_DIM: int = 13
ACTION_DIM: int = 4
REWARD_DIM: int = 6

# --- Observation vector chi, Eq. (43). ORDER IS CONTRACTUAL. DO NOT REORDER. ---
OBS_NAMES: tuple[str, ...] = (
    "eps_h", "eps_phi", "eps_theta", "eps_psi", "eps_p", "eps_q",
    "alpha", "beta", "delta_T", "delta_a", "delta_e", "delta_r", "delta_f",
)
OBS_UNITS: tuple[str, ...] = (
    "ft", "rad", "rad", "rad", "rad/s", "rad/s",
    "rad", "rad", "norm", "norm", "norm", "norm", "norm",
)
OBS_INDEX: dict[str, int] = {n: i for i, n in enumerate(OBS_NAMES)}

# --- Action vector, Eq. (20). ORDER IS CONTRACTUAL. ---
ACT_NAMES: tuple[str, ...] = ("delta_a", "delta_e", "delta_r", "delta_T")
ACT_UNITS: tuple[str, ...] = ("norm", "norm", "norm", "norm")
ACT_INDEX: dict[str, int] = {n: i for i, n in enumerate(ACT_NAMES)}
ACT_LOW: np.ndarray = np.array([-1.0, -1.0, -1.0, 0.0], dtype=np.float32)
ACT_HIGH: np.ndarray = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32)

# --- Reward ordering, Eq. (41).  *** DIFFERENT FROM OBS ORDER -- see F7 *** ---
REWARD_ORDER: tuple[str, ...] = ("eps_h", "eps_p", "eps_q", "eps_phi", "eps_theta", "eps_psi")
REWARD_UNITS: tuple[str, ...] = ("ft", "rad/s", "rad/s", "rad", "rad", "rad")
REWARD_INDEX: dict[str, int] = {n: i for i, n in enumerate(REWARD_ORDER)}

# --- Fixed observation scaling (SPEC 6.2 item 2). Decoupled from reward. ---
DEFAULT_OBS_SCALE: tuple[float, ...] = (
    1.0 / 2000.0,                    # eps_h   [ft]
    1.0 / math.pi, 1.0 / math.pi, 1.0 / math.pi,   # eps_phi, eps_theta, eps_psi [rad]
    1.0, 1.0,                        # eps_p, eps_q [rad/s]  (1/1.0)
    1.0 / 0.5, 1.0 / 0.5,            # alpha, beta [rad]
    1.0, 1.0, 1.0, 1.0, 1.0,         # delta_T, delta_a, delta_e, delta_r, delta_f [norm]
)
DEFAULT_OBS_CLIP: float | None = 2.0


# =============================================================================
# 2. Error / telemetry value objects
# =============================================================================

@dataclass(frozen=True, slots=True)
class AircraftTelemetry:
    """Raw, physical-unit snapshot of one F-16 at one instant.

    Every field carries its unit in the name suffix. This object is the single
    source of truth from which BOTH observations and rewards are derived.
    """

    sim_time_s: float
    h_ft: float                # position/h-sl-ft
    lat_deg: float             # position/lat-geod-deg   (GEODETIC -- see F4)
    lon_deg: float             # position/long-gc-deg
    phi_rad: float             # attitude/phi-rad
    theta_rad: float           # attitude/theta-rad
    psi_rad: float             # attitude/psi-rad  in [0, 2*pi)
    p_rad_s: float             # velocities/p-rad_sec
    q_rad_s: float             # velocities/q-rad_sec
    r_rad_s: float             # velocities/r-rad_sec
    u_fps: float
    v_fps: float
    w_fps: float
    alpha_rad: float           # aero/alpha-rad
    beta_rad: float            # aero/beta-rad
    mach: float
    vc_kts: float
    nz_g: float                # accelerations/n-pilot-z-norm
    gamma_rad: float           # flight-path/gamma-rad
    throttle_pos_norm: float   # fcs/throttle-pos-norm  in [0, 2], >1 => afterburner
    aileron_pos_rad: float     # fcs/aileron-pos-rad
    elevator_pos_rad: float    # fcs/elevator-pos-rad
    rudder_pos_rad: float      # fcs/rudder-pos-rad
    lef_pos_norm: float        # fcs/lef-pos-norm  in [0, 1]
    tef_pos_norm: float        # fcs/tef-pos-norm  in [0, 1]
    speedbrake_pos_rad: float  # fcs/speedbrake-pos-rad
    x_ft: float = 0.0          # NED north (optional, filled when needed)
    y_ft: float = 0.0          # NED east
    z_ft: float = 0.0          # NED down (= -h)

    @property
    def vt_fps(self) -> float:
        return math.sqrt(self.u_fps ** 2 + self.v_fps ** 2 + self.w_fps ** 2)


@dataclass(frozen=True, slots=True)
class Command:
    """Reference/target the agent is asked to track (already wrapped where needed)."""

    h_c_ft: float
    psi_c_rad: float           # MUST be in [0, 2*pi)
    phi_c_rad: float = 0.0
    theta_c_rad: float = 0.0
    p_c_rad_s: float = 0.0
    q_c_rad_s: float = 0.0
    waypoint_index: int = -1   # -1 if not a waypoint mission


@dataclass(frozen=True, slots=True)
class ErrorState:
    """Six error signals (SPEC Eq. 42). RAW PHYSICAL UNITS ONLY.

    This is the single object feed to reward (raw) and to observation building
    (scaled). Reward code MUST NOT receive a scaled copy.
    """

    eps_h_ft: float
    eps_phi_rad: float
    eps_theta_rad: float
    eps_psi_rad: float         # ALREADY wrapped to [-pi, pi]
    eps_p_rad_s: float
    eps_q_rad_s: float

    def as_reward_vector(self) -> np.ndarray:
        """Order per SPEC Eq. (41) == REWARD_ORDER. NOTE: differs from obs order."""
        return np.array(
            (self.eps_h_ft, self.eps_p_rad_s, self.eps_q_rad_s,
             self.eps_phi_rad, self.eps_theta_rad, self.eps_psi_rad),
            dtype=np.float64,
        )


# =============================================================================
# 3. Config dataclasses (mirrored 1:1 by configs/*.yaml)
# =============================================================================

@dataclass(frozen=True)
class RewardChannelConfig:
    kind: Literal["piecewise_linear", "log_barrier"] = "piecewise_linear"
    x_min: float = 0.0
    x_max: float = 0.0
    lam: float = 1.0          # slope coefficient (lambda in Eq. 40)
    tau: float = 0.0          # Eq. 40 smoothing; 0 per Table 3
    r_min: float = -5.0       # log_barrier only (Fig. 10 left)
    c: float = 1.0            # log_barrier only (Fig. 10 left)


@dataclass(frozen=True)
class RewardConfig:
    channels: Mapping[str, RewardChannelConfig] = field(default_factory=dict)
    terminal_penalty: float = -1000.0
    crash_penalty: float = -1000.0
    terminal_penalty_mode: Literal["additive", "clamp_return"] = "additive"
    positive_clip_eps: float = 0.0     # force r <= 0, see F5


@dataclass(frozen=True)
class ObservationConfig:
    scale: tuple[float, ...] = DEFAULT_OBS_SCALE
    offset: tuple[float, ...] = (0.0,) * OBS_DIM
    clip: float | None = DEFAULT_OBS_CLIP
    flap_channel: Literal["lef", "tef", "both"] = "lef"   # see 2.5.2
    wrap_heading: bool = True


@dataclass(frozen=True)
class TerminationConfig:
    max_steps: int = 150
    control_dt_s: float = 0.2
    physics_dt_s: float = 1.0 / 120.0
    substeps: int = 24
    alt_tolerance_ft: float = 2000.0       # |eps_h| threshold at t_T
    h_min_ft: float = 50.0
    h_max_ft: float = 60_000.0
    v_min_fps: float = 50.0
    terminate_on_guard: bool = True


@dataclass(frozen=True)
class NoiseConfig:
    kind: Literal["ou", "gaussian"] = "ou"
    sigma0: float = 0.2
    sigma_min: float = 0.02
    decay: float = 1e-5            # multiplicative, per env step
    theta: float = 0.15            # OU only
    mu: float = 0.0                # OU only
    dt: float = 0.2                # OU only, == control_dt
    seed: int | None = None


@dataclass(frozen=True)
class NetworkConfig:
    actor_hidden: tuple[int, ...] = (400, 300)
    critic_hidden: tuple[int, ...] = (400, 300)
    activation: Literal["relu", "tanh", "elu"] = "relu"
    out_init_bound: float = 3e-3
    out_squash: float = 1e-6       # shrink tanh output away from +-1


@dataclass(frozen=True)
class DDPGConfig:
    gamma: float = 0.99
    polyak_tau: float = 1e-3
    actor_lr: float = 1e-3
    critic_lr: float = 1e-3
    batch_size: int = 256
    grad_clip_norm: float = 1.0
    replay_capacity: int = 1_000_000
    warmup_steps: int = 1000
    updates_per_step: int = 1
    max_episodes: int = 5000
    early_stop_window: int = 5
    early_stop_return: float = -50.0
    device: Literal["auto", "cpu", "mps"] = "cpu"
    torch_num_threads: int = 2
    seed: int = 0


@dataclass(frozen=True)
class AircraftConfig:
    model: str = "f16"
    root_dir: str | None = None     # None => jsbsim.get_default_root_dir()
    throttle_ic: float = 0.5


@dataclass(frozen=True)
class InitialConditionConfig:
    h_ft: float = 30_000.0
    u_fps: float = 750.0
    v_fps: float = 0.0
    w_fps: float = 0.0
    lat_deg: float = 47.0
    lon_deg: float = 122.0
    phi_rad: float = 0.0
    theta_rad: float = 0.0
    psi_rad: float | None = None   # None => uniform random [0, 2*pi)
    randomize_psi: bool = True


@dataclass(frozen=True)
class CommandConfig:
    """Constant reference used by the baseline training task and Scenario 1.

    See DESIGN_PLAN 2.6.0. h_c stays in FEET throughout the environment.
    """

    h_c_ft: float = 27_000.0
    psi_c_rad: float = 0.0
    phi_c_rad: float = 0.0
    theta_c_rad: float = 0.0
    p_c_rad_s: float = 0.0
    q_c_rad_s: float = 0.0

    def as_command(self) -> "Command":
        return Command(
            h_c_ft=self.h_c_ft, psi_c_rad=self.psi_c_rad,
            phi_c_rad=self.phi_c_rad, theta_c_rad=self.theta_c_rad,
            p_c_rad_s=self.p_c_rad_s, q_c_rad_s=self.q_c_rad_s,
        )


@dataclass(frozen=True)
class EnvConfig:
    aircraft: AircraftConfig = field(default_factory=AircraftConfig)
    ic: InitialConditionConfig = field(default_factory=InitialConditionConfig)
    observation: ObservationConfig = field(default_factory=ObservationConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    termination: TerminationConfig = field(default_factory=TerminationConfig)
    noise: NoiseConfig = field(default_factory=NoiseConfig)
    command: CommandConfig = field(default_factory=CommandConfig)
    seed: int | None = None


# =============================================================================
# 4. Waypoint / scenario value objects
# =============================================================================

@dataclass(frozen=True, slots=True)
class Waypoint:
    lat_deg: float
    lon_deg: float
    h_m: float
    index: int = 0


@dataclass(frozen=True, slots=True)
class ScenarioResult:
    name: str
    sim_time_s: np.ndarray        # (N,)
    telemetry: Sequence[AircraftTelemetry]   # length N
    actions: np.ndarray           # (N, 4) physical actions actually sent
    actions_norm: np.ndarray      # (N, 4) tanh-space actions
    commands: Sequence[Command]
    rewards: np.ndarray           # (N,)
    infos: Sequence[Mapping[str, Any]]
    meta: Mapping[str, Any] = field(default_factory=dict)


# =============================================================================
# 5. Protocols -- the parallelisation boundary (see Sec. 1.2)
# =============================================================================

@runtime_checkable
class FlightEnvProtocol(Protocol):
    """What Codex-2 / Codex-3 may assume about the environment.

    Codex-1 implements this. Codex-2/3 code against it and unit-test with
    tests/conftest.py::FakeFlightEnv -- NO dependency on the real engine.
    """

    observation_dim: int          # == 13
    action_dim: int               # == 4
    config: EnvConfig

    def reset(self, *, seed: int | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        """Returns (obs[13] float32 scaled, info dict)."""

    def step(self, action: np.ndarray) -> tuple[
        np.ndarray, float, bool, bool, dict[str, Any]
    ]:
        """action: shape (4,), PHYSICAL units (ACT_LOW..ACT_HIGH).

        Returns (obs, reward, terminated, truncated, info) per Gymnasium 1.0.
        info MUST contain:
            "termination_reason": str   in {time_limit_success, time_limit_fail,
                                            crash, lost_control, ""}
            "telemetry": AircraftTelemetry
            "errors": ErrorState
            "command": Command
            "action_norm": np.ndarray (4,)
            "step_index": int
        """

    def set_command_hook(self, hook: "CommandHookProtocol") -> None:
        """Install the per-step reference generator (scenarios / trainer)."""

    def close(self) -> None: ...


@runtime_checkable
class CommandHookProtocol(Protocol):
    """Scenarios supply the reference each step. Codex-3 implements these."""

    def reset(self, telemetry: AircraftTelemetry, rng: np.random.Generator) -> None: ...
    def __call__(
        self, telemetry: AircraftTelemetry, step_index: int
    ) -> Command: ...


@runtime_checkable
class DeterministicPolicyProtocol(Protocol):
    """Frozen actor used for zero-shot scenario deployment (Codex-2 provides)."""

    def act(self, obs: np.ndarray, *, deterministic: bool = True) -> np.ndarray:
        """obs (13,) -> a_norm (4,) in tanh space. Must NOT mutate internal state."""

    def act_physical(self, obs: np.ndarray) -> np.ndarray:
        """obs (13,) -> a_phys (4,) clipped to ACT_LOW..ACT_HIGH."""


@runtime_checkable
class NoiseProtocol(Protocol):
    name: str

    def reset(self, rng: np.random.Generator) -> None: ...
    def sample(self) -> np.ndarray:          # (4,) to ADD to a_norm
        ...
    def decay(self) -> None: ...
    @property
    def sigma(self) -> float: ...


@runtime_checkable
class RewardProtocol(Protocol):
    def __call__(self, errors: ErrorState) -> float: ...   # RAW units, <= 0
    def breakdown(self, errors: ErrorState) -> dict[str, float]: ...


# =============================================================================
# 6. Shared helpers
# =============================================================================

def wrap_to_pi(angle_rad: float) -> float:
    """Wrap to [-pi, pi). MUST be applied to eps_psi before scaling AND reward."""
    return (angle_rad + math.pi) % (2.0 * math.pi) - math.pi


def wrap_to_2pi(angle_rad: float) -> float:
    return angle_rad % (2.0 * math.pi)


def map_action_norm_to_physical(a_norm: np.ndarray) -> np.ndarray:
    """tanh-space (4,) -> physical action (4,). Sec 2.1 formula, verbatim."""
    a = np.clip(np.asarray(a_norm, np.float64), -1.0 + 1e-6, 1.0 - 1e-6)
    out = np.empty(4, np.float64)
    out[0] = a[0]                      # delta_a
    out[1] = a[1]                      # delta_e
    out[2] = a[2]                      # delta_r
    out[3] = 0.5 * (a[3] + 1.0)        # delta_T  in [0, 1]
    return np.clip(out, ACT_LOW, ACT_HIGH)


def map_action_physical_to_norm(a_phys: np.ndarray) -> np.ndarray:
    """Inverse of the above. Used to store a_norm in the replay buffer."""
    a = np.asarray(a_phys, np.float64)
    out = np.empty(4, np.float64)
    out[0], out[1], out[2] = a[0], a[1], a[2]
    out[3] = 2.0 * a[3] - 1.0
    return np.clip(out, -1.0, 1.0)
```

### 3.3 `config.py`（YAML 装载）

```python
def load_config(path: str | Path, overrides: Mapping[str, Any] | None = None) -> dict[str, Any]
def build_env_config(cfg: Mapping[str, Any]) -> EnvConfig
def build_ddpg_config(cfg: Mapping[str, Any]) -> DDPGConfig
```
- 纯 `dataclasses` + 手写 `_from_dict`，**不引入 pydantic**（依赖清单已冻结）。
- 未知键 ⇒ `ValueError`（防止 YAML 拼写错误静默失效）。
- 类型不符 ⇒ `TypeError`，错误信息须含**完整点分路径**（如 `reward.channels.eps_h.lam`）。

### 3.4 `configs/default.yaml`（结构，供三个 Worker 读取）

```yaml
# ---- environment -----------------------------------------------------------
aircraft:
  model: f16
  root_dir: null                 # null => jsbsim.get_default_root_dir()
  throttle_ic: 0.5
ic:
  h_ft: 30000.0
  u_fps: 750.0
  v_fps: 0.0
  w_fps: 0.0
  lat_deg: 47.0
  lon_deg: 122.0
  phi_rad: 0.0
  theta_rad: 0.0
  psi_rad: null
  randomize_psi: true

observation:
  flap_channel: lef              # [lef|tef|both]   see DESIGN_PLAN 2.5.2
  wrap_heading: true
  clip: 2.0
  # 13 values, index 0..12, see DESIGN_PLAN 2.2 table
  scale: [0.0005, 0.3183098861837907, 0.3183098861837907, 0.3183098861837907, 1.0, 1.0,
          2.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0]
  offset: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

reward:
  terminal_penalty: -1000.0
  crash_penalty: -1000.0
  terminal_penalty_mode: additive
  positive_clip_eps: 0.0
  channels:                      # SPEC Table 3, tau = 0 for ALL
    eps_h:      {kind: piecewise_linear, x_min: -5.0,  x_max: 5.0,  lam: 0.002512562814070352, tau: 0.0}
    eps_p:      {kind: piecewise_linear, x_min: -0.1,  x_max: 0.1,  lam: 1.6025641025641026,    tau: 0.0}
    eps_q:      {kind: piecewise_linear, x_min: -0.1,  x_max: 0.1,  lam: 1.6025641025641026,    tau: 0.0}
    eps_phi:    {kind: piecewise_linear, x_min: -0.02, x_max: 0.02, lam: 1.6025641025641026,    tau: 0.0}
    eps_theta:  {kind: piecewise_linear, x_min: -0.02, x_max: 0.02, lam: 1.6025641025641026,    tau: 0.0}
    eps_psi:    {kind: piecewise_linear, x_min: -0.02, x_max: 0.02, lam: 1.6025641025641026,    tau: 0.0}

termination:
  max_steps: 150
  control_dt_s: 0.2
  physics_dt_s: 0.008333333333333333
  substeps: 24
  alt_tolerance_ft: 2000.0
  h_min_ft: 50.0
  h_max_ft: 60000.0
  v_min_fps: 50.0
  terminate_on_guard: true

noise:                           # exploration noise (training only)
  kind: ou
  sigma0: 0.2
  sigma_min: 0.02
  decay: 1.0e-5
  theta: 0.15
  mu: 0.0
  dt: 0.2
  seed: null

command:                         # constant reference, DESIGN_PLAN 2.6.0
  h_c_ft: 27000.0
  psi_c_rad: 0.0
  phi_c_rad: 0.0
  theta_c_rad: 0.0
  p_c_rad_s: 0.0
  q_c_rad_s: 0.0

network:
  actor_hidden: [400, 300]
  critic_hidden: [400, 300]
  activation: relu
  out_init_bound: 0.003
  out_squash: 1.0e-6

ddpg:
  gamma: 0.99
  polyak_tau: 0.001
  actor_lr: 0.001
  critic_lr: 0.001
  batch_size: 256
  grad_clip_norm: 1.0
  replay_capacity: 1000000
  warmup_steps: 1000
  updates_per_step: 1
  max_episodes: 5000
  early_stop_window: 5
  early_stop_return: -50.0
  device: cpu
  torch_num_threads: 2
  seed: 0
```

其余 5 个 `configs/*.yaml` 只需 `defaults` 风格覆盖对应键，不重复定义。示例：

```yaml
# configs/scenario2_waypoints.yaml
inherit: default.yaml
scenario:
  name: scenario2
  switch_radius_m: 800.0
  fixed_waypoints:                      # (lat, lon, h_m) -- DESIGN_PLAN 2.6.1
    - [47.0350, 122.0300, 7382]
    # ... 10 rows
  random:
    enabled: false
    count: 10
    radius_max_m: 12000.0
    min_leg_m: 3000.0
    h_range_m: [2000.0, 12500.0]
    max_dh_m: 2000.0
```

```yaml
# configs/scenario3_step_noise.yaml
inherit: default.yaml
scenario:
  name: scenario3
  duration_s: 240.0
  steps:
    - {t0: 0.0,   t1: 80.0,  h_c_m: 500.0,  psi_c_deg: 350.0}
    - {t0: 80.0,  t1: 160.0, h_c_m: 2000.0, psi_c_deg: 60.0}
    - {t0: 160.0, t1: 240.0, h_c_m: 500.0,  psi_c_deg: 350.0}
  sensor_noise:
    enabled: true
    seed: 12345
    p: {var: 0.01}      # rad/s
    q: {var: 0.01}
    r: {var: 0.01}
    h_m: {var: 1.0}     # metres, exact per Table 6
    psi: {var: 0.01}    # rad
    theta: {var: 0.01}
    phi: {var: 0.01}
    alpha: {var: 0.01}
    beta: {var: 0.01}
```

```yaml
# configs/scenario4_prey_chaser.yaml
inherit: default.yaml
scenario:
  name: scenario4
  duration_s: 255.0
  prey_psi0_deg: 0.0
  chaser:
    offset_n_m: -6000.0
    offset_e_m: -800.0
    offset_h_m: -300.0
    target_update_hz: 5.0
    lead_time_s: 0.0
  metrics:
    cone_range_m: 1000.0
    cone_half_angle_deg: 20.0
    overshoot_window_s: 30.0
    overshoot_gain_m: 2000.0
```

### 3.5 契约不变量（`tests/test_contracts.py`，由主控编写，三个 Worker 都必须让其通过）

1. `len(OBS_NAMES) == len(OBS_UNITS) == len(DEFAULT_OBS_SCALE) == 13`
2. `OBS_NAMES[:6] != REWARD_ORDER`  ——**显式断言两者不同**，防止有人「顺手统一」
3. **往返一致性**：`map_action_physical_to_norm(map_action_norm_to_physical(x))` 对随机 `x ∈ (-0.99, 0.99)^4` 逐元素误差 `< 1e-12`。已对 4 个分量逐一验证（含 `δ̃_T` 仿射分支，实测精确可逆，无需特判）；`x = ±1` 因 `map_action_norm_to_physical` 内部的 `±1e-6` 收缩会有 `~2e-6` 偏差，**故采样区间取 `(-0.99, 0.99)`，不得用闭区间 `[-1, 1]`**
4. `wrap_to_pi(0.0) == 0.0`；`wrap_to_pi(math.pi) == -math.pi`、`wrap_to_pi(-math.pi) == -math.pi`（区间为 **左闭右开** `[-π, π)`，这一侧的选择必须与 `ErrorState.eps_psi_rad` 的文档一致）
5. `map_action_norm_to_physical` 的输出恒在 `[ACT_LOW, ACT_HIGH]` 内（10 000 随机样本，含越界输入的裁剪路径）
6. `CommandConfig().as_command().h_c_ft == 27000.0` 且 `psi_c_rad == 0.0`（钉死核心任务的参考值）

---

## 4. Stage 3 三 Worker 任务拆解与验收标准

> 通用约束（三者相同）：只读 `contracts.py` / `config.py` / `units.py` / `configs/*`；不得 `pip install`；不得修改 `docs/PAPER_SPEC.md`；不得跨目录写文件；所有数值常量必须引用 `units.py` 或 YAML，**源码中出现裸 `0.3048` / `3.28084` 视为未通过验收**。

### 4.1 Codex-1 `env-jsbsim`

**文件所有权**
```
src/rlc4aircraft/reward.py
src/rlc4aircraft/observation.py
src/rlc4aircraft/env/__init__.py
src/rlc4aircraft/env/properties.py
src/rlc4aircraft/env/aircraft.py
src/rlc4aircraft/env/jsbsim_env.py
src/rlc4aircraft/env/ic.py
scripts/probe_jsbsim.py
tests/test_units.py
tests/test_reward.py
tests/test_observation.py
tests/test_env_jsbsim.py
```

**核心 API 清单**
| 模块 | 公开符号 |
| :--- | :--- |
| `reward.py` | `HyperbolicReward(RewardProtocol)`、`LogBarrierReward`、`build_reward(RewardConfig)`、`hyperbolic_penalty(x, x_min, x_max, lam, tau)`、`log_barrier_penalty(x, x_min, x_max, r_min, c)`、`FIG10_PRESET` |
| `observation.py` | `build_observation(errors, telemetry, config) -> np.ndarray[13]`、`ObservationBuilder` |
| `env/properties.py` | 全部属性名字符串常量（§2.5.3 表），**全部 `Final[str]`，禁止内联字面量** |
| `env/aircraft.py` | `F16Aircraft(config)`：`reset(ic, rng)`、`set_actions(a_phys)`、`step_substeps(n)`、`telemetry() -> AircraftTelemetry`、`close()` |
| `env/jsbsim_env.py` | `JSBSimFlightEnv(FlightEnvProtocol)`（`gymnasium.Env` 子类） |
| `env/ic.py` | `apply_initial_condition(fdm, cfg, rng)` |
| `scripts/probe_jsbsim.py` | 实测报告生成器 |

**必须实现的测试**

| # | 测试 | 判据（精确数值） |
| :---: | :--- | :--- |
| 1 | `test_hyperbolic_fig10_right` | `hyperbolic_penalty(5, -2, 2, 1.0, tau=0)` **== −6.0**（容差 1e-12）；`hyperbolic_penalty(±2, …) == 0.0` **精确**；`hyperbolic_penalty(3, …) == −2.0` |
| 2 | `test_hyperbolic_tau_preset` | `tau=0.5` 时 `r(5) == −6.0592`（±1e-4），用于复现 Fig. 10（F6） |
| 3 | `test_hyperbolic_angle_table3` | `r(π, -0.02, 0.02, 125/78) == −10.005105`（±1e-5）；`r(0.1, …) == −0.256410` |
| 4 | `test_hyperbolic_height_table3` | `r(1995, -5, 5, 1/398) == −10.000000`（±1e-6）；`r(2000) == −10.025126`；`r(3000) == −15.050251` |
| 5 | **`test_reward_never_positive`** | 在 `[-5000, 5000]` 上扫描 20 000 点，断言 **全部 `r <= 0.0`**（F5：这是钳零机制的存在理由） |
| 6 | **`test_deadzone_exact_zero`** | `tau == 0` 时，`|x| < x_max` 的样本必须 `r == 0.0` **逐位相等**（不是 1e-17） |
| 7 | `test_tau_continuity` | `tau=1e-6` 与 `tau=0` 的闭式解在 1e-9 内一致（两条代码路径互校） |
| 8 | `test_log_barrier_fig10_left` | `log_barrier(0, -2, 2, -5, 1) == 0.0`；`log_barrier(±1) == −0.287682`；`log_barrier(±1.9) == −2.327903`；`log_barrier(±2) == −5.0`；`log_barrier(3) == −5.0` |
| 9 | **`test_reward_units_are_raw`** | 构造 `eps_h = 1000 ft`：断言用到的是 ft 而非 m（若误用 m，结果差 3.28 倍；用精确期望值 −5.025126 钉死） |
| 10 | **`test_heading_wrap`** | `ε_ψ` 从 `ψ_c=350°, ψ=10°` 得 **+20°**（不是 −340°）；`ψ_c=10°, ψ=350°` 得 **−20°**；均换算为 rad 断言 |
| 11 | `test_obs_index_order` | 构造 13 个互异值，断言 `obs[OBS_INDEX["delta_T"]] == raw.delta_T * scale[8]` 等，逐一核 13 维 |
| 12 | `test_obs_scale_decoupling` | 同一 `ErrorState`：`reward(errors)` 与 `obs = build_observation(errors, …)` 中 `obs[0]*2000 == errors.eps_h_ft` |
| 13 | `test_obs_clip` | `eps_h=10000 ft` ⇒ `obs[0] == 2.0`（clip 生效） |
| 14 | **`test_jsbsim_f16_loads`** *(jsbsim)* | `load_model("f16")` 返回 True；`simulation/dt == physics_dt_s` |
| 15 | **`test_jsbsim_throttle_afterburner`** *(jsbsim)* | 悬停于 30 000 ft / 750 fps：`throttle-cmd-norm=0.5` ⇒ `throttle-pos-norm == 1.0±1e-6`；`=1.0` ⇒ `== 2.0±1e-6`。**验证 F1 的 gain=2** |
| 16 | **`test_jsbsim_lef_schedule`** *(jsbsim)* | 用 `fdm["aero/alpha-rad"]` 无法直接注入 α；改为**构造两个 IC**（α=0 与 α=0.12 rad）并 `run_ic()`，断言 `lef-pos-norm == 0` vs `== 0.6009±1e-3`。**验证 F3** |
| 17 | **`test_jsbsim_flap_pos_norm_is_dead`** *(jsbsim)* | 断言 `fcs/flap-pos-norm` 在任意 α 下**恒为 0.0**。**把 F2 固化为回归测试**，防止后人改回 |
| 18 | `test_jsbsim_ic_matches_table1` *(jsbsim)* | `reset()` 后 `h-sl-ft == 30000±1`；`vt-fps == 750±1`；`phi/theta == 0±1e-6`；`psi ∈ [0,2π)` |
| 19 | `test_jsbsim_dt_consistency` *(jsbsim)* | `physics_dt_s * substeps == control_dt_s`（1e-12），断言 `sim-time-sec` 每 RL 步推进 0.2 s |
| 20 | `test_jsbsim_stability` *(jsbsim) @slow* | 零动作 + 油门 0.5 跑 150 步，断言无 NaN、`h` 衰减 < 2000 ft，结果存 `artifacts/probe/free_response.csv` |
| 21 | `test_termination_semantics` | mock 环境：`|ε_h|>2000` 在第 150 步 ⇒ `terminated=True, truncated=False`，`reward` 含 `−1000`，`reason=="time_limit_fail"`；`|ε_h|≤2000` ⇒ `truncated=True, terminated=False`，`reason=="time_limit_success"`，**无 −1000** |
| 22 | `test_crash_guard` | `h=10 ft` ⇒ `terminated=True`，`reason=="crash"` |
| 23 | **`test_training_reference`** | `JSBSimFlightEnv(default)` 的 `reset()` 后首个 `info["command"]`：`h_c_ft == 27000.0`、`psi_c_rad == 0.0`。**钉死 §2.6.0 的核心任务参考** |

**`scripts/probe_jsbsim.py` 必须产出** `artifacts/probe/jsbsim_probe.md`，内容：
1. `jsbsim.__version__` 与 `get_default_root_dir()`；
2. `get_property_catalog()` 中所有 `propulsion/engine` 项 ⇒ **确认引擎索引基数（0/1）**；
3. 4 个 `simulation/integrator/*` 的实际默认值；
4. `f16.xml` 中 throttle gain 的实读值（=2）与 `throttle-cmd-norm` 扫描表（0, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0 对应的 `throttle-pos-norm` 与 `thrust-lbs`）；
5. α 扫描（0, 0.05, 0.09, 0.15, 0.3 rad）下的 `lef-pos-norm` / `tef-pos-norm` / `vc-kts`；
6. 零动作自由响应 30 s 曲线数据；
7. 单 RL 步耗时（24 子步平均，含属性读取摊分）。

### 4.2 Codex-2 `algo-ddpg`

**文件所有权**
```
src/rlc4aircraft/agents/__init__.py
src/rlc4aircraft/agents/networks.py
src/rlc4aircraft/agents/replay_buffer.py
src/rlc4aircraft/agents/noise.py
src/rlc4aircraft/agents/ddpg.py
src/rlc4aircraft/agents/checkpoint.py
src/rlc4aircraft/training/__init__.py
src/rlc4aircraft/training/trainer.py
src/rlc4aircraft/training/callbacks.py
scripts/train.py
scripts/bench_device.py
tests/test_networks.py
tests/test_replay.py
tests/test_noise.py
tests/test_ddpg.py
tests/test_trainer.py
```

**核心 API 清单**
| 模块 | 公开符号 |
| :--- | :--- |
| `networks.py` | `Actor(obs_dim, act_dim, cfg)`、`Critic(obs_dim, act_dim, cfg)`、`build_actor`、`build_critic`、`init_output_layer` |
| `replay_buffer.py` | `ReplayBuffer(capacity, obs_dim, act_dim)`：`push(obs, a_norm, r, next_obs, terminated, episode_id)`、`sample(batch, rng) -> Transition`、`__len__` |
| `noise.py` | `OUNoise(NoiseConfig)`、`GaussianNoise(NoiseConfig)`、`build_noise(cfg)` |
| `ddpg.py` | `DDPGAgent(DDPGConfig, obs_dim, act_dim)`：`act(obs, noise=None, deterministic)`、`act_physical(obs)`、`update(batch) -> dict[str,float]`、`soft_update()`、`save(path)`、`load(path)` |
| `checkpoint.py` | `save_checkpoint(path, agent, meta)`、`load_checkpoint(path) -> (agent, meta)`、`export_policy(path) -> FrozenPolicy` |
| `trainer.py` | `Trainer(env: FlightEnvProtocol, agent, cfg)`：`train() -> TrainingReport` |
| `callbacks.py` | `EarlyStop(return_threshold, window)`、`EpisodeLogger`、`ReturnCurveWriter` |

**必须实现的测试（全部基于 mock / 无 JSBSim）**

| # | 测试 | 判据 |
| :---: | :--- | :--- |
| 1 | `test_actor_output_range` | 10 000 随机输入，`tanh` 后 ∈ `(−1, 1)`；映射后 ∈ `[ACT_LOW, ACT_HIGH]` |
| 2 | `test_actor_shape` | `Actor(13,4)` 输出 `(N,4)`；参数量在 `(120k, 145k)` 区间 |
| 3 | `test_critic_shape` | `Critic(13,4)` 输出 `(N,)` 或 `(N,1)`；**拼接顺序为 `[obs ‖ act]`**，用一行置零的 act 验证 |
| 4 | **`test_output_layer_small_init`** | 构造后对 `zeros(1,13)` 前向：`|z| < 0.02`（小初始化生效 ⇒ 初始动作≈0） |
| 5 | **`test_grad_clip_is_one`** | 注入一个产生巨大梯度的 batch，`update()` 后断言 Actor/Critic 的**总梯度范数 ≤ 1.0 + 1e-5** |
| 6 | **`test_polyak_direction`** | 手工设 `actor=1.0`、`target=0.0`、`τ=0.1`，一次 `soft_update()` 后 `target == 0.1`（**方向必须朝 actor，验证 E4 符号**）；再做 100 次后 `target > 0.99` |
| 7 | **`test_bellman_mask_on_terminated`** | mock `Q'(s',·)=100`，`terminated=True`、`γ=0.99`、`r=−1` ⇒ 目标 `y == −1`（**不含 `+99`**）；`terminated=False` ⇒ `y == −1 + 99` |
| 8 | **`test_noise_decay`** | `σ0=0.2`、`σ_min=0.02`：第 `n` 步（`n < 230_257`）后 `σ == 0.2*(1-1e-5)**n`（±1e-9）；`n ≥ 230_257` 后 **`σ == 0.02` 恒定**（钳位，不继续下探）。再验证 `σ_min=0.0` 时无钳位、第 433 350 步为 `2.624e-3`（±1e-6） |
| 9 | `test_ou_stationarity` | OU 跑 200 000 步，样本标准差收敛到 **`σ0` 本身**（±3%）。对默认参数实测 `0.198–0.202`；若实现用了 `σ√dt` 的朴素式，会得到 `0.370`（1.84 倍）而失败。均值 ≈0（±0.01） |
| 10 | `test_noise_added_in_norm_space` | `δ̃_T` 在 `a_norm=-1` 附近加噪声后映射到物理，仍 ∈ `[0,1]`（不越界） |
| 11 | `test_replay_capacity_eviction` | 容量 10，推 25 条，`len == 10`，且最老的 15 条已被淘汰（用 episode_id 校验） |
| 12 | `test_replay_store_norm_action` | `push` 后的 `a_norm` 经逆映射**逐一还原**物理动作（相对误差 < 1e-6） |
| 13 | **`test_checkpoint_roundtrip`** | 训练 20 步 → `save` → 新建 agent → `load` → 同一 obs 的 `act()` **逐位相等**（`torch.equal`）；**含 optimizer state 与噪声 σ** |
| 14 | **`test_early_stop_triggers`** | Mock 环境恒定返回 `−49.0`：第 5 回合后 `train()` 停止，`n_episodes == 5`；返回 `−51.0` 时跑满 `max_episodes` |
| 15 | `test_early_stop_window_semantics` | 返回序列 `[−200,−200,−200,−200,−49]` ⇒ **不**停（窗口均值 `−169.8`）；`[−49,−49,−49,−49,−49]` ⇒ 停 |
| 16 | `test_update_return_stats` | `update()` 返回 `{"critic_loss","actor_loss","q_mean","grad_norm_actor","grad_norm_critic"}`，均为有限 float |
| 17 | `test_device_resolution` | `device="auto"` 在参数 <1e6 时解析为 `"cpu"` |
| 18 | `test_trainer_smoke` | 用 `FakeFlightEnv`（obs 13、act 4、5 步回合）跑 3 回合 × 5 步，`warmup_steps=2`，无异常，且产出 `returns` 长度 3 |

**`scripts/train.py` 验收**：`uv run python scripts/train.py --config configs/train_baseline.yaml --max-episodes 3 --smoke` 能在 **不加载 JSBSim** 的前提下用 `FakeFlightEnv` 跑通（`--smoke` 强制 mock），并写出 `artifacts/runs/<ts>/returns.npy` 与 `config_snapshot.yaml`。

**`scripts/bench_device.py` 验收**：产出 `artifacts/probe/bench_device.json`，含 `cpu` / `mps` 两栏的 `update_ms`、`act_us`、`params`，并在 stdout 打印推荐设备。

### 4.3 Codex-3 `scenarios-viz`

**文件所有权**
```
src/rlc4aircraft/geodesy.py
src/rlc4aircraft/scenarios/__init__.py
src/rlc4aircraft/scenarios/base.py
src/rlc4aircraft/scenarios/waypoints.py
src/rlc4aircraft/scenarios/step_noise.py
src/rlc4aircraft/scenarios/prey_chaser.py
src/rlc4aircraft/scenarios/noise.py
src/rlc4aircraft/viz/__init__.py
src/rlc4aircraft/viz/style.py
src/rlc4aircraft/viz/figures.py
src/rlc4aircraft/viz/tracks.py
scripts/evaluate.py
scripts/run_scenarios.py
scripts/make_figures.py
tests/test_geodesy.py
tests/test_scenarios.py
tests/test_viz.py
```

**核心 API 清单**
| 模块 | 公开符号 |
| :--- | :--- |
| `geodesy.py` | `haversine_m(lat1,lon1,lat2,lon2)`、`initial_bearing_deg(lat1,lon1,lat2,lon2, compat_printed=False)`、`initial_bearing_rad(...)`、`destination_point(lat,lon,bearing_deg,dist_m)`、`offset_point(lat,lon,north_m,east_m)`、`lla_to_ned(lat,lon,h,lat0,lon0,h0)` |
| `scenarios/base.py` | `ScenarioBase(CommandHookProtocol)`、`ScenarioConfig`、`run_scenario(env, policy, scenario) -> ScenarioResult` |
| `scenarios/waypoints.py` | `WaypointScenario`、`WaypointGenerator`、`switch_radius_m` 逻辑 |
| `scenarios/step_noise.py` | `StepScenario`、`SensorNoiseInjector` |
| `scenarios/prey_chaser.py` | `PreyChaserScenario`、`ChaserHook`、`compute_engagement_metrics` |
| `viz/figures.py` | `plot_fig10_reward_presets()`、`plot_fig12_training_curve()`、`plot_fig13_commands_vs_fcs()`、`plot_fig14_surfaces()`、`plot_fig15_flaps()`、`plot_fig16_17_states()`、`plot_fig19_23_waypoint_series()`、`plot_fig26_step_noise()` |
| `viz/tracks.py` | `plot_fig24_ground_track()`、`plot_fig25_3d_track()`、`plot_fig27_prey_chaser_windows()`、`plot_fig28_prey_chaser_map()` |

**必须实现的测试**

| # | 测试 | 判据（精确数值，`R=6371000`） |
| :---: | :--- | :--- |
| 1 | `test_haversine_identical` | `haversine_m(47,122,47,122) == 0.0` |
| 2 | `test_haversine_meridian` | `(47.0,122.0)→(47.01,122.0) == 1111.949 m`（±0.01） |
| 3 | `test_haversine_parallel` | `(47.0,122.0)→(47.0,122.01) == 758.348 m`（±0.01）— 同时验证 `cos(lat)` 收缩 |
| 4 | `test_haversine_symmetry` | `d(a,b) == d(b,a)`（±1e-9） |
| 5 | `test_bearing_cardinal` | `bearing(47,122 → 47.01,122) == 0.0`（±1e-6）；`bearing(47,122 → 47,122.01) == 89.9963`（±1e-3） |
| 6 | **`test_bearing_matches_printed_variant`** | 对 10 000 随机点，标准式与印刷式（`cos φ₁` 代替 `cos φ₂`）差 < 0.3%（SPEC E3）；且 **`compat_printed=True` 能被单独调用** |
| 7 | `test_bearing_wraps_north` | 目标在正北略偏西 ⇒ 结果 `≈ 359.x`（不回绕成负角） |
| 8 | `test_destination_point_inverse` | `destination_point(lat,lon,b,d)` 再测距 `== d`（±0.1 m），方位 `== b`（±0.01°） |
| 9 | **`test_switch_radius_800m`** | 两航点相距 800.6 m（0.0072° 纬度）⇒ 恰在 800 m 阈值上；`0.005°` (556 m) ⇒ 已切换 |
| 10 | **`test_step_noise_variance_ft`** | 10 000 样本的 `h` 噪声标准差 **== 3.281 ft ±5%**（验证 m→ft 转换，SPEC T1） |
| 11 | `test_step_noise_variance_rad` | `p,q,r,psi,theta,phi,alpha,beta` 各通道样本 σ `== 0.1 rad`（或 rad/s）`±5%` |
| 12 | `test_step_noise_zero_mean` | 各通道样本均值 `|μ| < 0.005`（10 000 样本） |
| 13 | `test_step_reference_schedule` | 在 `t = 0, 79.99, 80, 159.99, 160, 240` 采样，`h_c` 与 `ψ_c` 与 §2.6.2 表逐点相符（注意 `80.0` 边界属于**下一段**） |
| 14 | `test_psi_crosses_north` | `ψ_c=350°` 时 `ε_ψ` 对 `ψ=5°` 得 `−15°`（wrap 正确，不是 `+345°`） |
| 15 | `test_waypoint_sequence_advance` | 用 `FakeFlightEnv` 沿直线飞，断言在第 `i` 个点 800 m 内时 `command.waypoint_index == i` |
| 16 | `test_fixed_waypoints_route_length` | 10 段总长 `== 64.96 km ±1%`；总航时在 250–260 m/s 下 ∈ `[250, 260] s` |
| 17 | `test_prey_chaser_initial_offset` | Chaser 初始与 Prey 的 NED 距离 `== sqrt(6000²+800²+300²) == 6060.5 m ±0.1` |
| 18 | `test_prey_chaser_uses_same_policy_object` | 断言 `id(prey_policy) == id(chaser_policy)`（同一冻结实例，符合 SPEC 5.4） |
| 19 | `test_prey_chaser_two_fdm_instances` | mock：断言创建了 2 个不同 `F16Aircraft`，且无共享 `FGFDMExec` |
| 20 | `test_engagement_metrics` | 构造已知距离序列，校验 `min_range_m`、`mean_range_m`、`overshoot_count` 精确值 |
| 21 | `test_all_scenarios_dry_run` | 四个场景各用 `FakeFlightEnv` 跑 5 步，均返回结构合法的 `ScenarioResult`（无异常、数组形状一致） |
| 22 | `test_figures_render` | 每个 `viz` 函数用合成数据调用，`plt.savefig` 到 `tmp_path` 成功，文件 > 5 KB（防空白图） |
| 23 | `test_geodetic_vs_geocentric_guard` | `lla_to_ned` 文档化断言：传入 `lat-gc` 会产生与 `lat-geod` 相差约 21 km 的结果（F4 的回归护栏） |

**`scripts/run_scenarios.py` 验收**：`--scenario {1,2,3,4} --checkpoint <path> --dry-run` 在 mock 环境跑通；真实运行时落盘 `artifacts/runs/scenario{N}/` 下 `telemetry.npz`、`actions.npz`、`result.json`。

### 4.4 三 Worker 的并行时序（主控编排）

```
Day 0   主控: 落盘 contracts.py / config.py / units.py / configs/*.yaml + pyproject.toml
        uv sync --python 3.11  ⇒ 固化 uv.lock
        pytest tests/test_contracts.py  (必须先绿)
   │
   ├── Codex-1 (env-jsbsim)      ── 最先产出 probe_jsbsim.md（Day 0.5，供他人排除属性名歧义）
   ├── Codex-2 (algo-ddpg)       ── 全程独立（FakeFlightEnv），不阻塞
   └── Codex-3 (scenarios-viz)   ── 全程独立（FakeFlightEnv），不阻塞
   │
Day N   三方都绿 ⇒ Stage 4 集成
```

**唯一的跨 Worker 依赖**是 `scripts/probe_jsbsim.md` 中的**引擎属性索引**（`propulsion/engine[0]` 还是 `[1]`）——仅影响 Codex-1 自己的详细遥测，不影响 Codex-2/3（它们通过 `AircraftTelemetry` 接收已解析好的字段）。故**不构成阻塞**。

---

## 5. Stage 4：Codex-Audit 独立审计与集成验收清单

### 5.1 公式 / 单位 / 符号审计项

| # | 审计对象 | 期望 | 常见错误 |
| :---: | :--- | :--- | :--- |
| A1 | Eq. 40 区间外斜率 | **`±2λ`**，非正文所称 `±λ`（SPEC E2） | 写成 `−λ(x−x_max)` |
| A2 | Eq. 39 对数障碍 | 用修正式（`(x_max−x)` + `−log(¼(x_max−x_min)²)`），且在 `x=±(x_max−x_min)/2` 取最大值 0 | 照抄印刷错误 |
| A3 | Table 3 单位 | `ε_h` 用 **ft**；角度用 **rad**；角速率用 **rad/s** | 混入 m 或 deg |
| A4 | Table 6 单位 | 噪声 σ 在 **m / rad** 生成；`h` 转 ft 后再算 `ε_h` | 直接在 ft 上加 1.0 |
| A5 | `ε_ψ` | wrap 至 `[−π, π]`，且在**缩放前**与**奖励前**都生效 | 只在观测处 wrap，奖励用未 wrap 值 |
| A6 | Eq. 38 Polyak | `θ' ← τθ + (1−τ)θ'`（SPEC E4） | 实现成反向 |
| A7 | Eq. 44 方位角 | 默认 `cos φ₂`（目标纬度）；`compat_printed` 可切 `cos φ₁`（SPEC E3） | 硬编码印刷式 |
| A8 | 观测 vs 奖励索引 | 观测 `(h,φ,θ,ψ,p,q,…)`，奖励 `(h,p,q,φ,θ,ψ)`（F7） | 共用一个下标数组 |
| A9 | 油门映射 | `δ̃_T = 0.5(a_norm+1)`，然后由 JSBSim `gain 2` 变 `[0,2]` | 在 Python 侧又乘 2（变成 `[0,4]`） |
| A10 | 襟翼观测 | `fcs/lef-pos-norm`；**不是** `fcs/flap-pos-norm`（F2） | 用死属性 |
| A11 | 纬度属性 | `position/lat-geod-deg`（F4） | `lat-gc-deg` ⇒ 20 km 偏差 |
| A12 | 时间步 | `physics_dt × substeps == control_dt` | 单步 0.2 s 积分 |
| A13 | 终止语义 | `time_limit_fail` ⇒ `terminated`；`time_limit_success` ⇒ `truncated`（§2.4） | 两者都用 `terminated` |
| A14 | Bellman mask | `terminated` 样本目标不含 `γQ'` | 全部 bootstrap |
| A15 | 奖励非正 | `r ≤ 0` 恒成立（F5） | 死区漏出 1e-17 正值 |
| A16 | 回放池动作 | 存 `a_norm` | 存 `a_phys` |
| A17 | 初始条件 | 不使用 `reset00.xml`（跑道态） | `altitude=5.5 ft` |
| A18 | 网络输出初始化 | `U(−3e-3, 3e-3)` | 默认初始化导致开局坠机 |

### 5.2 全量 `pytest`

```bash
# 1) 契约与快测（无 JSBSim，秒级）
uv run pytest -m "not jsbsim and not slow" -q

# 2) 含真实引擎
uv run pytest -q --runslow

# 3) 覆盖率（核心模块 ≥ 85%）
uv run pytest -m "not jsbsim and not slow" --cov=src/rlc4aircraft --cov-report=term-missing \
  --cov-fail-under=85
```

**通过判据**：三组命令全绿；`--cov-fail-under=85`；且 `filterwarnings = ["error::RuntimeWarning"]` 下无 NumPy 除零/溢出告警（这条会捕获 `sqrt` 近零、`arcsin` 越界等数值问题）。

### 5.3 端到端冒烟训练（smoke training）

```bash
# 0) 环境自检
uv run python scripts/probe_jsbsim.py --out artifacts/probe/jsbsim_probe.md

# 1) 单场景闭环：冻结（随机初始化）策略跑 1 回合 150 步，不开探索噪声
uv run python scripts/evaluate.py --config configs/scenario1_heading_alt.yaml \
    --random-policy --episodes 1 --out artifacts/smoke/scenario1

# 2) 冒烟训练：10 回合 × 150 步，warmup=100，验证「不崩、有梯度、loss 有限」
uv run python scripts/train.py --config configs/train_baseline.yaml \
    --max-episodes 10 --warmup-override 100 --out artifacts/smoke/train

# 3) 四大场景 dry-run（mock 环境，验证接口贯通）
uv run python scripts/run_scenarios.py --all --dry-run

# 4) 图表管线在合成数据上必须出图
uv run python scripts/make_figures.py --source synthetic --out artifacts/smoke/figures
```

**通过判据（逐条）**：
1. `probe_jsbsim.md` 中 `throttle-pos-norm(0.5) == 1.0`、`lef-pos-norm` 呈现 0 / 0.601 / 1.0 三档、`flap-pos-norm` 恒 0；
2. 步骤 1 的 `telemetry.npz` 中 `h` 全程有限，`h(0) ∈ [29500, 30500] ft`，且 `max|r| ≤ 60`（单步惩罚上界）；
3. 步骤 2 的 `returns.npy` 长度 10，全部有限，`critic_loss` 曲线出现非零变化（证明梯度流动）；
4. 步骤 3 四场景均产出结构合法的 `result.json`；
5. 步骤 4 生成 ≥ 12 个 PNG，无空白图；
6. `git diff --stat` 显示**未修改** `docs/PAPER_SPEC.md`。

### 5.4 真实训练（可选，Stage 4 之后）

```bash
uv run python scripts/train.py --config configs/train_baseline.yaml --out artifacts/runs/full
```
**参照基准（论文，i7-9750H + RTX 2060）**：2889 回合收敛、最高单回合 `−24.60`、耗时 `6 h 51 min`。
**本机（M4 Pro CPU）预期**：约 0.6–1.5 s/回合 ⇒ 2889 回合 **0.5–1.2 h**。若实测 > 4 h，须回头检查是否在 Python 侧做了逐子步属性读取。

---

## 6. 风险登记册

| 编号 | 风险 | 等级 | 缓解 |
| :---: | :--- | :---: | :--- |
| **R1** | `f16.xml` 在未来的 `jsbsim` 版本中改变 FCS 结构（throttle gain、LEF 阈值） | 中 | `pyproject.toml` 上限 `<2.0`；`test_jsbsim_throttle_afterburner` / `test_jsbsim_lef_schedule` 把数值钉死，版本漂移会立即失败 |
| **R2** | 观测缩放选择不当导致收敛慢 | 中 | 全套超参 YAML 化；若 500 回合内 `mean_return` 无明显下降趋势，按「先调 `obs.scale`、再调 `γ`」顺序排查（写入 `train_baseline.yaml` 注释） |
| **R3** | Table 1 初始条件非配平态，开局下沉 | 中 | §2.5.5 的零动作基线；不引入 trim（保持与论文一致），把下沉计入设计预期 |
| **R4** | **MPS 上比 CPU 慢** | 低 | 默认 `cpu`；`bench_device.py` 给出实测证据 |
| **R5** | 场景 3 噪声与论文 FCS 反馈噪声存在实现偏差 | 低（须声明） | §2.6.2 已明确写入「已知偏差」；Stage 4 报告必须重复声明 |
| **R6** | **10 航点坐标是反演估算，非论文原始数据** | **中高** | 已在 §2.6.1 标明；`waypoints.fixed` 可一键替换；轨迹总长/航时/包络三项已校验落在论文区间 |
| **R7** | `propulsion/engine[i]` 索引基数未定（0 vs 1） | 低 | `probe_jsbsim.py` 首项任务即解决；仅用于探测与附加遥测 |
| **R8** | 回放池 1e6 × 168 B ≈ 168 MB，与 24 GB 共存无虞，但若同时开多进程会膨胀 | 低 | 单进程；容量可降到 `5e5` |
| **R9** | 单回合 3600 物理子步的 Python↔C++ 属性读写成为瓶颈 | 中 | 只在每个 RL 步末尾读一次完整遥测；子步内只读 `h` 做坠地检查 |
| **R10** | `filterwarnings=error::RuntimeWarning` 过严，可能被第三方库告警打断 | 低 | 若 `jsbsim` 自身触发告警，在 `conftest.py` 中对特定模块 `filterwarnings("ignore")`，并在报告中记录 |

---

## 7. 与 SPEC 的差异汇总（供 Stage 4 逐条核对）

| SPEC 条目 | SPEC 原文 | 本文档定型 | 理由 |
| :--- | :--- | :--- | :--- |
| §6.2-1 | 举例 actor `[400,300]` 或 `[256,256]` | **`[400,300]`**（actor 与 critic 均） | MATLAB RL Toolbox 默认，与论文工具链一致 |
| §6.2-2 | 建议 RunningNorm / LayerNorm | **固定仿射缩放**，`clip=±2` | 冻结策略零样本跨场景部署要求归一化统计量与场景无关 |
| §6.2-3 | 举例 `γ=0.99`, `τ=1e-3/5e-3`, 池 `1e6` | **`γ=0.99`, `τ=1e-3`, `1e6`, `warmup=1000`, `ups=1`** | 按 30 s / 150 步视界与论文耗时反推 |
| §6.2-4 | 高斯 vs OU | **OU 默认**（高斯可切），且**方差保持型离散化** | 论文用 MATLAB DDPG，其默认探索噪声为 OU；且「乘性逐环境步衰减」是 OU 的固有语义。朴素离散化的平稳标准差为 $1.84\sigma$（F9） |
| §6.2-5 | 未定 | **加性 `−1000` + `terminated`**；四类 reason 表 | 保证 Bellman 无偏；回写总回报在线不可实现 |
| §6.2-6 | 估算 500–1000 m，建议 800 m | **`800 m`** | 采纳建议 |
| §6.2-7 | 未定 | 偏置 `(−6000, −800, −300) m`；采样 **5 Hz**；引入 4 项连续指标 | 5 Hz 才能复现「切内圈」 |
| §6.2-8 | 建议支持 auto/cpu/mps | **默认 `cpu`**，`auto` 按参数量解析 | `jsbsim` CPU-only；小 MLP 上 MPS 通信开销占优 |
| **§4.1 / §4.2.1（SPEC 未列入 §6.2，但同样缺失）** | 训练任务与场景 1 的恒定参考指令 | **补齐 `h_c=27000 ft`、`ψ_c=0 rad`、`ψ(0)~U(0,360°)`；场景 1 固定 `ψ(0)=95°`** | 这是整篇复现的核心任务，SPEC 仅在叙述中出现、未列为待定项 ⇒ 见 §2.6.0 |
| §5.2 | 空域「约 40 km × 40 km」 | **40.8 × 25.3 km** | 按 SPEC 自给的经纬度重算（经度在 47°N 收缩 `cos47°`） |
| §5.2 | 10 航点仅给高度 | **给出 10 组经纬度估算表**，总长 64.96 km / ~255 s | 几何反演，已标注为估算 |
| T4 | 「需实测确认」油门加力映射 | **已实证**：`gain=2`，`cmd[0,1] → pos[0,2]` | 直接读 `f16.xml` |
| T5 | 检查 `fcs/flap-pos-norm` | **该属性为死属性**；改用 `fcs/lef-pos-norm` | 直接读 `f16.xml`；LEF 15°/25° 与 Fig. 15 逐字吻合 |
| §3.3 Fig. 10 | 「`λ=1,x_max=2,x=5 ⇒ r≈−6.06`」 | **需 `τ≈0.5` 才能得到 −6.06**；`τ=0` 为 −6.00 | 数值复算（F6）。训练仍按 Table 3 取 `τ=0` |
| — | （未提及 geodetic/geocentric） | **新增强制约束** | 两者差 21 km（F4） |
| — | （未提及奖励正值泄漏） | **新增钳零要求与测试** | 浮点相消产生 1.4e-17 正值（F5） |

---

## 8. 交付物清单（Stage 3 完成时应存在）

```
docs/DESIGN_PLAN.md                     ← 本文件
docs/STAGE3_HANDOFF.md                  ← [MAIN] 三份分派单
src/rlc4aircraft/contracts.py           ← [MAIN] 冻结
src/rlc4aircraft/config.py              ← [MAIN] 冻结
src/rlc4aircraft/units.py               ← [MAIN] 冻结
configs/*.yaml  (6 个)                  ← [MAIN] 冻结
tests/test_contracts.py + conftest.py   ← [MAIN]
src/rlc4aircraft/{reward,observation}.py
src/rlc4aircraft/env/{properties,aircraft,jsbsim_env,ic}.py
src/rlc4aircraft/agents/{networks,replay_buffer,noise,ddpg,checkpoint}.py
src/rlc4aircraft/training/{trainer,callbacks}.py
src/rlc4aircraft/{geodesy}.py
src/rlc4aircraft/scenarios/{base,waypoints,step_noise,prey_chaser,noise}.py
src/rlc4aircraft/viz/{style,figures,tracks}.py
scripts/{probe_jsbsim,train,bench_device,evaluate,run_scenarios,make_figures}.py
tests/{test_units,test_reward,test_observation,test_env_jsbsim,
       test_networks,test_replay,test_noise,test_ddpg,test_trainer,
       test_geodesy,test_scenarios,test_viz}.py
artifacts/probe/{jsbsim_probe.md,bench_device.json,free_response.csv}
```

---

*本文档由 Stage 2（Claude，Orca worker `task_a9ed40c7d9a0`）编写。所有关于 JSBSim 的断言均来自对 `jsbsim` 1.3.3 包内 `aircraft/f16/f16.xml`、`engine/F100-PW-229.xml`、`aircraft/f16/reset00.xml` 与 `_jsbsim.so` 字符串表的直接核查；所有奖励与测地学数值均由独立计算脚本复核。凡属估算（10 航点坐标）或与论文存在实现偏差（场景 3 噪声注入层）者，均已在正文显式标注。*
