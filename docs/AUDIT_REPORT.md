# Stage 4 总验收与双路独立审计报告（Final Audit & Acceptance Report）

> **项目**：RLC4Aircraft — 复现 De Marco, D'Onza, Manfredi (*Nonlinear Dynamics*, 2023)《A deep reinforcement learning control approach for high-performance aircraft》  
> **编排架构**：Antigravity（主控 / Stage 1 精读 + 缺口补齐 + 缺陷修复） → Claude（Stage 2 架构设计 + Stage 4b 端到端集成审计） → Codex `gpt-6.2-astra` high（Stage 3 三路并行编码 + Stage 4a 核心公式与算法审计）  
> **审计报告源文档**：[AUDIT_CODEX_CORE.md](AUDIT_CODEX_CORE.md)（Codex 零上下文核心审计）、[AUDIT_INTEGRATION.md](AUDIT_INTEGRATION.md)（Claude 端到端集成审计）

---

## 1. 最终验收结论：**PASS（全门控通过，随时可启动正式训练）**

| 验收门控（`DESIGN_PLAN.md §5.2–5.3`） | 修复前 | 最终结果 | 状态 |
| :--- | :--- | :--- | :---: |
| **A1–A18 论文公式与契约逐条核查** | 14 PASS / 3 WARN / 1 FAIL | **18 / 18 PASS**（含 P1-01/02/03 & P2-01 全部闭环修复） | **PASS** |
| **静态代码检查 (`ruff check src scripts tests`)** | 0 errors | **All checks passed (0 errors)** | **PASS** |
| **快测套件 (`pytest -m "not jsbsim and not slow"`)** | 72 passed | **76 passed, 0 failed** | **PASS** |
| **核心包覆盖率 (`--cov-fail-under=85`)** | 79% | **89.47%**（`contracts`/`trainer`/`checkpoint`/`geodesy`/`units` 均 100%，`viz` 98–100%） | **PASS** |
| **全量测试（含真实 JSBSim + 端到端集成 `pytest --runslow`）** | 92 passed | **94 passed, 0 failed** | **PASS** |
| **真实 JSBSim 闭环冒烟训练 (`scripts/train.py`)** | `critic_loss 313.7 → 4.72` | 通过 + 有效配置快照 & `run_source` 溯源落盘 | **PASS** |
| **全 4 场景命令行验证 (`scripts/run_scenarios.py --all`)** | 根目录运行报 `evaluate` 导入错 | 根目录 `--all --dry-run` 与真实 JSBSim 4/4 全部退出码 `0` | **PASS** |
| **论文图表复现 (`scripts/make_figures.py`)** | 17 张 PNG | 17 张合成 PNG + 真实仿真（含 `scenario4/prey+chaser`）全部验证通过 | **PASS** |
| **规格书完整性 (`git diff docs/PAPER_SPEC.md`)** | 未改动 | **0 差异（只读规格完好）** | **PASS** |

---

## 2. 双路审计发现缺陷及修复闭环清单

两路独立审计合计发现 **0 项 P0、6 项 P1（Codex 5 项 + Claude 1 项）**，全部 6 项 P1 及 2 项关键 P2 均已在主控完成修复并补充回归单测：

| 缺陷编号 | 来源 | 问题描述 | 修复落地 | 回归验证 |
| :--- | :--- | :--- | :--- | :--- |
| **P1-01** | Codex | 非有限（`NaN`）终态可进入回放池，且 Bellman target 中 `0 * NaN = NaN` 污染整批更新 | 1. `env/jsbsim_env.py`：先验遥测有限性，非有限立即返回有限 `crash_penalty` 与零观测<br>2. `agents/replay_buffer.py`：`push()` 拒绝非有限数据<br>3. `agents/ddpg.py`：`_target()` 仅对 `alive = ~terminated` 行计算 `target_critic` | `test_p1_01_nan_guard_in_replay_and_bellman` ✅ |
| **P1-02** | Codex | `fdm.run()` 积分失败返回值被 `JSBSimFlightEnv.step()` 忽略 | `env/aircraft.py` 区分积分失败与低高保护；`jsbsim_env.py` 对 `not run_ok` 强制 `terminated=True, reason="crash"` 并记录 `integration_ok`/`ran_substeps` | `pytest --runslow` 全绿 ✅ |
| **P1-03** | Codex | 场景 3 传入裸 `EnvConfig()`（空 `reward.channels`）时漏掉受扰奖励重算 | `scenarios/base.py:86` 移除多余 `env.config.reward.channels` 真值拦截，空通道统一由 `build_reward` 补齐默认 Table 3 | `test_scenarios.py` + `test_integration.py` ✅ |
| **P1-04** | Codex | `scripts/train.py` 落盘的 `config_snapshot.yaml` 未反映 CLI 覆盖项且缺 `mock/simulation` 来源标识 | `scripts/train.py` 写入合并后的生效配置与 `run_source`；`Trainer` 写入 `summary.json`；`scripts/make_figures.py` 自动识别并在 Fig. 12 标题标注来源 | `scripts/train.py --smoke --seed 37` 实测 ✅ |
| **P1-05** | Codex | Fig. 15 将上游调度量 `lef_pos_norm * 25°` 标注为物理偏角 | `viz/figures.py:plot_fig15_flaps` 显式更名为 `Scheduled flap deflections` / `Leading edge (scheduled)`，消除误导 | `test_viz.py` ✅ |
| **P1-06** | Claude | `scripts/run_scenarios.py` 裸 `from evaluate import` 在项目根目录调用时报错 | `scripts/run_scenarios.py` 顶部将脚本所在目录加入 `sys.path` | 根目录 `run_scenarios.py --all --dry-run` ✅ |
| **P2-01** | Codex | `observation.wrap_heading=False` 连带取消了奖励侧航向折返（导致 A5 判 FAIL） | `env/jsbsim_env.py:_compute_errors` 始终对 `ErrorState.eps_psi_rad` 执行 `wrap_to_pi`，A5 转为 **PASS** | `test_p2_01_and_p2_04_env_guards` ✅ |
| **P2-04** | Codex | `JSBSimFlightEnv` 允许 `control_dt_s=0, substeps=0`，且无参 `reset()` 每次重播同一种子 | `jsbsim_env.py` 强制校验步长与子步为正数；`reset()` 仅在显式传入 `seed` 时重置 RNG 流 | `test_p2_01_and_p2_04_env_guards` ✅ |

### 保留观察的已知非阻塞 P2 项（不影响当前复现）
- `Trainer` 暂未实现中断续训（`resume_from`）及回放池持久化（`checkpoint.py` 已完整支持网络/优化器/$\sigma$ 往返加载与冻结导出）。
- `Trainer` 在跨回合保留 OU 衰减 $\sigma$ 时读取了 `_sigma` 内部属性（内置 `OUNoise`/`GaussianNoise` 均受支持；后续如需自定义 `NoiseProtocol` 可在契约中增补 `set_sigma()`）。
- `ChaserHook` 在 `lead_time_s > 0` 时使用真空速近似地速（默认 `lead_time_s = 0.0` 按论文实现，未启用该分支）。

---

## 3. 已知学术复现偏差声明（透明披露）

1. **R5（场景 3 传感器噪声注入位置）**：本复现按 Table 6 方差（$h$ 米制转英尺，角度/角速率弧度制）将零均值高斯噪声注入**策略观测层与奖励误差计算**；由于 JSBSim 内置 C++ `<flight_control>` 闭环不可从外部安全覆写物理状态属性，内环 FCS 仍读取真实状态。
2. **R6（场景 2/4 的 10 航点经纬度坐标）**：原论文仅在 Fig. 24/28 给出 10 个航点目标高度与空域图，未附经纬度数值表；`configs/scenario2_waypoints.yaml` 中的 10 组经纬度为几何反演重建（总航程 64.96 km / 约 255 s），支持随时替换或开启随机航点生成器。
3. **未配平自由响应下沉特性**：按论文 Table 1（$h=30{,}000\text{ ft}, u=750\text{ ft/s}, \alpha=\theta=0^\circ$）在无配平、中立杆位下开环运行 30 s，F-16 正常下沉约 8.7–9.2k ft 且保持数值稳定与空中姿态（$>15{,}000\text{ ft}$），证实闭环主动 RL 俯仰控制的必要性。

---

## 4. 后续正式训练与出图命令（待你决定何时启动）

当准备好在 M4 Pro 上启动论文级完整训练（预计 24 子步仅 0.14 ms/步，2889 回合总耗时约 0.5–1 小时）时，依次运行：

```bash
# 1. 启动完整 DDPG 训练（连续 5 回合平均回报 >= -50 自动早停）
PYTHONPATH=src uv run --frozen python scripts/train.py \
  --config configs/train_baseline.yaml \
  --out artifacts/runs/full_train

# 2. 冻结最佳权重，零样本部署验证全部 4 个场景
PYTHONPATH=src uv run --frozen python scripts/run_scenarios.py \
  --all \
  --checkpoint artifacts/runs/full_train/checkpoints/best.pt \
  --out artifacts/runs/full_eval

# 3. 从真实训练曲线与 4 场景仿真数据一键生成全套论文复现图表（Figs. 10–28）
PYTHONPATH=src uv run --frozen python scripts/make_figures.py \
  --source artifacts/runs/full_eval \
  --returns artifacts/runs/full_train/returns.npy \
  --out artifacts/figures/full_repro
```
