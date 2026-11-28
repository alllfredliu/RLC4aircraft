# Stage 4a 单机核心代码审计

审计基线为 `0e8365bc850fbc3e66744fb3fa05871615c21d01`。**A1–A18 共 14 项 PASS、3 项 WARN、1 项 FAIL。P0 为 0 项，P1 为 5 项。** 默认配置的奖励公式、单位、动作顺序和有限样本 DDPG 更新通过。真实单机入口能够训练和出图，但数值故障能污染训练，部分图线和运行来源也会误导读者。现有 smoke 轨迹不足以证明论文中的跟踪性能。

依据为 `docs/PAPER_SPEC.md:96`、`docs/PAPER_SPEC.md:109`、`docs/PAPER_SPEC.md:149`、`docs/PAPER_SPEC.md:183` 至 `docs/PAPER_SPEC.md:217` 和 `docs/DESIGN_PLAN.md:1496` 至 `docs/DESIGN_PLAN.md:1513`。下文代码路径除显式前缀外均相对于 `src/rlc4aircraft/`。判定覆盖默认路径及明确支持的入口。WARN 表示核心计算成立，但特定入口或边界会改变结果。P1 表示可产生无效训练样本、错误实验记录或错误图示，P2 表示可配置路径、复现能力或使用边界的问题。范围为单机及场景 1–3。

## A1–A18 总表

| 项 | 判定 | 核查结果与源码证据 |
|---|---|---|
| A1 双曲惩罚 | PASS | `reward.py:28` 至 `reward.py:34`。令 L=λ(x−min)、R=λ(max−x)，τ=0 的闭式为 2 min(L,R,0)，左、右区间外导数分别为 +2λ、−2λ。τ>0 采用 hypot 平滑，±2λ 是远场斜率。数值锚点见 `tests/test_reward.py:17`。 |
| A2 对数障碍 | PASS | `reward.py:43` 至 `reward.py:49` 先填底值，再对开区间计算左右边距之对数和减去两倍半宽对数，并钳位到 [r_min,0]。依 `docs/PAPER_SPEC.md:139`，中点 (min+max)/2 取 0，两个端点和区间外取 r_min。`docs/DESIGN_PLAN.md:1497` 把峰值位置写错。 |
| A3 Table 3 | PASS | `configs/default.yaml:33` 至 `configs/default.yaml:39` 对应高度 ±5 ft、角速率 ±0.1 rad/s、角度 ±0.02 rad。高度 λ=1/398，其余 λ=125/78。物理读数经 `env/aircraft.py:26`、`env/jsbsim_env.py:105` 进入 `reward.py:79`，缩放另见 `observation.py:62`。2000 ft 的高度项为 −10.025126，1995 ft 才恰为 −10。 |
| A4 Table 6 | WARN | 换算本身通过。`scenarios/noise.py:27`、`scenarios/noise.py:33`、`scenarios/noise.py:42` 至 `scenarios/noise.py:46` 按方差开方，九通道独立采样，高度 1 m 标准差经 `units.py:21` 转为 3.28084 ft，其余为 0.1 rad 或 rad/s。`scenarios/step_noise.py:47` 以受扰高度计算误差。默认 YAML 下观测与奖励均受扰，裸 EnvConfig 入口漏掉奖励替换，见 P1-03。 |
| A5 航向折返 | FAIL | 默认 YAML 通过。`configs/default.yaml:21`、`env/jsbsim_env.py:102`、`observation.py:44`、`observation.py:62`、`env/jsbsim_env.py:160`。但观测开关设为 false 后原始奖励也失去折返，违反 `contracts.py:159` 和 `contracts.py:438` 的约定。场景 3 则在 `scenarios/step_noise.py:51` 始终折返。见 P2-01。 |
| A6 Polyak | PASS | `agents/ddpg.py:105` 至 `agents/ddpg.py:109` 对两对网络执行 dst.lerp_(src,τ)，得到旧 target × (1−τ) + online × τ。`tests/test_ddpg.py:44` 独立检验方向。 |
| A7 方位角 | PASS | `geodesy.py:15` 至 `geodesy.py:21` 默认以目标纬度余弦作分子因子，compat_printed=True 时用起点纬度，结果归一至 [0,2π)。`scenarios/waypoints.py:70`、`scenarios/waypoints.py:106` 转发该选项。接口在 Python 层可用，现有 YAML 构造入口 `scripts/evaluate.py:80` 未转发此参数。 |
| A8 两套索引 | PASS | `contracts.py:24`、`observation.py:45` 至 `observation.py:60` 的 13 项为 h,φ,θ,ψ,p,q,α,β,T,a,e,r,flap。`contracts.py:64`、`contracts.py:163` 至 `contracts.py:175` 明确重排成 h,p,q,φ,θ,ψ。`reward.py:68`、`reward.py:84` 以同一奖励顺序配对。 |
| A9 油门 | PASS | `contracts.py:449` 至 `contracts.py:455` 先轻微收缩端点，再用 0.5(a+1)。`env/aircraft.py:109` 至 `env/aircraft.py:114` 原值写入物理输入。安装包 `aircraft/f16/f16.xml:860` 至第 863 行在 FCS 内乘 2。`contracts.py:463` 的乘 2 用于逆映射。 |
| A10 第 13 维 | PASS | 默认 `configs/default.yaml:20`、属性 `env/properties.py:47`、读数 `env/aircraft.py:51`、选取 `observation.py:35`、放入第 13 维 `observation.py:59`。死属性常量在 `env/properties.py:50`，本路径使用 LEF。图中物理偏转另见 P1-05。 |
| A11 纬度 | PASS | `env/properties.py:13`、`env/properties.py:61`、`env/ic.py:29`、`env/aircraft.py:30`、`scenarios/waypoints.py:98` 统一使用大地纬度，经度沿用 long-gc-deg。 |
| A12 时基 | WARN | `configs/default.yaml:42` 至 `configs/default.yaml:45` 给出 24×1/120=0.2 s。`env/jsbsim_env.py:67` 校验乘积，`env/aircraft.py:75` 设置物理步长。失败子步的返回值被丢弃，见 P1-02。乘积相等也允许零步配置，见 P2-04。 |
| A13 终步 | PASS | `env/jsbsim_env.py:43` 至 `env/jsbsim_env.py:54` 中保护优先，末步高度绝对误差 >2000 ft 返回 terminated，否则 truncated，含恰等于 2000 ft。`configs/default.yaml:29` 至 `configs/default.yaml:31`、`env/jsbsim_env.py:162` 至 `env/jsbsim_env.py:169` 使失败额外加 −1000，成功仅保留当步奖励。`clamp_return` 是设计列出的显式绘图模式。 |
| A14 Bellman 掩码 | WARN | `training/trainer.py:126` 仅存 terminated。`agents/ddpg.py:71` 至 `agents/ddpg.py:77` 实现 r+γ(1−terminated)Q′，有限样本通过 `tests/test_ddpg.py:60` 的 −1/98 对照。非有限终态已进入 Q′ 时，0×NaN 仍为 NaN，见 P1-01。 |
| A15 死区非正 | PASS | 对有限物理误差与 Table 3 配置，`reward.py:30` 至 `reward.py:34` 显式归零并给平滑分支设上界，`reward.py:89` 累加非正项。`tests/test_reward.py:35`、`tests/test_reward.py:42` 分别覆盖上界和精确零。此结论针对 shaping。可选 clamp_return 在先前累计小于 −1000 时会产生正的终步补差（`env/jsbsim_env.py:166`）。 |
| A16 回放动作 | PASS | `training/trainer.py:122` 至 `training/trainer.py:126` 用 a_phys 驱动环境，用 a_norm 入池。`agents/replay_buffer.py:38`、`agents/replay_buffer.py:47`、`agents/ddpg.py:81` 贯通到 Critic。恰饱和时池中可为 ±1，执行映射在 `contracts.py:449` 内缩 1e−6。 |
| A17 空中初始条件 | PASS | `env/aircraft.py:72` 至 `env/aircraft.py:77` 加载机型，`env/ic.py:27` 至 `env/ic.py:51` 直接写 IC、起落架和发动机，`env/aircraft.py:92` 至 `env/aircraft.py:100` 执行 run_ic 并再次收起落架和启动发动机。该链没有调用跑道 reset00.xml。 |
| A18 输出初始化 | PASS | `configs/default.yaml:74`、`contracts.py:242` 给出 0.003。`agents/networks.py:11` 至 `agents/networks.py:13` 对权重、偏置分别均匀初始化，Actor 和 Critic 在 `agents/networks.py:32`、`agents/networks.py:42` 共用该输出层构造。 |

**OU 和单位常量。** `agents/noise.py:38` 至 `agents/noise.py:52` 实现指定的 σ√(2θdt)。固定 σ、令 d=θdt，离散平稳方差为 σ²/(1−d/2)，默认 d=0.03 时标准差约为 1.00759σ。`docs/DESIGN_PLAN.md:279` 的公式与实现吻合，“恰为 σ”的文字仅为近似。对范围内的 src、scripts 搜索 `0\.3048|3\.2808[34]|6_?371_?000`，仅命中 `units.py:7`、`units.py:8`、`units.py:12`、`units.py:13` 的定义或注释。

## P1 缺陷及复核方法

1. **P1-01　非有限终态会污染回放与下一次更新。** `env/jsbsim_env.py:157` 至 `env/jsbsim_env.py:171` 在保护分类前计算命令、误差、奖励，分类后仍投影无效遥测。`agents/replay_buffer.py:39` 至 `agents/replay_buffer.py:48` 校验形状却接受非有限观测和奖励。`agents/ddpg.py:74` 对整个批次求 Q′。`tests/test_env_jsbsim.py:127` 仅单测分类器。单机 reset 后用原始快照替换 h_ft=NaN，调用真正的 env.step，得到 crash、terminated=True、reward=NaN，next_obs 含 NaN。入池采样后 target=NaN；单独把奖励换成 −1000，target 仍为 NaN。建议先检查遥测，数值故障以有限罚分和合法终止观测结束，保留故障诊断；入池拒绝非有限数据，目标网络只评估需 bootstrap 的行。验收应覆盖含正常样本的混合批次并检查更新后参数有限。
2. **P1-02　物理积分失败仍可能返回正常 transition。** `env/aircraft.py:127` 至 `env/aircraft.py:134` 对 run() 失败返回 (False,ran)，`env/jsbsim_env.py:153` 忽略它并增加 step_index。用子步替身返回 (False,1)，保留 reset 时有限遥测，观察到 step_index=1、sim_time_s=0.0、两个结束标志均为 False、reason 为空。普通低高度保护仍可由后续高度检查捕获。建议区分积分器失败与高度保护，记录实际子步数，对 failed run 显式终止或抛出可辨识的仿真错误。验收同时检查正常的 24 子步和失败时的仿真时间。
3. **P1-03　同一 Table 3 默认奖励在场景 3 的两种入口得到不同回报。** `contracts.py:196` 的空通道表示默认值，`reward.py:55` 会补齐六项；但 `scenarios/base.py:86` 以 channels 的真值决定是否计算受扰奖励。`run_scenario(JSBSimFlightEnv(), …, StepScenario(), max_steps=1, seed=1)` 用中性动作 [0,0,0,0.5] 实测返回 −151.69095427969347，meta 标 environment；用同一条 info.errors 和默认 scorer 独立计算得 −152.34871504773523。YAML 入口的非空通道通过 `scenarios/base.py:106` 正确替换。建议标准环境在两种等价配置下都提供有效 scorer，保留定制环境显式传入 scorer 的能力；测试无噪、带噪和终步加罚三条路径。
4. **P1-04　训练来源和 CLI 生效配置没有完整随实验记录保存。** `scripts/train.py:50` 至 `scripts/train.py:59` 更新 dataclass，却在 `scripts/train.py:80` 传入旧 raw。`training/trainer.py:93`、`training/trainer.py:184` 分别写快照和摘要，均未记录 smoke/JSBSim 来源。实跑 `--max-episodes 1 --seed 37`，YAML 显示 seed=0、max_episodes=5000，checkpoint 为 37、1。另用 `--smoke` 生成返回序列，交给 `scripts/make_figures.py:177`、`scripts/make_figures.py:183`，Fig. 12 与真实训练采用同一无来源标记的标题。建议以生效配置和环境类型生成运行元数据，让读取 returns 的绘图入口保留来源；旧文件可标为来源未知。用相同 CLI 参数分别跑 mock 和 JSBSim，核对 YAML、checkpoint、Fig. 12 三者。
5. **P1-05　Fig. 15 将襟翼调度值画成物理偏角。** `viz/figures.py:95` 至 `viz/figures.py:105` 将上游 LEF/TEF 归一化值直接乘 25°/20°。安装包 `aircraft/f16/f16.xml:825`、第 830 行和第 844 行分别为 LEF 调度、限速执行器和角度输出；TEF 同类差别见该 XML 第 328、333 行。用已有场景 1 的 150 条物理动作从相同初值重放，逐样本高度与存档最大差为 0 ft；图中 LEF 与同一时刻 fcs/lef-pos-deg 最大差 **14.884047°**。TEF 在该轨迹的差为 0°。副翼同样需注明信号定义：`viz/figures.py:68`、`viz/figures.py:88` 使用 `env/aircraft.py:48` 的通用滚转通道，其角度与 XML 第 478 行的左副翼位置同一轨迹最大差 **8.606896°**。建议记录执行器实际位置并据此标图，旧记录只标成调度量或明确通道名；A10 的策略输入继续按规范取 LEF 归一化值。

## P2 缺陷与限制

| 项 | 触发条件、影响和修复建议 |
|---|---|
| P2-01 航向配置改变奖励 | `env/jsbsim_env.py:103` 以观测开关控制公共误差。359° 实际、1° 指令，设 false 后得到 −358°、航向罚 −19.9624318，短弧应为 +2°、罚约 −0.04778。建议始终对奖励误差取短弧，若保留未折返观测消融，单独定义其输入。`scenarios/step_noise.py:51` 已使用短弧。 |
| P2-02 协议噪声跨回合丢失衰减 | `training/trainer.py:106` 至 `training/trainer.py:111` 用私有 _sigma 恢复幅值，`contracts.py:415` 至 `contracts.py:423` 未规定该字段。三回合各两步、warmup=2、σ₀=0.2、decay=0.5、无下限。内置 OU 四次采样幅值为 [0.2,0.1,0.05,0.025]，用公开协议、内部名为 level 的替身则为 [0.2,0.1,0.2,0.1]。建议区分回合状态复位与全量初始化。`training/trainer.py:74` 的噪声 RNG 还会覆盖 `agents/noise.py:17` 中显式 noise.seed，建议定义种子优先级。 |
| P2-03 checkpoint 恢复边界 | `agents/checkpoint.py:22`、`agents/checkpoint.py:51`、`agents/checkpoint.py:83` 还原四个网络、两个优化器和 σ。`tests/test_ddpg.py:68` 至第 84 行验证同批次下一步更新相等。训练器另在 `training/trainer.py:69`、第 73、76、98、101、104 行初始化回放、RNG、噪声、历史和计数；保存的 episode 和 total_steps 只作 meta，`scripts/train.py:34` 至第 41 行无 resume。当前满足设计中的 agent 往返验收，无法实现中断训练的轨迹等价续跑。若承诺续训，持久化回放、各 RNG、噪声及早停/最佳历史，比较连续 N 回合和中断续跑结果。另在 `agents/checkpoint.py:70`、第 77、91 行，CPU 导出会先按快照的训练设备建 agent，原配置显式 mps 的权重在无 MPS 主机会触发 `agents/ddpg.py:25`；可直接在请求的设备重建 Actor。 |
| P2-04 reset 和时间边界 | `env/jsbsim_env.py:120` 至第 122 行每次重建 RNG，固定 config.seed=9 时连续 reset() 都得到航向 5.467937011969566 rad；显式 reset(seed=42) 后再无参 reset 也跳回相同航向。建议沿用 Gym 的 RNG 流，仅在首次或显式给种子时初始化。`env/jsbsim_env.py:67` 只验乘积，control_dt_s=0、substeps=0 被接受，实测 step 后 sim_time_s=0。应另验有限正步长和正整数子步。`training/trainer.py:64`、第 115、144 行的独立上限可先于环境截止，导致无 time_limit_fail 奖励；作为外部截断时应记录原因，拒绝非正训练长度。 |
| P2-05 多回合真实数据目录无法直接出图 | `scripts/evaluate.py:200` 至第 202 行输出 episode0001/ 等子目录，`scripts/make_figures.py:160` 至第 167 行只认根目录或直属 scenarioN。实际生成两个 150 步的真实回合后，对父目录绘图退出码 2，报 `No saved runs or training history in …/episodes`。若同时找到 returns，`scripts/make_figures.py:172` 至第 179 行还允许只画回报而跳过轨迹。建议支持选择具体回合，遇到多个候选显式列出；目前直接传 episode0001 可用。 |
| P2-06 输出目录复用会混合多次实验 | `scripts/train.py:61` 允许指定同一输出目录，默认时间戳也只精确到秒。`training/callbacks.py:29` 追加 CSV，`training/callbacks.py:42` 覆写 returns，`training/trainer.py:88` 使用固定 checkpoint 名。再次运行后 CSV 中可有两次 episode 1 而曲线仅含后一次。绘图的 `scripts/make_figures.py:131`、第 143、181–201 行只重写本次图号，在同一目录从合成全套切到单个真实场景会留下旧图。建议分运行建目录或落盘本次清单、检测冲突。 |
| P2-07 冻结策略缺少观测预处理契约 | `agents/checkpoint.py:51` 至第 59 行未保存 observation.scale、offset、clip 或 flap_channel。`scripts/evaluate.py:55` 和第 59 行独立读取权重和场景配置。训练若调整缩放，按默认场景评估会对同一观测作不同投影，权重与维数检查均发现不了。建议快照附输入契约，加载时与评估配置校验；旧快照可对照同目录配置并披露不确定项。 |

## 训练、场景与图形的端到端证据

- **DDPG 更新。** `agents/ddpg.py:45` 冻结目标网络；第 79–97 行用归一化动作拟合 Critic 的 MSE，暂时冻结 Critic 参数后对 Actor 优化 −mean Q，各自裁剪梯度并执行软更新。默认 warmup 先执行确定性动作；第 W 条入池且满足 batch_size 后可开始学习，第 W+1 个动作才首次带噪。`training/trainer.py:116` 至第 144 行与 `docs/DESIGN_PLAN.md:292`、第 311 行一致。若 warmup 恰在回合末结束，边界处 reset 两次，内置 OU 的 reset 不消耗随机数。五回合早停须窗口填满，见 `training/callbacks.py:18`。
- **场景 1。** `configs/scenario1_heading_alt.yaml:5` 至第 8 行、`scripts/evaluate.py:69` 至第 75 行给定 95° 初始航向；`configs/default.yaml:63` 和第 64 行给定 27000 ft、0 rad。30 s、150 步；基线训练则在 `env/ic.py:27` 随机化航向。
- **场景 2。** `configs/scenario2_waypoints.yaml:6` 至第 18 行定义十个固定航点及 800 m 阈值，平面坐标是几何重建值；`scenarios/waypoints.py:89`、第 97–107 行按大圆水平距离切换、用当前航点高度和方位角更新命令。`geodesy.py:8` 至第 12 行钳位 Haversine 的舍入误差。最后一个点通过 completed 结束 rollout（`scenarios/base.py:111`），判读结束原因时还需读取 meta.completed。`tests/test_scenarios.py:120`、第 128 行覆盖路线长度与随机约束。
- **场景 3。** `configs/scenario3_step_noise.yaml:7` 至第 22 行定义 80/160 s 两次切换和九个噪声通道，`scenarios/step_noise.py:34` 至第 40 行比较舍入后的时间，终点 240 s 沿用末段。参考高度为 500/2000/500 m，航向为 350/60/350°。`scenarios/step_noise.py:65` 至第 71 行更新受扰观测前八项。按设计，内环 FCS 使用真实遥测，仅策略测量层受扰；这是相对于论文的已知偏差（`docs/DESIGN_PLAN.md:586` 至第 597 行）。
- **真实记录闭环。** 分别将 `artifacts/smoke/scenarios_real/scenario{1,2,3}` 的现有 NPZ/JSON 与 `artifacts/smoke/train_jsbsim/returns.npy` 传给绘图 CLI。三个目录分别输出 7、9、3 个 PNG（各含 Fig. 10、12）。实际轨迹依次为 150 步/30.000 s/time_limit_fail、239 步/47.683 s/crash、268 步/53.583 s/crash；场景 3 这条记录尚未到达第一次阶跃。图号、存档加载、场景 3 的 sensor_telemetry 均可贯通，不能据这些 smoke 图判断航点完成度或阶跃响应。`scenarios/base.py:148`、第 164–192 行负责存取，`viz/figures.py:112`、第 137、168 行及 `viz/tracks.py:60` 负责绘图换算。
- **真实训练入口。** 在临时目录以 `scripts/train.py --max-episodes 1 --seed 37` 运行，得到 1 回合、150 步、best_return=−3862.15、0 次更新。默认 warmup=1000，该次只验证真实环境、配置与落盘。另执行 `uv run --frozen pytest --runslow tests/test_env_jsbsim.py -k 'not two_f16'`，得到 `12 passed, 1 deselected in 0.22s`。

## 必跑命令原始输出

在仓库根目录运行，uv、pytest、ruff、Matplotlib 缓存和 coverage 数据指向临时目录，禁写 Python 字节码。下文为合并的标准输出和标准错误。coverage 为命令指定的全包口径；其中自动列出的范围外模块仅保留原文。绘图测试在子进程使用 synthetic（`tests/test_viz.py:12`），本次覆盖率中 viz 为 0%，真实出图核验另列于上节。

### 快测与覆盖率

`PYTHONPATH=src uv run --frozen pytest -m "not jsbsim and not slow" --cov=src/rlc4aircraft --cov-report=term-missing`，退出码 0。

```text
........................................................................ [100%]
================================ tests coverage ================================
______________ coverage: platform darwin, python 3.11.18-final-0 _______________

Name                                        Stmts   Miss  Cover   Missing
-------------------------------------------------------------------------
src/rlc4aircraft/__init__.py                    3      0   100%
src/rlc4aircraft/agents/__init__.py             6      0   100%
src/rlc4aircraft/agents/checkpoint.py          52      0   100%
src/rlc4aircraft/agents/ddpg.py                89      7    92%   26, 28, 112-114, 118-121
src/rlc4aircraft/agents/networks.py            33      1    97%   31
src/rlc4aircraft/agents/noise.py               36      2    94%   15, 40
src/rlc4aircraft/agents/replay_buffer.py       46      5    89%   21, 40, 42, 44, 54
src/rlc4aircraft/config.py                    118     22    81%   33, 47, 49, 55, 61, 77-79, 85, 90, 95, 99-101, 105, 119, 124, 129, 132, 137, 151-152
src/rlc4aircraft/contracts.py                 235      0   100%
src/rlc4aircraft/env/__init__.py                4      0   100%
src/rlc4aircraft/env/aircraft.py               71     52    27%   26-27, 62-63, 67-69, 72-78, 86-100, 104-115, 124-134, 137, 140
src/rlc4aircraft/env/ic.py                     17     10    41%   26-52
src/rlc4aircraft/env/jsbsim_env.py             97     58    40%   64-89, 94, 97-99, 102-105, 120-143, 148-180, 183
src/rlc4aircraft/env/properties.py             67      0   100%
src/rlc4aircraft/geodesy.py                    28      0   100%
src/rlc4aircraft/observation.py                36      5    86%   23, 25, 33, 42-43
src/rlc4aircraft/reward.py                     67      4    94%   26, 41, 67, 115
src/rlc4aircraft/scenarios/__init__.py          6      0   100%
src/rlc4aircraft/scenarios/base.py            103      8    92%   31, 42, 81, 87-89, 95, 104, 173
src/rlc4aircraft/scenarios/noise.py            26      1    96%   32
src/rlc4aircraft/scenarios/prey_chaser.py     172     13    92%   85, 98, 101-103, 112-114, 140, 143, 162, 247, 291
src/rlc4aircraft/scenarios/step_noise.py       42      3    93%   24, 27, 44
src/rlc4aircraft/scenarios/waypoints.py        78      8    90%   40, 51, 55, 75, 80, 83, 92-93
src/rlc4aircraft/training/__init__.py           3      0   100%
src/rlc4aircraft/training/callbacks.py         31      1    97%   14
src/rlc4aircraft/training/trainer.py          116      0   100%
src/rlc4aircraft/units.py                      22      0   100%
src/rlc4aircraft/viz/__init__.py                0      0   100%
src/rlc4aircraft/viz/figures.py                94     94     0%   3-177
src/rlc4aircraft/viz/style.py                  11     11     0%   3-28
src/rlc4aircraft/viz/tracks.py                 75     75     0%   3-122
-------------------------------------------------------------------------
TOTAL                                        1784    380    79%
72 passed, 11 deselected in 14.27s
```

### 静态检查

`uv run --frozen ruff check src scripts tests`，退出码 0。

```text
All checks passed!
```

### 规格书完整性

`git diff docs/PAPER_SPEC.md` 标准输出和标准错误均为空，退出码 0。另对工作区和暂存区分别执行带 `--exit-code` 的 diff，均为空且退出码为 0。

本次仓库写入仅为本报告。最终核查时共享工作区另外出现未跟踪的 `tests/test_integration.py`；它在初始文件清单中尚未出现，不在上述快测数字及本次审计结论内。
