# 论文精读与复现技术规格书（Paper Specification）

> **目标论文**：Agostino De Marco, Paolo Maria D'Onza, Sabato Manfredi (2023). *A deep reinforcement learning control approach for high-performance aircraft*. **Nonlinear Dynamics**, 111:17037–17077. DOI: `10.1007/s11071-023-08725-y`
> **原论文 PDF**：`/Users/alfred/Desktop/Documents 文献/Zotero/storage/BXAAJQB2/V A deep reinforcement learning control approach for high-performance aircraft.pdf`
> **文档角色**：本规格书由主控（Antigravity）逐节、逐表、逐图精读原论文 41 页后整理，作为 **Stage 2（Claude 架构设计与实施规划）**、**Stage 3（Codex 并行编码）** 与 **Stage 4（Codex 独立审计）** 的唯一论文事实基准（Single Source of Truth）。

---

## 1. 复现核心目标与技术路线总览

1. **核心科学问题**：直接对高保真非线性 6-DoF 战斗机飞行动力学模型（General Dynamics **F-16 Fighting Falcon**，含官方气动、推力与内置飞控系统 FCS）应用无模型深度强化学习算法（**DDPG**），训练端到端飞行控制智能体输出归一化飞行员操纵指令，实现跨飞行包线（亚声速/近跨声速、大范围高度与航向机动）的自动跟踪控制。
2. **核心复现范式**：
   - **仅训练一个基础策略**（定值航向/高度跟踪任务，Sect. 4.1）。
   - **冻结该同一策略权重**，直接零样本泛化部署到 4 个难度递增的验证场景（Sect. 4.2.1–4.2.4）：定值航向高度跟踪、10 航路点三维跟踪、阶跃目标+高斯传感器噪声鲁棒性验证、双机 Prey–Chaser 空中追逃对抗。
3. **仿真与训练技术栈替换说明**：
   - 原论文使用 `JSBSim`（C++ 开源飞行动力学库）通过 S-Function 接入 `MATLAB/Simulink Reinforcement Learning Toolbox`，并在部分双机可视化中接入 `FlightGear`。
   - 本机环境（Apple M4 Pro, 24 GB RAM）未安装 MATLAB/Simulink；复现采用 **Python + 官方 `jsbsim` Python 绑定（同源 C++ 物理内核及官方 `aircraft/f16` XML 配置）+ `PyTorch` + `Gymnasium` + `matplotlib`**。FlightGear 实时渲染不作为强依赖，改用 2D/3D Matplotlib（可选预留 FlightGear 轨迹导出接口）。

---

## 2. 6-DoF 刚体飞行动力学与 F-16 模型（Sect. 2, Appendices A–C）

### 2.1 参考坐标系与 13 维物理状态向量

- **惯性地面坐标系 $F_E = \{O_E; x_E, y_E, z_E\}$**：局部切平面 NED（North-East-Down），$x_E$ 指北、$y_E$ 指东、$z_E$ 指向地心，高度 $h = -z_{E,G}$。
- **机体坐标系 $F_B = \{G; x_B, y_B, z_B\}$**：原点在质心 $G$，$x_B$ 沿机身指向机头（滚转轴）、$y_B$ 指向右翼尖（俯仰轴）、$z_B$ 指向机腹（偏航轴）。
- **风轴坐标系 $F_W$**：由攻角 $\alpha = \arctan(w/u)$ 与侧滑角 $\beta = \arcsin(v/V)$ 定义，$V = \sqrt{u^2+v^2+w^2}$。
- **13 维物理状态向量（Eq. 19）**：
  $$\boldsymbol{x} = [u, v, w,\ p, q, r,\ x_{E,G}, y_{E,G}, z_{E,G},\ q_0, q_x, q_y, q_z]^T$$
  采用**姿态四元数** $(q_0, q_x, q_y, q_z)$ 避免欧拉角万向锁（Eq. 18），并在每步转换为标准 ZYX 欧拉角 $(\psi, \theta, \phi)$（偏航/航向、俯仰、滚转）供控制与观测使用。
- **核心方程组（由 JSBSim 内部 C++ 求解器精确积分，复现无需手写 6-DoF ODE，但需理解状态含义）**：
  - 线动量守恒 CLMEs（Eqs. 1–10）
  - 角动量守恒 CAMEs（Eqs. 11–15）
  - 航迹方程 FPEs（Eqs. 16–17）
  - 四元数运动学方程 KEs（Eq. 18）

### 2.2 F-16 气动与推力模型（Appendices A & B）

- **官方配置文件来源**：JSBSim 官方仓库 `aircraft/f16/f16.xml`（`<aerodynamics/>`、`<propulsion/>`、`<flight_control/>`）与 `engine/F100-PW-229.xml`（已随 `jsbsim` Python 包内置）。
- **气动系数叠加（Eqs. A1–A6）**：包含升力 $C_L$（含地面效应 $k_{CL,ge}$、前缘襟翼 $\delta_{f,\text{LE}}$、后缘襟翼 $\delta_{f,\text{TE}}$、减速板 $\delta_{\text{sb}}$、俯仰阻尼）、阻力 $C_D$（含马赫数阻力与起落架 $\tilde{\delta}_{\text{gear}}$）、侧力 $C_Y$ 及滚转/俯仰/偏航力矩系数 $C_L, C_M, C_N$。
- **普惠 F100-PW-229 发动机参数（Table 7）**：
  | 属性 | 符号 | 数值 |
  | :--- | :--- | :--- |
  | 海平面最大静推力（军推） | $T_{\max,\text{SL}}$ | $17{,}800.0\ \text{lbf}$ ($79{,}178.3\ \text{N}$) |
  | 海平面最大加力推力 | $T_{\max,\text{ab,SL}}$ | $29{,}000.0\ \text{lbf}$ ($128{,}998\ \text{N}$) |
  | 涵道比 | BPR | $0.4$ |
  | 巡航耗油率 | TSFC | $0.74\ \text{lb}/(\text{lbf}\cdot\text{h})$ |
  | 加力耗油率 | ATSFC | $2.05\ \text{lb}/(\text{lbf}\cdot\text{h})$ |
  | 推力线安装角 / 偏心距 | $\mu_T / e_T$ | $0.0^\circ$ / $0.0\ \text{m}$ |

### 2.3 F-16 飞控系统（FCS）与控制通道（Sect. 2.1.5, Fig. 5, Appendix C）

**核心架构（Fig. 5）**：RL 智能体**不直接**驱动舵面偏转角，而是替代人类飞行员向 F-16 原生 FCS 发送 4 路归一化操纵杆/脚蹬/油门指令；FCS 内部通过多路 PID 与包线保护逻辑进行滤波和限幅，最终输出 7 路完整执行器信号至 6-DoF 动力学：

- **智能体输出动作向量（Eq. 20，4 维）**：
  $$\tilde{\boldsymbol{u}}_{\text{agt}} = [\tilde{\delta}_a,\ \tilde{\delta}_e,\ \tilde{\delta}_r,\ \tilde{\delta}_T]^T$$
  对应 JSBSim 输入属性及取值范围（由 Fig. 13 与 Appendix C 交叉实证）：
  | 分量 | 含义 | JSBSim 输入属性 | 智能体输出范围 | FCS 滤波后范围 / 物理舵面 |
  | :--- | :--- | :--- | :--- | :--- |
  | $\tilde{\delta}_a$ | 副翼滚转指令 | `fcs/aileron-cmd-norm` | $[-1,\ 1]$ | `fcs/roll-rate-command` $\in [-1,1]$ $\to$ `fcs/aileron-pos-rad` $\in [-0.375, 0.375]\ \text{rad}$ ($\approx \pm 21.5^\circ$) |
  | $\tilde{\delta}_e$ | 升降舵俯仰指令 | `fcs/elevator-cmd-norm` | $[-1,\ 1]$ | 经俯仰速率/$n_{zB}$ 级联 PID 与 $\alpha\to 30^\circ$ 防失速限幅、过载限幅 $n_{zB}\in[-4, 9]$ |
  | $\tilde{\delta}_r$ | 方向舵偏航指令 | `fcs/rudder-cmd-norm` | $[-1,\ 1]$ | 经偏航阻尼/侧向过载 PID 强烈滤波（抑制侧滑角 $\beta$，见 Fig. 13 底图） |
  | $\tilde{\delta}_T$ | 油门杆指令 | `fcs/throttle-cmd-norm` | $[0,\ 1]$ | FCS 映射为 $\delta_T \in [0,\ 2]$，其中 $\delta_T \ge 1$ 触发加力燃烧室（Afterburner，见 Fig. 13 顶图与 Appendix C） |

- **完整动力学输入向量（Eq. 21，7 维）**：
  $$\boldsymbol{u} = [\delta_a,\ \delta_e,\ \delta_r,\ \delta_T,\ \delta_{f,\text{TE}},\ \delta_{f,\text{LE}},\ \delta_{\text{sb}}]^T$$
  其中后缘襟翼 $\delta_{f,\text{TE}}$、前缘襟翼 $\delta_{f,\text{LE}}$（见 Fig. 15，俯冲机动时 FCS 自动偏转至 $15^\circ\text{–}25^\circ$）及减速板 $\delta_{\text{sb}}$（高攻角低速防深失速，最大 $60^\circ$，放起落架限 $43^\circ$）均由 JSBSim F-16 内置 XML FCS 自动驱动。

> **关键实现注意**：使用 JSBSim 官方 `f16` XML 时，以上 FCS PID（滚转 $V_{\text{CAS}}\ge 20\text{ kt}$、俯仰 $V_{\text{CAS}}\ge 5\text{ kt}$、偏航 $V_{\text{CAS}}\ge 10\text{ kt}$）、过载限制、前/后缘襟翼调度与加力燃烧室映射均已由 JSBSim 内部 `<flight_control>` 与 `systems/` 自动执行；**必须通过实测确认当前 `jsbsim` pip 包自带的 `f16.xml` 中 `fcs/throttle-cmd-norm` 范围（`[0,1]` 是否映射加力到 `fcs/throttle-pos-norm` $\in [0,2]$ 或是否需要检查 `f16` XML 的具体实现）**。

---

## 3. 强化学习问题形式化（Sect. 3 & 4.1, Fig. 11, Tables 1–4）

### 3.1 基础训练任务设定（Heading & Altitude Following）

- **初始条件（Table 1）**：
  | 参数 | 符号 | 初始值 |
  | :--- | :--- | :--- |
  | 高度 | $h$ | $30{,}000.0\ \text{ft}$ ($9{,}144.0\ \text{m}$) |
  | 机体前向速度 | $u$ | $750.0\ \text{ft/s}$ ($228.6\ \text{m/s}$，约 $M \approx 0.75$) |
  | 机体侧向/垂向速度 | $v, w$ | $0.0\ \text{ft/s}$, $0.0\ \text{ft/s}$ |
  | 初始纬度 | $\mu$ | $47.0^\circ\text{N}$ |
  | 初始经度 | $l$ | $122.0^\circ\text{E}$ |
  | 初始滚转/俯仰角 | $\phi, \theta$ | $0.0^\circ$, $0.0^\circ$ |
  | 初始航向角 | $\psi$ | 均匀随机 $\mathcal{U}(0, 360^\circ)$ |
- **目标状态（30 s 内达到平飞稳态）**：
  - 目标高度 $h_c = 27{,}000\ \text{ft}$ ($8{,}229.6\ \text{m}$)
  - 目标航向 $\psi_c = 0^\circ$
  - 目标姿态 $\phi_c = 0^\circ,\ \theta_c = 0^\circ$（机翼水平、机身水平）
  - 目标角速度 $p_c = q_c = r_c = 0\ \text{deg/s}$
- **离散时间步与回合长度（Table 2 & Table 4）**：
  - 采样周期 $\Delta t = 0.2\ \text{s}$（5 Hz 控制频率）
  - 每回合最大步数 $T = 150$ 步（即 $t_T = 30.0\ \text{s}$）

### 3.2 13 维观测向量 $\chi$（Eqs. 42–43, Fig. 11）

误差变量定义（Eq. 42）：
$$\epsilon_h = h_c - h,\quad \epsilon_\phi = \phi_c - \phi,\quad \epsilon_\theta = \theta_c - \theta,\quad \epsilon_\psi = \psi_c - \psi,\quad \epsilon_p = p_c - p,\quad \epsilon_q = q_c - q$$

观测向量定义（Eq. 43，共 **13 维**）：
$$\boldsymbol{\chi} = \big[\epsilon_h,\ \epsilon_\phi,\ \epsilon_\theta,\ \epsilon_\psi,\ \epsilon_p,\ \epsilon_q,\ \alpha,\ \beta,\ \tilde{\delta}_T,\ \tilde{\delta}_a,\ \tilde{\delta}_e,\ \tilde{\delta}_r,\ \tilde{\delta}_f\big]^T$$

**关键细节与单位制实证**：
1. **Fig. 11 数据流**：观测模块接收 `previous action`（上一控制步动作）、`states`（飞机状态）及 `pilot related states`（FCS/操纵面状态），共同拼出 $\boldsymbol{\chi}$。
2. **航向误差 $\epsilon_\psi$ 必须做最短角差包裹（wrapping）**：由 Fig. 26（目标航向 $350^\circ$ 在 $0^\circ/360^\circ$ 跳变处平滑跟踪）可知，计算 $\epsilon_\psi$ 时必须将角度差归一化到 $[-\pi, \pi]\ \text{rad}$（即 $[-180^\circ, 180^\circ]$），否则跨北向会产生 $\pm 2\pi$ 虚假巨额惩罚。
3. **第 13 维 $\tilde{\delta}_f$**：表示襟翼状态/指令信号（见第 6 节待设计确认项，对应 JSBSim `fcs/flap-pos-norm` 或前/后缘襟翼位置归一化值）。

### 3.3 奖励函数设计（Sect. 3.11, Eqs. 39–41, Fig. 10, Table 3）

总即时奖励为各误差项惩罚之和（Eq. 41），**严格非正**（$r(x) \le 0$），防止智能体为了刷正奖励而在目标点附近绕圈拖延：
$$r_k = \sum_{i=1}^{6} r(\chi_i), \quad \chi_{1..6} = (\epsilon_h, \epsilon_p, \epsilon_q, \epsilon_\phi, \epsilon_\theta, \epsilon_\psi)$$

论文比较了两种基函数，最终选用**双曲惩罚函数**（效果显著优于对数障碍）：

1. **双曲惩罚函数（Eq. 40 — 论文最终采用）**：
   $$r(x) = \lambda(x - x_{\min}) - \sqrt{\lambda^2(x - x_{\min})^2 + \tau^2} + \lambda(x_{\max} - x) - \sqrt{\lambda^2(x_{\max} - x)^2 + \tau^2}$$
   - **当 $\tau = 0$ 时（Table 3 全部 6 项均取 $\tau = 0$！）**，解析化简为精确的**分段线性死区惩罚（piecewise-linear deadzone）**：
     $$r(x)\Big|_{\tau=0} = \begin{cases} 0, & x \in [x_{\min}, x_{\max}] \\ -2\lambda(x - x_{\max}), & x > x_{\max} \\ -2\lambda(x_{\min} - x), & x < x_{\min} \end{cases}$$
   - **重要勘误（由 Eq. 40 与 Fig. 10 右图实证）**：正文文字称区间外斜率为 $\pm\lambda$，但按 Eq. (40) 公式及 Fig. 10 右图（$\lambda=1, x_{\max}=2, x=5 \implies r(5) \approx -6.06$），区间外实际斜率为 **$\pm 2\lambda$**。复现必须严格按 **Eq. (40) 公式**实现！

2. **Table 3 双曲惩罚超参数与单位制数学实证**：
   | 误差项 | $x_{\min}$ | $x_{\max}$ | $\lambda$ | $\tau$ | 实证单位 |
   | :--- | :---: | :---: | :---: | :---: | :--- |
   | 高度误差 $\epsilon_h$ | $-5$ | $5$ | $1/398$ | $0$ | **ft**（英尺） |
   | 滚转角速率误差 $\epsilon_p$ | $-0.1$ | $0.1$ | $125/78$ | $0$ | **rad/s** |
   | 俯仰角速率误差 $\epsilon_q$ | $-0.1$ | $0.1$ | $125/78$ | $0$ | **rad/s** |
   | 滚转角误差 $\epsilon_\phi$ | $-0.02$ | $0.02$ | $125/78$ | $0$ | **rad** |
   | 俯仰角误差 $\epsilon_\theta$ | $-0.02$ | $0.02$ | $125/78$ | $0$ | **rad** |
   | 航向角误差 $\epsilon_\psi$ | $-0.02$ | $0.02$ | $125/78$ | $0$ | **rad** |

   > **单位制铁证（杜绝 ft/m 与 deg/rad 混用 Bug）**：
   > - 角度项：$\lambda = \frac{125}{78}$。当 $|\epsilon| = \pi \approx 3.14\ \text{rad}$ 时，超出死区距离 $3.14 - 0.02 = 3.12$，单步惩罚 $-2 \times \frac{125}{78} \times 3.12 = -10.0$（恰好凑整 $-10$！）。
   > - 高度项：$\lambda = \frac{1}{398}$。在终止判据 $|\epsilon_h| = 2000\ \text{ft}$ 处，超出死区距离 $1995 \approx 1990\ \text{ft}$，单步惩罚 $-2 \times \frac{1}{398} \times 1990 = -10.0$（同样恰好凑整 $-10$！）。
   > - 初始条件（$|\epsilon_h|=3000\text{ ft}$、随机 $|\epsilon_\psi| \le \pi\text{ rad}$）在未经训练策略下 150 步累积回报约 $-2000 \sim -4000$，与 **Fig. 12** 初期回合回报量级完全吻合！

3. **对数障碍惩罚函数（Eq. 39 — 论文前期对比基线，建议一并实现以便消融）**：
   - **重要勘误**：论文印刷版 Eq. (39) 存在两处排版错误（将 $(x_{\max}-x)$ 误印为 $(x_{\max}-x_{\min})$，且括号内正负号与 Fig. 10 左图相反）。对照 Fig. 10 左图（$x_{\min}=-2, x_{\max}=2, r_{\min}=-5, C=1$，在 $x=0$ 取最大值 $0$，靠近 $\pm 2$ 趋向 $-5$），正确数学形式为：
     $$r_{\log}(x) = \begin{cases} \max\!\left\{r_{\min},\ C\left[\log\big((x - x_{\min})(x_{\max} - x)\big) - \log\!\left(\tfrac{1}{4}(x_{\max}-x_{\min})^2\right)\right]\right\}, & x \in (x_{\min}, x_{\max}) \\ r_{\min}, & x \notin (x_{\min}, x_{\max}) \end{cases}$$

4. **终止条件与终值惩罚（Sect. 4.1）**：
   - 在回合末时刻 $t_T = 30\ \text{s}$（第 150 步），若 $|\epsilon_h| > 2000\ \text{ft}$，判定控制目标未达成，施加终值惩罚，使本回合最终累积回报标记为 $R_T = -1000$（注意：在实现中通常表现为在终步额外追加惩罚项或将终步回报置为使总回报达到 $-1000$ / 追加 $-1000$ 罚分；需在 `DESIGN_PLAN.md` 中明确 MDP 步级奖励语义，保证 Bellman backup 一致性）。
   - 同时需考虑物理安全保护（如坠地 $h \le 0$ 或数值发散 `NaN` 提前终止并给大负惩罚）。

---

## 4. DDPG 算法与训练超参数（Sect. 3.7–3.10, Tables 2, 4, 5, Fig. 12）

### 4.1 算法机制

- **框架**：Off-policy Actor-Critic（确定性策略 $\mu_\theta(s)$ + 动作价值函数 $Q_\phi(s, a)$）。
- **稳定化组件**：
  1. 经验回放池（Experience Replay Memory, ERM），随机采样 mini-batch 打破时序相关性。
  2. 目标网络（Target Actor & Target Critic），采用指数滑动软更新（Eq. 38）：
     $$\vartheta_{\text{target}} \leftarrow \tau \vartheta_{\text{trained}} + (1 - \tau) \vartheta_{\text{target}}, \quad \tau \ll 1$$
     *(注：原文 Eq. 38 将下标写成 $\vartheta_{k+1} \leftarrow \tau\vartheta_k + (1-\tau)\vartheta_{k+1}$，按文字描述“target networks slowly track the trained networks”应为标准 DDPG Polyak 更新 $\theta' \leftarrow \tau\theta + (1-\tau)\theta'$)*。
  3. 探索噪声：确定性动作加随机扰动 $a_k \leftarrow a_k + \xi_k$（裁剪至合法动作空间），噪声标准差按步衰减。

### 4.2 论文已公布的训练超参数与基准（Tables 2, 4, 5）

| 类别 | 参数 | 论文值 |
| :--- | :--- | :--- |
| **采样与批大小** | Sample time $\Delta t$ | `0.2` s |
| | Mini-batch size | `256` |
| **探索** | Noise standard deviation decay | `1e-5`（每步乘法衰减 $1 - 10^{-5}$） |
| **优化器（Actor）** | Actor learning rate | `1e-3`（Adam） |
| | Actor gradient threshold | `1`（L2 梯度裁剪） |
| **优化器（Critic）** | Critic learning rate | `1e-3`（Adam） |
| | Critic gradient threshold | `1`（L2 梯度裁剪） |
| **训练停止条件** | Maximum number of episodes | `5000` |
| | Maximum steps per episode | `150` |
| | Stop training criteria | 连续 5 个回合平均回报 $\ge -50$ |
| **原文训练实测结果**<br>*(i7-9750H + RTX 2060)* | 实际收敛回合数 | `2889` episodes |
| | 最高单回合回报 | `-24.60` |
| | 总耗时 | `6 h 51 min` |

---

## 5. 四大验证仿真场景详细规格（Sect. 4.2.1–4.2.4, Table 6, Figs. 13–29）

所有 4 个场景均部署 **Sect. 4.1 训练得到的同一个冻结 DDPG 策略**（无重新训练，关闭探索噪声）。

### 5.1 场景 1：定值航向与高度跟踪（Sect. 4.2.1, Figs. 13–17）

- **设定**：与训练任务一致（初始 $h=30{,}000\text{ ft}=9{,}144\text{ m}$，$u=750\text{ ft/s}=228.6\text{ m/s}$，$\phi=\theta=0^\circ$，典型测试初值 $\psi(0) \approx 95^\circ$；目标 $h_c=27{,}000\text{ ft}=8{,}229.6\text{ m}$，$\psi_c=0^\circ$，时长 $30\text{ s}$）。
- **论文定性/定量行为基准**：
  - 约 $t \in [0, 12]\text{ s}$ 完成左转+俯冲机动，约 $12\text{–}15\text{ s}$ 后高度稳定在 $8{,}230\text{ m}$、$\psi,\phi,\theta \to 0^\circ$、$\beta \to 0^\circ$、$\alpha \to \sim 0.7^\circ$。
  - $t \in [12, 22]\text{ s}$ 期间 FCS 油门输出超过 $1.0$（触发加力燃烧室），同时方向舵经 FCS 强烈滤波保持极小侧滑。
  - 马赫数在 $0.65 \sim 0.91$ 区间变化，法向过载 $n_{z,\text{pilot}} \in [-3.5, +4.5]\text{ g}$。
  - 前缘襟翼 $\delta_{f,\text{LE}}$ 在俯冲期自动偏转至 $15^\circ\text{–}25^\circ$。

### 5.2 场景 2：10 航路点三维序列跟踪（Sect. 4.2.2, Fig. 18, Figs. 19–25）

- **机制**：依次给定 $n = 10$ 个三维航路点 $\{(l_{c,i}, \mu_{c,i}, h_{c,i})\}_{i=1}^{10}$。智能体每次仅观察当前目标航点；当质心到当前航点的 **Haversine 水平距离** 小于阈值距离 $R_{\text{wp}}$ 时，切换至下一航点。
- **动态参考航向公式（Eq. 44）**：
  - 论文印刷形式：
    $$\psi_{c,i}(t) = \operatorname{atan2}\Big\{\sin[l_{c,i} - l(t)]\cos\mu(t),\ \cos\mu(t)\sin\mu_{c,i} - \sin\mu(t)\cos\mu_{c,i}\cos[l_{c,i}-l(t)]\Big\}$$
  - **勘误提示**：标准球面大圆前向方位角第一项为 $\sin[l_{c,i}-l(t)]\cos\mu_{c,i}$（乘目标纬度余弦而非当前纬度余弦）。在该区域（纬度跨度 $<0.35^\circ$）两者误差极小（$<0.3\%$），建议默认采用标准大圆公式（并可配置兼容印刷式）。注意需将 `atan2` 结果统一到与 JSBSim 航向角一致的约定（北为 $0$、顺时针为正，弧度制）。
- **参考误差更新（Eq. 45）**：$\epsilon_h(t) = h_{c,i} - h(t)$，$\epsilon_\psi(t) = \text{wrap}(\psi_{c,i}(t) - \psi(t))$。
- **论文代表性 10 航点参考数据（提取自 Figs. 21, 23, 24，总飞行时长约 $255\text{ s}$）**：
  - 起点：$(\mu_0 = 47.0^\circ\text{N}, l_0 = 122.0^\circ\text{E})$，活动空域约 $47^\circ 00'\text{N}\text{–}47^\circ 22'\text{N}$、$121^\circ 45'\text{E}\text{–}122^\circ 05'\text{E}$（约 $40\text{ km} \times 40\text{ km}$）。
  - 10 航点目标高度序列：`[7382, 6277, 7841, 6871, 8588, 8481, 10150, 10421, 12157, 11506]` m（覆盖约 $20{,}600 \sim 39{,}900\text{ ft}$）。
  - 支持固定复现序列（对齐 Fig. 24）与随机航点序列两种模式。

### 5.3 场景 3：阶跃变化目标 + 零均值高斯传感器噪声（Sect. 4.2.3, Table 6, Fig. 26）

- **阶跃参考曲线（从 Fig. 26 精确提取，总时长 $240\text{ s}$）**：
  - 高度参考 $h_c(t)$：$[0, 80)\text{ s} \to 500\text{ m}$；$[80, 160)\text{ s} \to 2{,}000\text{ m}$；$[160, 240]\text{ s} \to 500\text{ m}$（测试低空大幅跨包线泛化）。
  - 航向参考 $\psi_c(t)$：$[0, 80)\text{ s} \to 350^\circ$；$[80, 160)\text{ s} \to 60^\circ$；$[160, 240]\text{ s} \to 350^\circ$（特意跨越 $0^\circ/360^\circ$ 跳变边界）。
- **加性零均值高斯传感器噪声参数（Table 6）**：
  | 受扰状态变量 | 单位 | 方差 $\sigma^2$ | 对应标准差 $\sigma$ |
  | :--- | :--- | :---: | :---: |
  | $p, q, r$ | $\text{rad/s}$ | `0.01` | $0.1\ \text{rad/s}$ ($\approx 5.73^\circ/\text{s}$) |
  | $h$ | $\text{m}$ | `1.0` | $1.0\ \text{m}$ ($\approx 3.28\ \text{ft}$) |
  | $\psi, \theta, \phi$ | $\text{rad}$ | `0.01` | $0.1\ \text{rad}$ ($\approx 5.73^\circ$) |
  | $\alpha, \beta$ | $\text{rad}$ | `0.01` | $0.1\ \text{rad}$ ($\approx 5.73^\circ$) |
  *(注：噪声加入状态观测向量 $\chi$，需注意 $h$ 噪声在米制生成后转英尺进入 $\epsilon_h$。原论文称也反馈至 FCS；由于 JSBSim 内部 C++ FCS 闭环不易外部注入传感噪声，设计阶段需说明观测噪声注入为主、或评估是否通过 JSBSim property 扰动近似 FCS 传感噪声)*。

### 5.4 场景 4：双机 Prey–Chaser 追逃场景（Sect. 4.2.4, Figs. 27–29）

- **架构（Fig. 29）**：同一仿真循环中运行 **2 个独立的 JSBSim F-16 实例**（Prey 猎物机、Chaser 追击机），分别由 **2 个完全相同的已训练冻结 DDPG 策略实例**控制。
- **引导逻辑**：
  - **Prey**：按场景 2 逻辑依次追踪 10 个三维航路点（Fig. 28 与 Fig. 24 航点高度一致）。
  - **Chaser**：按给定更新频率实时采集 Prey 的当前地理位置与高度 $(\mu_{\text{prey}}(t), l_{\text{prey}}(t), h_{\text{prey}}(t))$ 作为**虚拟航路点**，套用 Eq. (44)–(45) 计算期望航向与高度误差进行尾随追击。
- **验证现象（Figs. 27–28）**：Chaser 能在 Prey 转向（如 WP5→WP6）时主动切内圈收紧轨迹；在超冲（如过 WP8 后）时自动盘旋调头重新占据 Prey 尾后位置。

---

## 6. 论文勘误、隐含陷阱与待架构设计定型的缺省项（供 Claude 重点决策）

### 6.1 已识别的论文印刷勘误与工程陷阱

| 编号 | 位置 | 问题描述 | 复现处理原则 |
| :---: | :--- | :--- | :--- |
| **E1** | Eq. (39) | 对数障碍第二项误印为 $(x_{\max}-x_{\min})$ 且正负号与 Fig. 10 左图相反 | 严格按第 3.3 节修正公式实现，并通过单测复现 Fig. 10 左图数值 |
| **E2** | Eq. (40) 正文 | 正文称区间外斜率为 $\pm\lambda$，实际公式与 Fig. 10 右图斜率为 $\pm 2\lambda$ | 严格按 Eq. (40) 公式实现 |
| **E3** | Eq. (44) | 航向公式第一项乘 $\cos\mu(t)$ 而非标准球面大圆前向方位角的 $\cos\mu_{c,i}$ | 默认实现标准大圆前向方位角（可提供开关对照印刷式） |
| **E4** | Eq. (38) | 软更新下标写作 $\vartheta_{k+1}\leftarrow\tau\vartheta_k+(1-\tau)\vartheta_{k+1}$ | 按标准 DDPG Polyak 更新 $\theta_{\text{target}} \leftarrow \tau\theta + (1-\tau)\theta_{\text{target}}$ |
| **T1** | 单位制 | JSBSim 混用 ft/rad/deg，Table 3 为 **ft + rad + rad/s**，Table 6 为 **m + rad + rad/s**，绘图为 **m + deg** | 在环境层建立唯一严格的单位转换规范，严禁在奖励/观测/绘图层隐式混用 |
| **T2** | 航向周期性 | $\psi \in [0, 2\pi)$ 跨北向跳变 | $\epsilon_\psi$ 必须始终 wrap 至 $[-\pi, \pi]\ \text{rad}$ |
| **T3** | 物理积分步长 | RL 控制步长 $\Delta t = 0.2\text{ s}$ 远大于刚体飞行力学稳定积分步长 | JSBSim 内部步长设为 $dt_{\text{sim}} = 1/120\text{ s}$ 或 $1/60\text{ s}$（例如每 RL step 推进 24 或 12 个物理子步） |
| **T4** | 加力油门映射 | 需验证 `jsbsim` Python 包内置 `f16.xml` 的油门属性范围与加力触发方式 | 在 `env-jsbsim` 单元测试中实测 `fcs/throttle-cmd-norm` $\in [0,1]$ 对推力/加力的真实行为，确保与 Appendix C / Fig. 13 一致 |
| **T5** | 第 13 维观测 $\tilde{\delta}_f$ | Eq. (43) 写为 $\tilde{\delta}_f$，但 F-16 有 $\delta_{f,\text{LE}}$ 和 $\delta_{f,\text{TE}}$ 两种襟翼 | 在设计文档中检查官方 JSBSim `f16.xml` 中 `fcs/flap-pos-norm` / `fcs/tef-pos-norm` / `fcs/lef-pos-norm` 并明确映射 |

### 6.2 论文未公开的超参数与设计决策项（请 Claude 在 `DESIGN_PLAN.md` 中定型并全部 YAML 化）

1. **Actor / Critic 神经网络结构**：隐藏层数、神经元数（参考 MATLAB RL Toolbox 常见连续控制配置如 Actor `[400, 300]` 或 `[256, 256]` + ReLU + 输出层 `tanh`/缩放，Critic 状态与动作拼接通道）、权重初始化。
2. **观测特征缩放/归一化**：注意 $\epsilon_h \sim O(3000\text{ ft})$ 而 $\epsilon_\phi, \epsilon_\theta, \alpha, \beta \sim O(0.1\text{ rad})$，量级相差 $10^4$ 倍！网络输入层必须做合理的固定尺度缩放或 LayerNorm/RunningNorm（同时保持奖励计算使用原始物理单位 ft/rad），否则梯度极易失衡。
3. **DDPG 缺失超参默认值**：折扣因子 $\gamma$（如 `0.99`）、目标网络软更新 $\tau$（如 `1e-3` 或 `5e-3`）、回放池容量（如 `1e6`）、学习启动预热步数 `warmup_steps`、每步梯度更新次数。
4. **探索噪声细节**：高斯噪声 vs Ornstein-Uhlenbeck（OU）噪声、初始标准差 $\sigma_0$（如 `0.2`–`0.3`）、最低噪声下限 $\sigma_{\min}$；注意 MATLAB RL Toolbox 默认每步乘法衰减 $\sigma \leftarrow \sigma(1 - 10^{-5})$。
5. **终止惩罚 $R_T = -1000$ 的步级 MDP 处理**：在 $t=t_T$ 且 $|\epsilon_h| > 2000\text{ ft}$ 时如何准确注入终步惩罚，以及坠地/失控（如 $h < 100\text{ ft}$ 或 $V < 50\text{ ft/s}$）早停保护设计。
6. **航点切换半径 $R_{\text{wp}}$**：由 Fig. 24 比例尺估算约 $500\text{–}1{,}000\text{ m}$（建议默认 $800\text{ m}$，可配置）。
7. **Prey–Chaser 细节**：两机初始位置偏置、Chaser 采样 Prey 位置作为虚拟航点的频率（如每控制步 5 Hz 或 1 Hz）、追击成功/超冲判定与统计指标。
8. **设备与并行加速策略**：Apple M4 Pro 上 `jsbsim` 单步极快（CPU），PyTorch 小 MLP 在 CPU 上往往比 MPS 通信开销更低，建议默认支持 `auto/cpu/mps` 切换并提供基准测速。

---

## 7. 论文图表复现对照清单

| 论文图号 | 对应场景 | 需复现的核心内容 |
| :--- | :--- | :--- |
| **Fig. 10** | 奖励验证 | 对数障碍（Eq. 39 修正版）与双曲惩罚（Eq. 40）曲线对照 |
| **Fig. 12** | 训练过程 | 回合累积回报 $R_e$ 随 Episode 变化曲线 + 5 回合滑动均值与 $-50$ 收敛线 |
| **Figs. 13–15** | 场景 1 | Agent 原始指令 vs FCS 滤波输出（4 通道）、主舵面偏转（deg）、前/后缘襟翼偏转（deg） |
| **Figs. 16–17** | 场景 1 | 高度 $h/h_c$、欧拉角 $(\phi,\theta,\psi)$、气动角 $(\alpha,\beta)$、速度 $(u,v,w)$、过载 $n_z$、马赫数 $M$、角速率 $(p,q,r)$ |
| **Figs. 19–23** | 场景 2 | 10 航点跟踪的控制指令、舵面、状态量及实际 vs 指令 $(\psi, l, \mu)$ |
| **Figs. 24–25** | 场景 2 | 2D 经纬度地面航迹（含高度色条与 10 航点标注）+ 3D NED 轨迹与姿态可视化 |
| **Fig. 26** | 场景 3 | 阶跃目标+高斯噪声下的高度跟踪、航向跟踪（含 $0^\circ/360^\circ$ 跨越）与主舵面偏转 |
| **Figs. 27–28** | 场景 4 | 双机 Prey–Chaser 分段追逃特写（4 个时间窗）与完整 10 航点地图投影对比 |
