"""Frozen cross-module contracts for RLC4Aircraft (DESIGN_PLAN.md Section 3.2).

Three parallel Stage-3 Codex workers read this module and MUST NOT modify it.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np

# =============================================================================
# 1. Dimension constants and index orders  (SPEC Eq. 20, 41, 43)
# =============================================================================

OBS_DIM: int = 13
ACTION_DIM: int = 4
REWARD_DIM: int = 6

# --- Observation vector chi, Eq. (43). ORDER IS CONTRACTUAL. DO NOT REORDER. ---
OBS_NAMES: tuple[str, ...] = (
    "eps_h",
    "eps_phi",
    "eps_theta",
    "eps_psi",
    "eps_p",
    "eps_q",
    "alpha",
    "beta",
    "delta_T",
    "delta_a",
    "delta_e",
    "delta_r",
    "delta_f",
)
OBS_UNITS: tuple[str, ...] = (
    "ft",
    "rad",
    "rad",
    "rad",
    "rad/s",
    "rad/s",
    "rad",
    "rad",
    "norm",
    "norm",
    "norm",
    "norm",
    "norm",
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
    1.0 / 2000.0,  # eps_h   [ft]
    1.0 / math.pi,
    1.0 / math.pi,
    1.0 / math.pi,  # eps_phi, eps_theta, eps_psi [rad]
    1.0,
    1.0,  # eps_p, eps_q [rad/s]  (1/1.0)
    1.0 / 0.5,
    1.0 / 0.5,  # alpha, beta [rad]
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,  # delta_T, delta_a, delta_e, delta_r, delta_f [norm]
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
    h_ft: float  # position/h-sl-ft
    lat_deg: float  # position/lat-geod-deg   (GEODETIC -- see F4)
    lon_deg: float  # position/long-gc-deg
    phi_rad: float  # attitude/phi-rad
    theta_rad: float  # attitude/theta-rad
    psi_rad: float  # attitude/psi-rad  in [0, 2*pi)
    p_rad_s: float  # velocities/p-rad_sec
    q_rad_s: float  # velocities/q-rad_sec
    r_rad_s: float  # velocities/r-rad_sec
    u_fps: float
    v_fps: float
    w_fps: float
    alpha_rad: float  # aero/alpha-rad
    beta_rad: float  # aero/beta-rad
    mach: float
    vc_kts: float
    nz_g: float  # -accelerations/n-pilot-z-norm (+1g level, upward positive)
    gamma_rad: float  # flight-path/gamma-rad
    throttle_pos_norm: float  # fcs/throttle-pos-norm  in [0, 2], >1 => afterburner
    aileron_pos_rad: float  # fcs/aileron-pos-rad
    elevator_pos_rad: float  # fcs/elevator-pos-rad
    rudder_pos_rad: float  # fcs/rudder-pos-rad
    lef_pos_norm: float  # fcs/lef-pos-norm  in [0, 1]
    tef_pos_norm: float  # fcs/tef-pos-norm  in [0, 1]
    speedbrake_pos_rad: float  # fcs/speedbrake-pos-rad
    x_ft: float = 0.0  # NED north (optional, filled when needed)
    y_ft: float = 0.0  # NED east
    z_ft: float = 0.0  # NED down (= -h)

    @property
    def vt_fps(self) -> float:
        return math.sqrt(self.u_fps**2 + self.v_fps**2 + self.w_fps**2)


@dataclass(frozen=True, slots=True)
class Command:
    """Reference/target the agent is asked to track (already wrapped where needed)."""

    h_c_ft: float
    psi_c_rad: float  # MUST be in [0, 2*pi)
    phi_c_rad: float = 0.0
    theta_c_rad: float = 0.0
    p_c_rad_s: float = 0.0
    q_c_rad_s: float = 0.0
    waypoint_index: int = -1  # -1 if not a waypoint mission


@dataclass(frozen=True, slots=True)
class ErrorState:
    """Six error signals (SPEC Eq. 42). RAW PHYSICAL UNITS ONLY.

    This is the single object fed to reward (raw) and to observation building
    (scaled). Reward code MUST NOT receive a scaled copy.
    """

    eps_h_ft: float
    eps_phi_rad: float
    eps_theta_rad: float
    eps_psi_rad: float  # ALREADY wrapped to [-pi, pi)
    eps_p_rad_s: float
    eps_q_rad_s: float

    def as_reward_vector(self) -> np.ndarray:
        """Order per SPEC Eq. (41) == REWARD_ORDER. NOTE: differs from obs order."""
        return np.array(
            (
                self.eps_h_ft,
                self.eps_p_rad_s,
                self.eps_q_rad_s,
                self.eps_phi_rad,
                self.eps_theta_rad,
                self.eps_psi_rad,
            ),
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
    lam: float = 1.0  # slope coefficient (lambda in Eq. 40)
    tau: float = 0.0  # Eq. 40 smoothing; 0 per Table 3
    r_min: float = -5.0  # log_barrier only (Fig. 10 left)
    c: float = 1.0  # log_barrier only (Fig. 10 left)


@dataclass(frozen=True)
class RewardConfig:
    channels: Mapping[str, RewardChannelConfig] = field(default_factory=dict)
    terminal_penalty: float = -1000.0
    crash_penalty: float = -1000.0
    terminal_penalty_mode: Literal["additive", "clamp_return"] = "additive"
    positive_clip_eps: float = 0.0  # force r <= 0, see F5


@dataclass(frozen=True)
class ObservationConfig:
    scale: tuple[float, ...] = DEFAULT_OBS_SCALE
    offset: tuple[float, ...] = (0.0,) * OBS_DIM
    clip: float | None = DEFAULT_OBS_CLIP
    flap_channel: Literal["lef", "tef", "both"] = "lef"  # see 2.5.2
    wrap_heading: bool = True


@dataclass(frozen=True)
class TerminationConfig:
    max_steps: int = 150
    control_dt_s: float = 0.2
    physics_dt_s: float = 1.0 / 120.0
    substeps: int = 24
    alt_tolerance_ft: float = 2000.0  # |eps_h| threshold at t_T
    h_min_ft: float = 50.0
    h_max_ft: float = 60_000.0
    v_min_fps: float = 50.0
    terminate_on_guard: bool = True


@dataclass(frozen=True)
class NoiseConfig:
    kind: Literal["ou", "gaussian"] = "ou"
    sigma0: float = 0.2
    sigma_min: float = 0.02
    decay: float = 1e-5  # multiplicative, per env step
    theta: float = 0.15  # OU only
    mu: float = 0.0  # OU only
    dt: float = 0.2  # OU only, == control_dt
    seed: int | None = None


@dataclass(frozen=True)
class NetworkConfig:
    actor_hidden: tuple[int, ...] = (400, 300)
    critic_hidden: tuple[int, ...] = (400, 300)
    activation: Literal["relu", "tanh", "elu"] = "relu"
    out_init_bound: float = 3e-3
    out_squash: float = 1e-6  # shrink tanh output away from +-1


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
    reward_scale: float = 1.0
    actor_update_delay: int = 1
    target_noise_std: float = 0.0
    target_noise_clip: float = 0.0
    twin_critic: bool = False
    eval_interval: int = 0


@dataclass(frozen=True)
class AircraftConfig:
    model: str = "f16"
    root_dir: str | None = None  # None => jsbsim.get_default_root_dir()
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
    psi_rad: float | None = None  # None => uniform random [0, 2*pi)
    randomize_psi: bool = True
    h_range_ft: tuple[float, float] | None = None  # optional uniform [low, high] altitude sampling
    u_range_fps: tuple[float, float] | None = None  # optional uniform [low, high] speed sampling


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

    def as_command(self) -> Command:
        return Command(
            h_c_ft=self.h_c_ft,
            psi_c_rad=self.psi_c_rad,
            phi_c_rad=self.phi_c_rad,
            theta_c_rad=self.theta_c_rad,
            p_c_rad_s=self.p_c_rad_s,
            q_c_rad_s=self.q_c_rad_s,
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
    sim_time_s: np.ndarray  # (N,)
    telemetry: Sequence[AircraftTelemetry]  # length N
    actions: np.ndarray  # (N, 4) physical actions actually sent
    actions_norm: np.ndarray  # (N, 4) tanh-space actions
    commands: Sequence[Command]
    rewards: np.ndarray  # (N,)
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

    observation_dim: int  # == 13
    action_dim: int  # == 4
    config: EnvConfig

    def reset(self, *, seed: int | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        """Returns (obs[13] float32 scaled, info dict)."""

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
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

    def set_command_hook(self, hook: CommandHookProtocol) -> None:
        """Install the per-step reference generator (scenarios / trainer)."""

    def close(self) -> None: ...


@runtime_checkable
class CommandHookProtocol(Protocol):
    """Scenarios supply the reference each step. Codex-3 implements these."""

    def reset(self, telemetry: AircraftTelemetry, rng: np.random.Generator) -> None: ...

    def __call__(self, telemetry: AircraftTelemetry, step_index: int) -> Command: ...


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

    def sample(self) -> np.ndarray:  # (4,) to ADD to a_norm
        ...

    def decay(self) -> None: ...

    @property
    def sigma(self) -> float: ...


@runtime_checkable
class RewardProtocol(Protocol):
    def __call__(self, errors: ErrorState) -> float: ...  # RAW units, <= 0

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
    out[0] = a[0]  # delta_a
    out[1] = a[1]  # delta_e
    out[2] = a[2]  # delta_r
    out[3] = 0.5 * (a[3] + 1.0)  # delta_T  in [0, 1]
    return np.clip(out, ACT_LOW, ACT_HIGH)


def map_action_physical_to_norm(a_phys: np.ndarray) -> np.ndarray:
    """Inverse of the above. Used to store a_norm in the replay buffer."""
    a = np.asarray(a_phys, np.float64)
    out = np.empty(4, np.float64)
    out[0], out[1], out[2] = a[0], a[1], a[2]
    out[3] = 2.0 * a[3] - 1.0
    return np.clip(out, -1.0, 1.0)
