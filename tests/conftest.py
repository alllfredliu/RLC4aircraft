"""Shared pytest fixtures, --runslow marker gating, and FakeFlightEnv mock."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from rlc4aircraft.contracts import (
    ACT_HIGH,
    ACT_LOW,
    ACTION_DIM,
    OBS_DIM,
    AircraftTelemetry,
    Command,
    CommandHookProtocol,
    EnvConfig,
    ErrorState,
    FlightEnvProtocol,
    map_action_physical_to_norm,
    wrap_to_2pi,
    wrap_to_pi,
)
from rlc4aircraft.units import DEG_PER_RAD, EARTH_RADIUS_M, M_PER_FT, RAD_PER_DEG


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--runslow",
        action="store_true",
        default=False,
        help="run tests marked as jsbsim or slow",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if config.getoption("--runslow"):
        return
    skip_marker = pytest.mark.skip(reason="need --runslow option to run jsbsim/slow tests")
    for item in items:
        if "jsbsim" in item.keywords or "slow" in item.keywords:
            item.add_marker(skip_marker)


class FakeFlightEnv:
    """Lightweight deterministic mock implementing FlightEnvProtocol without JSBSim.

    Used by Codex-2 (DDPG/trainer tests) and Codex-3 (scenario/guidance tests) so
    all three Stage-3 workers can run unit tests independently in parallel.
    """

    observation_dim: int = OBS_DIM
    action_dim: int = ACTION_DIM

    def __init__(
        self,
        config: EnvConfig | None = None,
        *,
        max_steps: int | None = None,
        step_reward: float | None = None,
        constant_velocity_fps: float = 750.0,
    ) -> None:
        self.config: EnvConfig = config or EnvConfig()
        self._max_steps: int = (
            max_steps if max_steps is not None else self.config.termination.max_steps
        )
        self._step_reward: float | None = step_reward
        self._vt_fps: float = constant_velocity_fps
        self._hook: CommandHookProtocol | None = None
        self._rng: np.random.Generator = np.random.default_rng(0)
        self._step_index: int = 0
        self._sim_time_s: float = 0.0
        self._h_ft: float = self.config.ic.h_ft
        self._lat_deg: float = self.config.ic.lat_deg
        self._lon_deg: float = self.config.ic.lon_deg
        self._phi_rad: float = self.config.ic.phi_rad
        self._theta_rad: float = self.config.ic.theta_rad
        self._psi_rad: float = 0.0
        self._p_rad_s: float = 0.0
        self._q_rad_s: float = 0.0
        self._r_rad_s: float = 0.0
        self._last_action_phys: np.ndarray = np.array([0.0, 0.0, 0.0, 0.5], dtype=np.float64)
        self._closed: bool = False

    def set_command_hook(self, hook: CommandHookProtocol) -> None:
        self._hook = hook

    def _current_telemetry(self) -> AircraftTelemetry:
        return AircraftTelemetry(
            sim_time_s=self._sim_time_s,
            h_ft=self._h_ft,
            lat_deg=self._lat_deg,
            lon_deg=self._lon_deg,
            phi_rad=self._phi_rad,
            theta_rad=self._theta_rad,
            psi_rad=wrap_to_2pi(self._psi_rad),
            p_rad_s=self._p_rad_s,
            q_rad_s=self._q_rad_s,
            r_rad_s=self._r_rad_s,
            u_fps=self._vt_fps,
            v_fps=0.0,
            w_fps=0.0,
            alpha_rad=0.02,
            beta_rad=0.0,
            mach=0.75,
            vc_kts=280.0,
            nz_g=1.0,
            gamma_rad=0.0,
            throttle_pos_norm=float(2.0 * self._last_action_phys[3]),
            aileron_pos_rad=float(0.375 * self._last_action_phys[0]),
            elevator_pos_rad=float(0.436 * self._last_action_phys[1]),
            rudder_pos_rad=float(0.524 * self._last_action_phys[2]),
            lef_pos_norm=0.0,
            tef_pos_norm=0.0,
            speedbrake_pos_rad=0.0,
        )

    def _current_command(self, telemetry: AircraftTelemetry) -> Command:
        if self._hook is not None:
            return self._hook(telemetry, self._step_index)
        return self.config.command.as_command()

    def _compute_errors(self, telemetry: AircraftTelemetry, cmd: Command) -> ErrorState:
        return ErrorState(
            eps_h_ft=cmd.h_c_ft - telemetry.h_ft,
            eps_phi_rad=cmd.phi_c_rad - telemetry.phi_rad,
            eps_theta_rad=cmd.theta_c_rad - telemetry.theta_rad,
            eps_psi_rad=wrap_to_pi(cmd.psi_c_rad - telemetry.psi_rad),
            eps_p_rad_s=cmd.p_c_rad_s - telemetry.p_rad_s,
            eps_q_rad_s=cmd.q_c_rad_s - telemetry.q_rad_s,
        )

    def _build_obs(self, errors: ErrorState, telemetry: AircraftTelemetry) -> np.ndarray:
        raw = np.array(
            [
                errors.eps_h_ft,
                errors.eps_phi_rad,
                errors.eps_theta_rad,
                errors.eps_psi_rad,
                errors.eps_p_rad_s,
                errors.eps_q_rad_s,
                telemetry.alpha_rad,
                telemetry.beta_rad,
                float(self._last_action_phys[3]),
                float(self._last_action_phys[0]),
                float(self._last_action_phys[1]),
                float(self._last_action_phys[2]),
                telemetry.lef_pos_norm,
            ],
            dtype=np.float64,
        )
        scale = np.asarray(self.config.observation.scale, dtype=np.float64)
        offset = np.asarray(self.config.observation.offset, dtype=np.float64)
        obs = (raw - offset) * scale
        if self.config.observation.clip is not None:
            obs = np.clip(obs, -self.config.observation.clip, self.config.observation.clip)
        return obs.astype(np.float32)

    def reset(self, *, seed: int | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        self._rng = np.random.default_rng(seed if seed is not None else self.config.seed)
        self._step_index = 0
        self._sim_time_s = 0.0
        self._h_ft = float(self.config.ic.h_ft)
        self._lat_deg = float(self.config.ic.lat_deg)
        self._lon_deg = float(self.config.ic.lon_deg)
        self._phi_rad = float(self.config.ic.phi_rad)
        self._theta_rad = float(self.config.ic.theta_rad)
        if self.config.ic.psi_rad is not None and not self.config.ic.randomize_psi:
            self._psi_rad = wrap_to_2pi(float(self.config.ic.psi_rad))
        else:
            self._psi_rad = float(self._rng.uniform(0.0, 2.0 * math.pi))
        self._p_rad_s = 0.0
        self._q_rad_s = 0.0
        self._r_rad_s = 0.0
        self._last_action_phys = np.array(
            [0.0, 0.0, 0.0, self.config.aircraft.throttle_ic], dtype=np.float64
        )

        telemetry = self._current_telemetry()
        if self._hook is not None:
            self._hook.reset(telemetry, self._rng)
        cmd = self._current_command(telemetry)
        errors = self._compute_errors(telemetry, cmd)
        obs = self._build_obs(errors, telemetry)
        info = {
            "termination_reason": "",
            "telemetry": telemetry,
            "errors": errors,
            "command": cmd,
            "action_norm": map_action_physical_to_norm(self._last_action_phys),
            "step_index": self._step_index,
        }
        return obs, info

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        a_phys = np.clip(np.asarray(action, dtype=np.float64), ACT_LOW, ACT_HIGH)
        self._last_action_phys = a_phys
        dt = float(self.config.termination.control_dt_s)

        # Simple smooth kinematic evolution for mock testing
        self._p_rad_s = 0.5 * float(a_phys[0])
        self._q_rad_s = 0.5 * float(a_phys[1])
        self._r_rad_s = 0.2 * float(a_phys[2])
        self._phi_rad = float(np.clip(self._phi_rad + self._p_rad_s * dt, -1.0, 1.0))
        self._theta_rad = float(np.clip(self._theta_rad + self._q_rad_s * dt, -0.5, 0.5))
        self._psi_rad = wrap_to_2pi(self._psi_rad + (0.3 * self._phi_rad + self._r_rad_s) * dt)
        self._h_ft += self._vt_fps * math.sin(self._theta_rad) * dt

        dist_m = self._vt_fps * M_PER_FT * dt
        lat_rad = self._lat_deg * RAD_PER_DEG
        dlat_deg = (dist_m * math.cos(self._psi_rad) / EARTH_RADIUS_M) * DEG_PER_RAD
        dlon_deg = (
            dist_m * math.sin(self._psi_rad) / (EARTH_RADIUS_M * max(math.cos(lat_rad), 1e-6))
        ) * DEG_PER_RAD
        self._lat_deg += dlat_deg
        self._lon_deg += dlon_deg

        self._step_index += 1
        self._sim_time_s += dt

        telemetry = self._current_telemetry()
        cmd = self._current_command(telemetry)
        errors = self._compute_errors(telemetry, cmd)

        if self._step_reward is not None:
            reward = float(self._step_reward)
        else:
            reward = -float(
                abs(errors.eps_h_ft) / 2000.0
                + abs(errors.eps_psi_rad)
                + abs(errors.eps_phi_rad)
                + abs(errors.eps_theta_rad)
            )

        terminated = False
        truncated = False
        reason = ""
        if self.config.termination.terminate_on_guard and telemetry.h_ft <= self.config.termination.h_min_ft:
            terminated = True
            reason = "crash"
            reward += self.config.reward.crash_penalty
        elif self._step_index >= self._max_steps:
            if abs(errors.eps_h_ft) > self.config.termination.alt_tolerance_ft:
                terminated = True
                reason = "time_limit_fail"
                reward += self.config.reward.terminal_penalty
            else:
                truncated = True
                reason = "time_limit_success"

        obs = self._build_obs(errors, telemetry)
        info = {
            "termination_reason": reason,
            "telemetry": telemetry,
            "errors": errors,
            "command": cmd,
            "action_norm": map_action_physical_to_norm(a_phys),
            "step_index": self._step_index,
        }
        return obs, reward, terminated, truncated, info

    def close(self) -> None:
        self._closed = True


assert isinstance(FakeFlightEnv(), FlightEnvProtocol)


@pytest.fixture
def fake_env() -> FakeFlightEnv:
    return FakeFlightEnv()
