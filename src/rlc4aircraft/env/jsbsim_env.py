"""Gymnasium 1.0 closed-loop JSBSim F-16 flight control environment."""

from __future__ import annotations

import math
from dataclasses import fields
from typing import Any, NamedTuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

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
    map_action_physical_to_norm,
    wrap_to_pi,
)
from rlc4aircraft.env.aircraft import F16Aircraft
from rlc4aircraft.observation import ObservationBuilder
from rlc4aircraft.reward import build_reward


class EpisodeOutcome(NamedTuple):
    terminated: bool
    truncated: bool
    termination_reason: str
    reward_adjustment: float


def episode_outcome(
    telemetry: AircraftTelemetry, errors: ErrorState, step_index: int, config: EnvConfig
) -> EpisodeOutcome:
    """Classify a sample after its physics interval, giving safety guards priority."""
    limits = config.termination
    if limits.terminate_on_guard:
        finite = all(math.isfinite(getattr(telemetry, f.name)) for f in fields(AircraftTelemetry))
        if not finite or telemetry.h_ft <= limits.h_min_ft:
            return EpisodeOutcome(True, False, "crash", config.reward.crash_penalty)
        if telemetry.vt_fps < limits.v_min_fps or abs(telemetry.h_ft) > limits.h_max_ft:
            return EpisodeOutcome(True, False, "lost_control", 0.0)

    if step_index >= limits.max_steps:
        if abs(errors.eps_h_ft) > limits.alt_tolerance_ft:
            return EpisodeOutcome(True, False, "time_limit_fail", config.reward.terminal_penalty)
        return EpisodeOutcome(False, True, "time_limit_success", 0.0)
    return EpisodeOutcome(False, False, "", 0.0)


class JSBSimFlightEnv(gym.Env[np.ndarray, np.ndarray]):
    """Single-aircraft 6-DoF JSBSim F-16 environment implementing FlightEnvProtocol."""

    observation_dim: int = OBS_DIM
    action_dim: int = ACTION_DIM

    def __init__(self, config: EnvConfig | None = None) -> None:
        super().__init__()
        self.config: EnvConfig = config or EnvConfig()
        term = self.config.termination
        if (
            not math.isfinite(term.control_dt_s)
            or not math.isfinite(term.physics_dt_s)
            or term.control_dt_s <= 0.0
            or term.physics_dt_s <= 0.0
            or term.substeps <= 0
        ):
            raise ValueError("control_dt_s, physics_dt_s, and substeps must be finite and positive")
        if not math.isclose(term.physics_dt_s * term.substeps, term.control_dt_s, abs_tol=1e-12):
            raise ValueError(
                f"physics_dt_s * substeps ({term.physics_dt_s * term.substeps}) "
                f"must equal control_dt_s ({term.control_dt_s})"
            )

        clip = self.config.observation.clip
        obs_bound = float(clip) if clip is not None else np.inf
        self.observation_space = spaces.Box(
            low=-obs_bound, high=obs_bound, shape=(OBS_DIM,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=ACT_LOW.copy(), high=ACT_HIGH.copy(), shape=(ACTION_DIM,), dtype=np.float32
        )

        self._aircraft = F16Aircraft(self.config)
        self._obs_builder = ObservationBuilder(self.config.observation)
        self._reward_fn = build_reward(self.config.reward)
        self._hook: CommandHookProtocol | None = None
        self._rng: np.random.Generator = np.random.default_rng(self.config.seed)
        self._step_index: int = 0
        self._cumulative_reward: float = 0.0
        self._last_action_phys: np.ndarray = np.array(
            [0.0, 0.0, 0.0, self.config.aircraft.throttle_ic], dtype=np.float64
        )

    def set_command_hook(self, hook: CommandHookProtocol) -> None:
        self._hook = hook

    def _current_command(self, telemetry: AircraftTelemetry) -> Command:
        if self._hook is not None:
            return self._hook(telemetry, self._step_index)
        return self.config.command.as_command()

    def _compute_errors(self, telemetry: AircraftTelemetry, cmd: Command) -> ErrorState:
        # Always wrap heading error to [-pi, pi) for physical reward & ErrorState contract (A5).
        eps_psi = wrap_to_pi(cmd.psi_c_rad - telemetry.psi_rad)
        return ErrorState(
            eps_h_ft=cmd.h_c_ft - telemetry.h_ft,
            eps_phi_rad=cmd.phi_c_rad - telemetry.phi_rad,
            eps_theta_rad=cmd.theta_c_rad - telemetry.theta_rad,
            eps_psi_rad=eps_psi,
            eps_p_rad_s=cmd.p_c_rad_s - telemetry.p_rad_s,
            eps_q_rad_s=cmd.q_c_rad_s - telemetry.q_rad_s,
        )

    @staticmethod
    def _telemetry_is_finite(telemetry: AircraftTelemetry) -> bool:
        return all(math.isfinite(getattr(telemetry, f.name)) for f in fields(AircraftTelemetry))

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._step_index = 0
        self._cumulative_reward = 0.0
        self._last_action_phys = np.array(
            [0.0, 0.0, 0.0, self.config.aircraft.throttle_ic], dtype=np.float64
        )

        telemetry = self._aircraft.reset(self.config.ic, self._rng)
        if self._hook is not None:
            self._hook.reset(telemetry, self._rng)
        cmd = self._current_command(telemetry)
        errors = self._compute_errors(telemetry, cmd)
        obs = self._obs_builder(errors, telemetry, self._last_action_phys)
        info: dict[str, Any] = {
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
        a_phys = self._aircraft.set_actions(action)
        self._last_action_phys = a_phys

        term = self.config.termination
        h_guard = term.h_min_ft if term.terminate_on_guard else None
        run_ok, ran_substeps = self._aircraft.step_substeps(term.substeps, h_min_ft=h_guard)

        self._step_index += 1
        telemetry = self._aircraft.telemetry()
        if not run_ok or not self._telemetry_is_finite(telemetry):
            # Guard against NaN/Inf telemetry or failed integration polluting replay/Bellman (P1-01, P1-02).
            fallback_cmd = self.config.command.as_command()
            fallback_errors = ErrorState(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            reward = float(self.config.reward.crash_penalty)
            self._cumulative_reward += reward
            obs = np.zeros(OBS_DIM, dtype=np.float32)
            info = {
                "termination_reason": "crash",
                "telemetry": telemetry,
                "errors": fallback_errors,
                "command": fallback_cmd,
                "action_norm": map_action_physical_to_norm(a_phys),
                "step_index": self._step_index,
                "integration_ok": run_ok,
                "ran_substeps": ran_substeps,
            }
            return obs, reward, True, False, info

        cmd = self._current_command(telemetry)
        errors = self._compute_errors(telemetry, cmd)

        step_reward = float(self._reward_fn(errors))
        outcome = episode_outcome(telemetry, errors, self._step_index, self.config)
        if (
            self.config.reward.terminal_penalty_mode == "clamp_return"
            and outcome.termination_reason == "time_limit_fail"
        ):
            reward = float(self.config.reward.terminal_penalty - self._cumulative_reward)
        else:
            reward = float(step_reward + outcome.reward_adjustment)
        self._cumulative_reward += reward

        obs = self._obs_builder(errors, telemetry, a_phys)
        info = {
            "termination_reason": outcome.termination_reason,
            "telemetry": telemetry,
            "errors": errors,
            "command": cmd,
            "action_norm": map_action_physical_to_norm(a_phys),
            "step_index": self._step_index,
            "integration_ok": run_ok,
            "ran_substeps": ran_substeps,
        }
        return obs, reward, outcome.terminated, outcome.truncated, info

    def close(self) -> None:
        self._aircraft.close()
