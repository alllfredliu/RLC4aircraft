"""Dual-aircraft leader-follower (Prey-Chaser) scenario (SPEC Sect. 4.2.4, DESIGN_PLAN 2.6.3)."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from dataclasses import asdict, astuple, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from rlc4aircraft.contracts import (
    ACT_HIGH,
    ACT_LOW,
    AircraftTelemetry,
    Command,
    CommandHookProtocol,
    DeterministicPolicyProtocol,
    EnvConfig,
    FlightEnvProtocol,
    InitialConditionConfig,
    ScenarioResult,
    Waypoint,
)
from rlc4aircraft.geodesy import destination_point, initial_bearing_rad, lla_to_ned, offset_point
from rlc4aircraft.scenarios.base import ScenarioConfig, save_result
from rlc4aircraft.scenarios.waypoints import WaypointGenerator, WaypointScenario
from rlc4aircraft.units import DEG_PER_RAD, M_PER_FT, RAD_PER_DEG, ft_to_m, m_to_ft


@dataclass(frozen=True)
class ChaserConfig:
    offset_n_m: float = -6000.0
    offset_e_m: float = -800.0
    offset_h_m: float = -300.0
    target_update_hz: float = 5.0
    lead_time_s: float = 0.0


@dataclass(frozen=True)
class EngagementMetricsConfig:
    cone_range_m: float = 1000.0
    cone_half_angle_deg: float = 20.0
    overshoot_window_s: float = 30.0
    overshoot_gain_m: float = 2000.0


@dataclass(frozen=True)
class PreyChaserResult:
    prey: ScenarioResult
    chaser: ScenarioResult
    metrics: dict[str, Any]


def build_chaser_ic(prey_ic: InitialConditionConfig, chaser_cfg: ChaserConfig) -> InitialConditionConfig:
    """Compute Chaser initial condition relative to Prey in local NED coordinates."""
    lat_c, lon_c = offset_point(
        prey_ic.lat_deg, prey_ic.lon_deg, chaser_cfg.offset_n_m, chaser_cfg.offset_e_m
    )
    h_c_ft = prey_ic.h_ft + m_to_ft(chaser_cfg.offset_h_m)
    return replace(
        prey_ic,
        lat_deg=lat_c,
        lon_deg=lon_c,
        h_ft=h_c_ft,
        randomize_psi=False,
        psi_rad=prey_ic.psi_rad if prey_ic.psi_rad is not None else 0.0,
    )


class ChaserHook(CommandHookProtocol):
    """Virtual-waypoint command hook tracking a moving leader (Prey) aircraft."""

    def __init__(
        self,
        *,
        control_dt_s: float = 0.2,
        target_update_hz: float = 5.0,
        lead_time_s: float = 0.0,
        compat_printed: bool = False,
    ) -> None:
        if target_update_hz <= 0:
            raise ValueError("target_update_hz must be positive")
        self.control_dt_s = control_dt_s
        self.target_update_hz = target_update_hz
        self.update_stride = max(1, round(1.0 / (target_update_hz * control_dt_s)))
        self.lead_time_s = lead_time_s
        self.compat_printed = compat_printed
        self._target_lat_deg: float = 0.0
        self._target_lon_deg: float = 0.0
        self._target_h_ft: float = 27_000.0
        self._initialized: bool = False

    def update_target(self, prey: AircraftTelemetry, step_index: int = 0) -> None:
        if self._initialized and (step_index % self.update_stride != 0):
            return
        lat, lon, h_ft = prey.lat_deg, prey.lon_deg, prey.h_ft
        if self.lead_time_s > 0.0:
            horiz_dist_m = prey.vt_fps * M_PER_FT * math.cos(prey.gamma_rad) * self.lead_time_s
            lat, lon = destination_point(lat, lon, prey.psi_rad * DEG_PER_RAD, horiz_dist_m)
            h_ft = h_ft + prey.vt_fps * math.sin(prey.gamma_rad) * self.lead_time_s
        self._target_lat_deg = lat
        self._target_lon_deg = lon
        self._target_h_ft = h_ft
        self._initialized = True

    def reset(self, telemetry: AircraftTelemetry, rng: np.random.Generator) -> None:
        del rng
        if not self._initialized:
            self._target_lat_deg = telemetry.lat_deg
            self._target_lon_deg = telemetry.lon_deg
            self._target_h_ft = telemetry.h_ft

    def __call__(self, telemetry: AircraftTelemetry, step_index: int) -> Command:
        del step_index
        bearing = initial_bearing_rad(
            telemetry.lat_deg,
            telemetry.lon_deg,
            self._target_lat_deg,
            self._target_lon_deg,
            compat_printed=self.compat_printed,
        )
        return Command(h_c_ft=self._target_h_ft, psi_c_rad=bearing, waypoint_index=-1)


def compute_engagement_metrics(
    prey_telemetry: Sequence[AircraftTelemetry],
    chaser_telemetry: Sequence[AircraftTelemetry],
    *,
    control_dt_s: float = 0.2,
    cone_range_m: float = 1000.0,
    cone_half_angle_deg: float = 20.0,
    overshoot_window_s: float = 30.0,
    overshoot_gain_m: float = 2000.0,
) -> dict[str, Any]:
    """Compute continuous 3D tracking & overshoot statistics between Prey and Chaser."""
    if len(prey_telemetry) != len(chaser_telemetry):
        raise ValueError("prey_telemetry and chaser_telemetry must have equal length")
    n = len(prey_telemetry)
    if n == 0:
        raise ValueError("telemetry sequences must be non-empty")

    ranges = np.empty(n, dtype=np.float64)
    in_cone = np.zeros(n, dtype=bool)
    cone_cos = math.cos(cone_half_angle_deg * RAD_PER_DEG)

    for i, (prey, chaser) in enumerate(zip(prey_telemetry, chaser_telemetry, strict=True)):
        dn, de, dd = lla_to_ned(
            prey.lat_deg,
            prey.lon_deg,
            ft_to_m(prey.h_ft),
            chaser.lat_deg,
            chaser.lon_deg,
            ft_to_m(chaser.h_ft),
        )
        dist = math.sqrt(dn * dn + de * de + dd * dd)
        ranges[i] = dist
        if dist < cone_range_m:
            if dist <= 1e-6:
                in_cone[i] = True
            else:
                fwd_n = math.cos(chaser.theta_rad) * math.cos(chaser.psi_rad)
                fwd_e = math.cos(chaser.theta_rad) * math.sin(chaser.psi_rad)
                fwd_d = -math.sin(chaser.theta_rad)
                cos_angle = (dn * fwd_n + de * fwd_e + dd * fwd_d) / dist
                in_cone[i] = cos_angle >= cone_cos

    # Count local minima followed within overshoot_window_s by a range increase > overshoot_gain_m.
    window_steps = max(1, round(overshoot_window_s / control_dt_s))
    overshoot_count = 0
    i = 1
    while i < n - 1:
        if ranges[i] <= ranges[i - 1] and ranges[i] < ranges[i + 1]:
            end = min(n, i + 1 + window_steps)
            if float(np.max(ranges[i + 1 : end]) - ranges[i]) > overshoot_gain_m:
                overshoot_count += 1
                i = end
                continue
        i += 1

    return {
        "range_m": ranges.tolist(),
        "min_range_m": float(np.min(ranges)),
        "mean_range_m": float(np.mean(ranges)),
        "range_p95_m": float(np.percentile(ranges, 95)),
        "time_in_cone_s": float(np.sum(in_cone) * control_dt_s),
        "overshoot_count": int(overshoot_count),
    }


class PreyChaserScenario:
    """Dual-aircraft synchronous rollout sharing one frozen deterministic policy object."""

    def __init__(
        self,
        waypoints: Sequence[Waypoint] | None = None,
        *,
        switch_radius_m: float = 800.0,
        prey_psi0_deg: float = 0.0,
        chaser_cfg: ChaserConfig | None = None,
        metrics_cfg: EngagementMetricsConfig | None = None,
        config: ScenarioConfig | None = None,
    ) -> None:
        self.config = config or ScenarioConfig("scenario4", 255.0)
        self.waypoints = tuple(waypoints) if waypoints is not None else WaypointGenerator.fixed()
        self.switch_radius_m = switch_radius_m
        self.prey_psi0_deg = prey_psi0_deg
        self.chaser_cfg = chaser_cfg or ChaserConfig()
        self.metrics_cfg = metrics_cfg or EngagementMetricsConfig()

    def build_configs(self, base_env_cfg: EnvConfig) -> tuple[EnvConfig, EnvConfig]:
        dt = base_env_cfg.termination.control_dt_s
        max_steps = math.ceil(self.config.duration_s / dt)
        term = replace(base_env_cfg.termination, max_steps=max_steps)
        prey_ic = replace(
            base_env_cfg.ic,
            randomize_psi=False,
            psi_rad=self.prey_psi0_deg * RAD_PER_DEG,
        )
        chaser_ic = build_chaser_ic(prey_ic, self.chaser_cfg)
        return (
            replace(base_env_cfg, ic=prey_ic, termination=term),
            replace(base_env_cfg, ic=chaser_ic, termination=term),
        )

    def run(
        self,
        env_factory: Callable[[EnvConfig], FlightEnvProtocol],
        base_env_cfg: EnvConfig,
        policy: DeterministicPolicyProtocol,
        *,
        seed: int = 0,
        max_steps: int | None = None,
        out: str | Path | None = None,
    ) -> PreyChaserResult:
        prey_cfg, chaser_cfg = self.build_configs(base_env_cfg)
        dt = prey_cfg.termination.control_dt_s
        limit = math.ceil(self.config.duration_s / dt)
        if max_steps is not None:
            limit = min(limit, max_steps)

        prey_env = env_factory(prey_cfg)
        chaser_env = env_factory(chaser_cfg)
        if prey_env is chaser_env:
            raise ValueError("Prey and Chaser MUST use two distinct environment instances")

        prey_policy = policy
        chaser_policy = policy

        prey_hook = WaypointScenario(
            self.waypoints,
            switch_radius_m=self.switch_radius_m,
            config=ScenarioConfig("scenario4_prey", self.config.duration_s),
        )
        chaser_hook = ChaserHook(
            control_dt_s=dt,
            target_update_hz=self.chaser_cfg.target_update_hz,
            lead_time_s=self.chaser_cfg.lead_time_s,
        )

        try:
            prey_env.set_command_hook(prey_hook)
            chaser_env.set_command_hook(chaser_hook)

            prey_obs, prey_info = prey_env.reset(seed=seed)
            chaser_hook.update_target(prey_info["telemetry"], step_index=0)
            chaser_obs, _ = chaser_env.reset(seed=seed + 1)

            prey_infos, prey_actions, prey_rewards = [], [], []
            chaser_infos, chaser_actions, chaser_rewards = [], [], []

            for step_idx in range(1, limit + 1):
                p_act = np.clip(np.asarray(prey_policy.act_physical(prey_obs), dtype=float), ACT_LOW, ACT_HIGH)
                c_act = np.clip(np.asarray(chaser_policy.act_physical(chaser_obs), dtype=float), ACT_LOW, ACT_HIGH)

                prey_obs, p_rew, p_term, p_trunc, p_info = prey_env.step(p_act)
                chaser_hook.update_target(p_info["telemetry"], step_index=step_idx)
                chaser_obs, c_rew, c_term, c_trunc, c_info = chaser_env.step(c_act)

                prey_infos.append(dict(p_info, terminated=p_term, truncated=p_trunc))
                prey_actions.append(p_act)
                prey_rewards.append(float(p_rew))

                chaser_infos.append(dict(c_info, terminated=c_term, truncated=c_trunc))
                chaser_actions.append(c_act)
                chaser_rewards.append(float(c_rew))

                if p_term or p_trunc or c_term or c_trunc or prey_hook.completed:
                    break
        finally:
            prey_env.close()
            chaser_env.close()

        prey_tel = [i["telemetry"] for i in prey_infos]
        chaser_tel = [i["telemetry"] for i in chaser_infos]

        metrics = compute_engagement_metrics(
            prey_tel,
            chaser_tel,
            control_dt_s=dt,
            cone_range_m=self.metrics_cfg.cone_range_m,
            cone_half_angle_deg=self.metrics_cfg.cone_half_angle_deg,
            overshoot_window_s=self.metrics_cfg.overshoot_window_s,
            overshoot_gain_m=self.metrics_cfg.overshoot_gain_m,
        )
        shared_meta = {
            "seed": seed,
            "control_dt_s": dt,
            "waypoints": [astuple(w) for w in self.waypoints],
            "chaser": asdict(self.chaser_cfg),
            "same_policy_id": id(prey_policy) == id(chaser_policy),
            "metrics_summary": {k: v for k, v in metrics.items() if k != "range_m"},
        }

        prey_result = ScenarioResult(
            name="scenario4_prey",
            sim_time_s=np.array([t.sim_time_s for t in prey_tel]),
            telemetry=prey_tel,
            actions=np.stack(prey_actions),
            actions_norm=np.stack([i["action_norm"] for i in prey_infos]),
            commands=[i["command"] for i in prey_infos],
            rewards=np.asarray(prey_rewards),
            infos=prey_infos,
            meta=shared_meta,
        )
        chaser_result = ScenarioResult(
            name="scenario4_chaser",
            sim_time_s=np.array([t.sim_time_s for t in chaser_tel]),
            telemetry=chaser_tel,
            actions=np.stack(chaser_actions),
            actions_norm=np.stack([i["action_norm"] for i in chaser_infos]),
            commands=[i["command"] for i in chaser_infos],
            rewards=np.asarray(chaser_rewards),
            infos=chaser_infos,
            meta=shared_meta,
        )

        result = PreyChaserResult(prey=prey_result, chaser=chaser_result, metrics=metrics)
        if out is not None:
            out_dir = Path(out)
            out_dir.mkdir(parents=True, exist_ok=True)
            save_result(prey_result, out_dir / "prey")
            save_result(chaser_result, out_dir / "chaser")
            np.savez_compressed(
                out_dir / "engagement.npz",
                sim_time_s=prey_result.sim_time_s,
                range_m=np.asarray(metrics["range_m"], dtype=np.float64),
            )
            top_summary = {
                "name": self.config.name,
                "steps": len(prey_infos),
                "prey_return": float(prey_result.rewards.sum()),
                "chaser_return": float(chaser_result.rewards.sum()),
                "metrics": {k: v for k, v in metrics.items() if k != "range_m"},
                "meta": shared_meta,
            }
            (out_dir / "result.json").write_text(
                json.dumps(top_summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
        return result
