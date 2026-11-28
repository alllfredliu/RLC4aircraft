"""Step commands and measurement-layer perturbations for single-aircraft evaluation."""

import math

import numpy as np

from rlc4aircraft.contracts import Command, ErrorState, wrap_to_pi
from rlc4aircraft.scenarios.base import ScenarioBase, ScenarioConfig
from rlc4aircraft.scenarios.noise import SensorNoiseInjector
from rlc4aircraft.units import m_to_ft

DEFAULT_STEPS = (
    (0.0, 80.0, 500, 350),
    (80.0, 160.0, 2000, 60),
    (160.0, 240.0, 500, 350),
)


class StepScenario(ScenarioBase):
    def __init__(self, steps=DEFAULT_STEPS, *, noise=None, enabled=True, config=None):
        super().__init__(config or ScenarioConfig("scenario3", 240.0))
        self.steps = tuple(steps)
        if not self.steps or self.steps[0][0] != 0 or self.steps[-1][1] < self.config.duration_s:
            raise ValueError("step schedule must cover the rollout")
        for i, (start, end, _, _) in enumerate(self.steps):
            if end <= start or (i and start != self.steps[i - 1][1]):
                raise ValueError("step intervals must increase and be contiguous")
        self.noise = noise if noise is not None else SensorNoiseInjector()
        self.enabled = enabled

    def reset(self, telemetry, rng):
        self.noise.reset()

    def __call__(self, telemetry, step_index):
        # Round sub-nanosecond integration drift at control boundaries.
        time_s = round(telemetry.sim_time_s, 9)
        for _, end, altitude, heading in self.steps:
            if time_s < end:
                break
        return Command(m_to_ft(altitude), math.radians(heading % 360))

    def observe(self, obs, info, env_config):
        if not self.enabled:
            return obs, info
        t = self.noise.apply(info["telemetry"])
        c = info["command"]
        errors = ErrorState(
            c.h_c_ft - t.h_ft,
            c.phi_c_rad - t.phi_rad,
            c.theta_c_rad - t.theta_rad,
            wrap_to_pi(c.psi_c_rad - t.psi_rad),
            c.p_c_rad_s - t.p_rad_s,
            c.q_c_rad_s - t.q_rad_s,
        )
        raw = (
            errors.eps_h_ft,
            errors.eps_phi_rad,
            errors.eps_theta_rad,
            errors.eps_psi_rad,
            errors.eps_p_rad_s,
            errors.eps_q_rad_s,
            t.alpha_rad,
            t.beta_rad,
        )
        cfg = env_config.observation
        scaled = (np.array(raw) - cfg.offset[:8]) * cfg.scale[:8]
        if cfg.clip is not None:
            scaled = np.clip(scaled, -cfg.clip, cfg.clip)
        noisy_obs = obs.copy()
        noisy_obs[:8] = scaled
        return noisy_obs, dict(info, sensor_telemetry=t, errors=errors)

    def metadata(self):
        return {"sensor_noise": self.enabled, "sensor_seed": self.noise.seed}
