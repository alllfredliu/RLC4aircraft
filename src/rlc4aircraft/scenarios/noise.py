"""Table 6 measurement noise. All draws are in metres, radians, or radians/s."""

from dataclasses import replace
from typing import ClassVar

import numpy as np

from rlc4aircraft.contracts import wrap_to_2pi
from rlc4aircraft.units import m_to_ft


class SensorNoiseInjector:
    channels: ClassVar[dict[str, str]] = {
        "p": "p_rad_s",
        "q": "q_rad_s",
        "r": "r_rad_s",
        "h_m": "h_ft",
        "psi": "psi_rad",
        "theta": "theta_rad",
        "phi": "phi_rad",
        "alpha": "alpha_rad",
        "beta": "beta_rad",
    }

    def __init__(self, seed=12345, variances=None):
        self.seed = seed
        variance = {k: 1.0 if k == "h_m" else 0.01 for k in self.channels}
        variance.update(variances or {})
        if variance.keys() != self.channels.keys() or any(
            not np.isfinite(v) or v < 0 for v in variance.values()
        ):
            raise ValueError("invalid sensor noise variances")
        self.sigma = np.sqrt([variance[k] for k in self.channels])
        self.reset()

    def reset(self):
        self.streams = [np.random.default_rng(self.seed + i) for i in range(len(self.channels))]

    def apply(self, telemetry):
        noisy = {}
        for (key, field), rng, sigma in zip(self.channels.items(), self.streams, self.sigma, strict=True):
            delta = rng.normal(0.0, sigma)
            if key == "h_m":
                delta = m_to_ft(delta)
            value = getattr(telemetry, field) + delta
            noisy[field] = wrap_to_2pi(value) if key == "psi" else value
        return replace(telemetry, **noisy)
