"""Exploration processes sampled in normalized action space."""

import math

import numpy as np

from rlc4aircraft.contracts import ACTION_DIM, NoiseConfig


class GaussianNoise:
    name = "gaussian"

    def __init__(self, cfg: NoiseConfig):
        if not 0 <= cfg.sigma_min <= cfg.sigma0 or not 0 <= cfg.decay <= 1:
            raise ValueError("Invalid exploration noise schedule")
        self.cfg = cfg
        self.reset(np.random.default_rng(cfg.seed))

    def reset(self, rng: np.random.Generator) -> None:
        self._rng = rng
        self._sigma = self.cfg.sigma0

    @property
    def sigma(self) -> float:
        return self._sigma

    def decay(self) -> None:
        self._sigma = max(self.cfg.sigma_min, self._sigma * (1 - self.cfg.decay))

    def sample(self) -> np.ndarray:
        return self._rng.normal(0, self.sigma, ACTION_DIM)


class OUNoise(GaussianNoise):
    name = "ou"

    def __init__(self, cfg: NoiseConfig):
        self._drift = cfg.theta * cfg.dt
        if not 0 < self._drift < 2:
            raise ValueError("OU noise requires 0 < theta * dt < 2")
        self._diffusion = math.sqrt(2 * self._drift)
        super().__init__(cfg)

    def reset(self, rng: np.random.Generator) -> None:
        super().reset(rng)
        self._state = np.full(ACTION_DIM, self.cfg.mu, dtype=np.float64)

    def sample(self) -> np.ndarray:
        self._state = (
            self._state
            + self._drift * (self.cfg.mu - self._state)
            + self._diffusion * self.sigma * self._rng.standard_normal(ACTION_DIM)
        )
        return self._state.copy()


def build_noise(cfg: NoiseConfig) -> GaussianNoise | OUNoise:
    return {"ou": OUNoise, "gaussian": GaussianNoise}[cfg.kind](cfg)
