"""Physical-unit tracking penalties from equations 39–41."""

from __future__ import annotations

from typing import Final

import numpy as np

from rlc4aircraft.contracts import (
    REWARD_ORDER,
    ErrorState,
    RewardChannelConfig,
    RewardConfig,
    RewardProtocol,
)

FIG10_PRESET: Final = {
    "hyperbolic": {"x_min": -2.0, "x_max": 2.0, "lam": 1.0, "tau": 0.5},
    "log_barrier": {"x_min": -2.0, "x_max": 2.0, "r_min": -5.0, "c": 1.0},
}


def hyperbolic_penalty(x, x_min, x_max, lam, tau=0.0):
    """Evaluate Eq. 40 on a scalar or array, preserving exact dead-zone zeros."""
    if not (x_min <= x_max and lam >= 0 and tau >= 0):
        raise ValueError("Expected ordered bounds, nonnegative lam and nonnegative tau")
    x = np.asarray(x, dtype=np.float64)
    left = lam * (x - x_min)
    right = lam * (x_max - x)
    if tau == 0:
        value = 2 * np.minimum(np.minimum(left, right), 0.0)
        value = np.where(value == 0, 0.0, value)
    else:
        value = np.minimum((left - np.hypot(left, tau)) + (right - np.hypot(right, tau)), 0.0)
    return float(value) if x.ndim == 0 else value


def log_barrier_penalty(x, x_min, x_max, r_min, c):
    """Evaluate the corrected Eq. 39 only on the open interval of the logarithm."""
    if not (x_min < x_max and r_min <= 0 and c >= 0):
        raise ValueError("Expected increasing bounds, a nonpositive floor and nonnegative c")
    x = np.asarray(x, dtype=np.float64)
    result = np.full(x.shape, float(r_min))
    inside = (x_min < x) & (x < x_max)
    half_width = (x_max - x_min) / 2
    u = x[inside]
    # Sum logs of distances to avoid underflow near either edge.
    log_ratio = (np.log(u - x_min) - np.log(half_width)) + (np.log(x_max - u) - np.log(half_width))
    result[inside] = np.clip(c * log_ratio, r_min, 0.0)
    return float(result) if x.ndim == 0 else result


def _channels(config: RewardConfig):
    channels = config.channels
    if not channels:
        # EnvConfig() has an empty mapping. Supply the Table 3 defaults.
        angle = RewardChannelConfig(x_min=-0.02, x_max=0.02, lam=125 / 78)
        rate = RewardChannelConfig(x_min=-0.1, x_max=0.1, lam=125 / 78)
        channels = dict(
            zip(
                REWARD_ORDER,
                (RewardChannelConfig(x_min=-5, x_max=5, lam=1 / 398), rate, rate, angle, angle, angle),
                strict=True,
            )
        )
    if set(channels) != set(REWARD_ORDER):
        raise ValueError(f"Expected six reward channels {REWARD_ORDER}")
    return tuple(channels[name] for name in REWARD_ORDER)


class HyperbolicReward(RewardProtocol):
    def __init__(self, config: RewardConfig):
        self.channels = _channels(config)

    @staticmethod
    def _penalty(value, channel):
        return hyperbolic_penalty(value, channel.x_min, channel.x_max, channel.lam, channel.tau)

    def breakdown(self, errors: ErrorState) -> dict[str, float]:
        if not isinstance(errors, ErrorState):
            raise TypeError("Reward requires ErrorState in physical units")
        return {
            name: self._penalty(value, channel)
            for name, value, channel in zip(
                REWARD_ORDER, errors.as_reward_vector(), self.channels, strict=True
            )
        }

    def __call__(self, errors: ErrorState) -> float:
        return sum(self.breakdown(errors).values())


class LogBarrierReward(HyperbolicReward):
    @staticmethod
    def _penalty(value, channel):
        return log_barrier_penalty(value, channel.x_min, channel.x_max, channel.r_min, channel.c)


class _MixedReward(HyperbolicReward):
    @staticmethod
    def _penalty(value, channel):
        if channel.kind == "log_barrier":
            return LogBarrierReward._penalty(value, channel)
        return HyperbolicReward._penalty(value, channel)


def build_reward(config: RewardConfig) -> RewardProtocol:
    kinds = {channel.kind for channel in _channels(config)}
    if kinds == {"piecewise_linear"}:
        return HyperbolicReward(config)
    if kinds == {"log_barrier"}:
        return LogBarrierReward(config)
    if kinds == {"piecewise_linear", "log_barrier"}:
        return _MixedReward(config)
    raise ValueError(f"Unknown reward channel kind(s) {kinds}")
