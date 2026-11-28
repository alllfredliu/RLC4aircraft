import math
from dataclasses import replace

import numpy as np
import pytest

from rlc4aircraft.contracts import REWARD_ORDER, ErrorState, RewardChannelConfig, RewardConfig
from rlc4aircraft.reward import (
    FIG10_PRESET,
    LogBarrierReward,
    build_reward,
    hyperbolic_penalty,
    log_barrier_penalty,
)


def test_hyperbolic_fig10_right():
    np.testing.assert_array_equal(hyperbolic_penalty([5, -2, 2, 3], -2, 2, 1), [-6, 0, 0, -2])


def test_hyperbolic_tau_preset():
    assert hyperbolic_penalty(5, **FIG10_PRESET["hyperbolic"]) == pytest.approx(-6.0592, abs=1e-4)


def test_hyperbolic_angle_table3():
    actual = hyperbolic_penalty([math.pi, 0.1], -0.02, 0.02, 125 / 78)
    np.testing.assert_allclose(actual, [-10.005105, -0.256410], rtol=0, atol=1e-5)


def test_hyperbolic_height_table3():
    actual = hyperbolic_penalty([1995, 2000, 3000], -5, 5, 1 / 398)
    np.testing.assert_allclose(actual, [-10, -10.025126, -15.050251], rtol=0, atol=1e-6)


def test_reward_never_positive():
    x = np.linspace(-5000, 5000, 20_000)
    for tau in (0, 0.5):
        assert (hyperbolic_penalty(x, -5, 5, 1 / 398, tau) <= 0).all()
    assert (log_barrier_penalty(x, **FIG10_PRESET["log_barrier"]) <= 0).all()


def test_deadzone_exact_zero():
    r = hyperbolic_penalty(np.linspace(-0.1, 0.1, 10_001), -0.1, 0.1, 125 / 78)
    assert (r.view(np.uint64) == 0).all()


def test_tau_continuity():
    # At an edge Eq. 40 has an O(tau) correction. Inside/outside it is O(tau**2).
    x = np.array([-4, -2.1, -1.9, 0, 1.9, 2.1, 4])
    np.testing.assert_allclose(
        hyperbolic_penalty(x, -2, 2, 1, 1e-6), hyperbolic_penalty(x, -2, 2, 1), atol=1e-9, rtol=0
    )
    assert hyperbolic_penalty(2, -2, 2, 1, 1e-6) == pytest.approx(-1e-6, abs=1e-12)


def test_log_barrier_fig10_left():
    x = np.array([-3, -2, -1.9, -1, 0, 1, 1.9, 2, 3])
    expected = [-5, -5, -2.327903, -0.287682, 0, -0.287682, -2.327903, -5, -5]
    np.testing.assert_allclose(
        log_barrier_penalty(x, **FIG10_PRESET["log_barrier"]), expected, rtol=0, atol=1e-6
    )


def test_reward_units_are_raw():
    reward = build_reward(RewardConfig())
    errors = ErrorState(1000, 0, 0, 0, 0, 0)
    # Eq. 40 gives -2 * (1000 - 5) / 398 = -5 exactly.
    assert reward(errors) == -5
    parts = reward.breakdown(ErrorState(1000, 0.28, 0.31, -0.34, 0.12, -0.21))
    assert tuple(parts) == REWARD_ORDER
    np.testing.assert_allclose(
        tuple(parts.values()),
        [-5, -250 / 78 * 0.02, -250 / 78 * 0.11, -250 / 78 * 0.26, -250 / 78 * 0.29, -250 / 78 * 0.32],
    )
    with pytest.raises(TypeError):
        reward(np.zeros(13))


def test_build_reward_channel_kinds():
    channel = RewardChannelConfig(kind="log_barrier", **FIG10_PRESET["log_barrier"])
    channels = dict.fromkeys(REWARD_ORDER, channel)
    errors = ErrorState(3, 0, 0, 0, 0, 0)
    log = build_reward(RewardConfig(channels=channels))
    assert isinstance(log, LogBarrierReward)
    assert log(errors) == -5
    channels["eps_h"] = replace(channel, kind="piecewise_linear")
    assert build_reward(RewardConfig(channels=channels))(errors) == -2
