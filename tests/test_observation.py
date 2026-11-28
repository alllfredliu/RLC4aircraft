from dataclasses import replace

import numpy as np
import pytest

from rlc4aircraft.contracts import OBS_NAMES, ErrorState, ObservationConfig, RewardConfig
from rlc4aircraft.observation import ObservationBuilder, build_observation
from rlc4aircraft.reward import build_reward
from rlc4aircraft.units import deg_to_rad


@pytest.fixture
def telemetry(fake_env):
    _, info = fake_env.reset(seed=0)
    return replace(info["telemetry"], alpha_rad=0.07, beta_rad=0.08, lef_pos_norm=0.13, tef_pos_norm=0.94)


def test_heading_wrap(telemetry):
    # Eq. 42 uses command minus measurement.
    config = ObservationConfig(scale=(1.0,) * 13)
    for command, measured, expected in ((350, 10, -20), (10, 350, 20)):
        e = ErrorState(0, 0, 0, deg_to_rad(command - measured), 0, 0)
        assert build_observation(e, telemetry, config)[3] == pytest.approx(deg_to_rad(expected))


def test_obs_index_order(telemetry):
    config = ObservationConfig()
    raw = np.arange(1, 14) / 100
    errors = ErrorState(*raw[:6])
    action = raw[[9, 10, 11, 8]]
    obs = build_observation(errors, telemetry, config, action)
    assert obs.dtype == np.float32
    assert tuple(OBS_NAMES) == (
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
    np.testing.assert_array_equal(obs, (raw * config.scale).astype(np.float32))


def test_obs_scale_decoupling(telemetry):
    errors = ErrorState(1000, 0, 0, 0, 0, 0)
    obs = ObservationBuilder(ObservationConfig())(errors, telemetry)
    assert obs[0] * 2000 == errors.eps_h_ft
    assert build_reward(RewardConfig())(errors) == -5


def test_obs_clip(telemetry):
    errors = ErrorState(10000, 0, 0, 0, 0, 0)
    config = ObservationConfig()
    clipped = build_observation(errors, telemetry, config)
    unclipped = build_observation(errors, telemetry, replace(config, clip=None))
    assert clipped[0] == 2 and unclipped[0] == 5
    np.testing.assert_array_equal(clipped[1:], unclipped[1:])


def test_flap_channels_and_offset(telemetry):
    errors = ErrorState(1000, 0, 0, 0, 0, 0)
    for channel, expected in (("lef", 0.13), ("tef", 0.94), ("both", 1.0)):
        cfg = ObservationConfig(flap_channel=channel, offset=(500,) + (0,) * 12)
        obs = build_observation(errors, telemetry, cfg)
        assert obs[0] == 0.25
        assert obs[-1] == pytest.approx(expected)
