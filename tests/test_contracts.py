"""Contract invariant tests (DESIGN_PLAN.md Section 3.5)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from rlc4aircraft.config import (
    build_ddpg_config,
    build_env_config,
    build_network_config,
    build_noise_config,
    load_config,
)
from rlc4aircraft.contracts import (
    ACT_HIGH,
    ACT_LOW,
    ACTION_DIM,
    DEFAULT_OBS_SCALE,
    OBS_DIM,
    OBS_NAMES,
    OBS_UNITS,
    REWARD_DIM,
    REWARD_ORDER,
    CommandConfig,
    ErrorState,
    map_action_norm_to_physical,
    map_action_physical_to_norm,
    wrap_to_2pi,
    wrap_to_pi,
)

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def test_dimension_and_name_invariants() -> None:
    assert OBS_DIM == 13
    assert ACTION_DIM == 4
    assert REWARD_DIM == 6
    assert len(OBS_NAMES) == len(OBS_UNITS) == len(DEFAULT_OBS_SCALE) == 13


def test_obs_order_differs_from_reward_order() -> None:
    """Explicit guard against accidentally unifying Eq. (43) and Eq. (41) orders (F7)."""
    assert OBS_NAMES[:6] != REWARD_ORDER
    err = ErrorState(
        eps_h_ft=1.0,
        eps_phi_rad=2.0,
        eps_theta_rad=3.0,
        eps_psi_rad=4.0,
        eps_p_rad_s=5.0,
        eps_q_rad_s=6.0,
    )
    vec = err.as_reward_vector()
    assert vec.tolist() == [1.0, 5.0, 6.0, 2.0, 3.0, 4.0]


def test_action_mapping_roundtrip_and_bounds() -> None:
    rng = np.random.default_rng(42)
    samples = rng.uniform(-0.99, 0.99, size=(500, 4))
    for x in samples:
        phys = map_action_norm_to_physical(x)
        back = map_action_physical_to_norm(phys)
        assert np.allclose(back, x, atol=1e-12, rtol=0.0)

    wide_samples = rng.uniform(-3.0, 3.0, size=(10_000, 4))
    for x in wide_samples:
        phys = map_action_norm_to_physical(x)
        assert np.all(phys >= ACT_LOW)
        assert np.all(phys <= ACT_HIGH)


def test_wrap_to_pi_half_open_interval() -> None:
    assert wrap_to_pi(0.0) == 0.0
    assert math.isclose(wrap_to_pi(math.pi), -math.pi, abs_tol=1e-15)
    assert math.isclose(wrap_to_pi(-math.pi), -math.pi, abs_tol=1e-15)
    assert math.isclose(wrap_to_pi(3.0 * math.pi / 2.0), -math.pi / 2.0, abs_tol=1e-15)
    assert math.isclose(wrap_to_2pi(-math.pi / 2.0), 3.0 * math.pi / 2.0, abs_tol=1e-15)


def test_default_command_config_pins_baseline_target() -> None:
    cmd = CommandConfig().as_command()
    assert cmd.h_c_ft == 27_000.0
    assert cmd.psi_c_rad == 0.0
    assert cmd.phi_c_rad == 0.0
    assert cmd.theta_c_rad == 0.0
    assert cmd.p_c_rad_s == 0.0
    assert cmd.q_c_rad_s == 0.0


def test_all_yaml_configs_load_and_validate() -> None:
    for name in (
        "default.yaml",
        "train_baseline.yaml",
        "scenario1_heading_alt.yaml",
        "scenario2_waypoints.yaml",
        "scenario3_step_noise.yaml",
        "scenario4_prey_chaser.yaml",
    ):
        raw = load_config(CONFIG_DIR / name)
        env_cfg = build_env_config(raw)
        ddpg_cfg = build_ddpg_config(raw)
        net_cfg = build_network_config(raw)
        noise_cfg = build_noise_config(raw)
        assert env_cfg.command.h_c_ft == 27_000.0
        assert env_cfg.command.psi_c_rad == 0.0
        assert env_cfg.observation.flap_channel == "lef"
        assert len(env_cfg.reward.channels) == 6
        assert ddpg_cfg.batch_size == 256
        assert net_cfg.actor_hidden == (400, 300)
        assert noise_cfg.kind == "ou"


def test_config_rejects_unknown_keys_and_bad_types() -> None:
    with pytest.raises(ValueError, match="Unknown config key"):
        build_ddpg_config({"ddpg": {"unknown_param": 1}})

    with pytest.raises(TypeError, match=r"reward\.channels\.eps_h\.lam"):
        build_env_config(
            {
                "reward": {
                    "channels": {
                        "eps_h": {"lam": "not_a_float"},
                    }
                }
            }
        )
