import csv
import math
import runpy
from dataclasses import astuple, replace
from pathlib import Path

import numpy as np
import pytest

from rlc4aircraft.config import build_env_config, load_config
from rlc4aircraft.contracts import ErrorState
from rlc4aircraft.env import properties as p
from rlc4aircraft.env.aircraft import read_telemetry
from rlc4aircraft.env.jsbsim_env import episode_outcome
from rlc4aircraft.reward import build_reward

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def probe():
    return runpy.run_path(str(ROOT / "scripts/probe_jsbsim.py"))


@pytest.fixture(scope="module")
def cfg():
    return build_env_config(load_config(ROOT / "configs/default.yaml"))


@pytest.mark.jsbsim
def test_jsbsim_f16_loads(probe, cfg):
    fdm = probe["initial_sample"](cfg)
    assert fdm[p.DT] == pytest.approx(cfg.termination.physics_dt_s, abs=1e-12)
    assert fdm.get_propulsion().get_num_engines() == 1


@pytest.mark.jsbsim
def test_jsbsim_throttle_afterburner(probe, cfg):
    fdm = probe["initial_sample"](cfg)
    for command, expected in ((0.5, 1), (1, 2)):
        fdm[p.THROTTLE_CMD] = command
        assert fdm.run()
        assert fdm[p.THROTTLE_POS] == pytest.approx(expected, abs=1e-6)


@pytest.mark.jsbsim
def test_jsbsim_lef_schedule(probe, cfg):
    for alpha, expected in ((0, 0), (0.12, 0.6009), (0.30, 1)):
        fdm = probe["alpha_sample"](cfg, alpha)
        assert fdm[p.ALPHA] == pytest.approx(alpha, abs=1e-6)
        assert fdm[p.LEF] == pytest.approx(expected, abs=1e-3)
        assert fdm[p.TEF] == 0
    extended = probe["alpha_sample"](cfg, 0.30, gear_up=False)
    assert extended[p.LEF] == pytest.approx(0.6009, abs=1e-3)


@pytest.mark.jsbsim
def test_jsbsim_flap_pos_norm_is_dead(probe, cfg):
    for alpha in (0, 0.05, 0.09, 0.15, 0.3):
        fdm = probe["alpha_sample"](cfg, alpha)
        assert fdm.get_property_manager().hasNode(p.FLAP)
        assert fdm[p.FLAP] == 0


@pytest.mark.jsbsim
def test_jsbsim_ic_matches_table1(probe, cfg):
    state = read_telemetry(probe["initial_sample"](cfg))
    assert state.h_ft == pytest.approx(30_000, abs=1)
    assert state.vt_fps == pytest.approx(750, abs=1)
    assert state.phi_rad == pytest.approx(0, abs=1e-6)
    assert state.theta_rad == pytest.approx(0, abs=1e-6)
    assert 0 <= state.psi_rad < math.tau
    np.testing.assert_allclose([state.lat_deg, state.lon_deg], [47, 122], rtol=0, atol=1e-8)


@pytest.mark.jsbsim
def test_jsbsim_dt_consistency(probe, cfg):
    t = cfg.termination
    assert t.physics_dt_s * t.substeps == pytest.approx(t.control_dt_s, abs=1e-12)
    fdm = probe["initial_sample"](cfg)
    for step in range(1, 4):
        for _ in range(t.substeps):
            assert fdm.run()
        assert fdm[p.SIM_TIME] == pytest.approx(step * t.control_dt_s, abs=1e-12)


@pytest.mark.slow
@pytest.mark.jsbsim
def test_jsbsim_stability(probe, cfg, tmp_path):
    report = tmp_path / "jsbsim_probe.md"
    probe["write_report"](report)
    with (tmp_path / "free_response.csv").open() as stream:
        data = list(csv.DictReader(stream))
    assert len(data) == 151
    assert float(data[-1]["sim_time_s"]) == pytest.approx(30)
    assert all(math.isfinite(float(v)) for row in data for v in row.values())
    loss = float(data[0]["h_ft"]) - min(float(row["h_ft"]) for row in data)
    assert loss < 2000, f"Measured open-loop altitude loss {loss:.3f} ft"


@pytest.mark.jsbsim
@pytest.mark.slow
def test_free_response_repeats(probe, cfg):
    a, _ = probe["free_response"](cfg)
    b, _ = probe["free_response"](cfg)
    np.testing.assert_array_equal(astuple(a[-1]), astuple(b[-1]))


def test_termination_semantics(cfg, fake_env):
    _, info = fake_env.reset(seed=0)
    telemetry = info["telemetry"]
    reward = build_reward(cfg.reward)
    for eps_h, terminated, truncated, reason, expected_adjustment in (
        (2000, False, True, "time_limit_success", 0),
        (-2000, False, True, "time_limit_success", 0),
        (2000.1, True, False, "time_limit_fail", -1000),
    ):
        errors = ErrorState(eps_h, 0, 0, 0, 0, 0)
        assert episode_outcome(telemetry, errors, 149, cfg) == (False, False, "", 0)
        result = episode_outcome(telemetry, errors, 150, cfg)
        assert result[:3] == (terminated, truncated, reason)
        assert reward(errors) + result.reward_adjustment == reward(errors) + expected_adjustment


def test_crash_guard(cfg, fake_env):
    _, info = fake_env.reset(seed=0)
    telemetry, errors = info["telemetry"], info["errors"]
    for altitude in (10, cfg.termination.h_min_ft, float("nan"), float("inf")):
        assert episode_outcome(replace(telemetry, h_ft=altitude), errors, 150, cfg) == (
            True,
            False,
            "crash",
            -1000,
        )
    for changed in (replace(telemetry, u_fps=0), replace(telemetry, h_ft=60_001)):
        assert episode_outcome(changed, errors, 150, cfg) == (True, False, "lost_control", 0)
