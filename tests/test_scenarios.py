import itertools
import math
from dataclasses import replace

import numpy as np
import pytest

from conftest import FakeFlightEnv
from rlc4aircraft.contracts import EnvConfig, Waypoint
from rlc4aircraft.geodesy import haversine_m, lla_to_ned
from rlc4aircraft.scenarios.base import HeadingAltitudeScenario, load_result, run_scenario
from rlc4aircraft.scenarios.noise import SensorNoiseInjector
from rlc4aircraft.scenarios.prey_chaser import (
    ChaserConfig,
    PreyChaserScenario,
    build_chaser_ic,
    compute_engagement_metrics,
)
from rlc4aircraft.scenarios.step_noise import StepScenario
from rlc4aircraft.scenarios.waypoints import WaypointGenerator, WaypointScenario
from rlc4aircraft.units import M_PER_FT, ft_to_m


class LevelPolicy:
    def act(self, obs, *, deterministic=True):
        return np.zeros(4)

    def act_physical(self, obs):
        return np.array([0.0, 0.0, 0.0, 0.5])


def test_switch_radius_800m(fake_env):
    _, info = fake_env.reset(seed=0)
    t = info["telemetry"]
    waypoints = (Waypoint(47.0072, 122, 1000, 1), Waypoint(48, 123, 2000, 2))
    mission = WaypointScenario(waypoints)
    assert mission(t, 0).waypoint_index == 1
    assert mission(replace(t, lat_deg=47.0022), 1).waypoint_index == 2


@pytest.fixture(scope="module")
def noise_samples():
    env = FakeFlightEnv()
    _, info = env.reset(seed=0)
    t = replace(info["telemetry"], psi_rad=0.0)
    injector = SensorNoiseInjector(seed=0)
    samples = []
    for _ in range(10000):
        measured = injector.apply(t)
        row = {key: getattr(measured, field) - getattr(t, field) for key, field in injector.channels.items()}
        assert 0 <= measured.psi_rad < math.tau
        row["psi"] = math.remainder(row["psi"], math.tau)
        samples.append(row)
    env.close()
    return {k: np.array([row[k] for row in samples]) for k in samples[0]}


def test_step_noise_variance_ft(noise_samples):
    # h_ft measurements stay in feet even though the channel configuration is in metres.
    assert np.std(noise_samples["h_m"], ddof=1) == pytest.approx(3.281, rel=0.05)


def test_step_noise_variance_rad(noise_samples):
    for ch, values in noise_samples.items():
        if ch != "h_m":
            assert np.std(values, ddof=1) == pytest.approx(0.1, rel=0.05)
    correlation = np.corrcoef(list(noise_samples.values()))
    assert np.max(np.abs(correlation - np.eye(9))) < 0.05


def test_step_noise_zero_mean(noise_samples):
    for values in noise_samples.values():
        assert abs(values.mean()) < 0.005


def test_step_reference_schedule(fake_env):
    _, info = fake_env.reset(seed=5)
    step = StepScenario()
    for time, h, psi in [
        (0, 500, 350),
        (79.99, 500, 350),
        (80, 2000, 60),
        (159.99, 2000, 60),
        (160, 500, 350),
        (240, 500, 350),
    ]:
        cmd = step(replace(info["telemetry"], sim_time_s=time), 0)
        assert cmd.h_c_ft * M_PER_FT == pytest.approx(h)
        assert math.degrees(cmd.psi_c_rad) == pytest.approx(psi)


def test_psi_crosses_north(fake_env):
    zero = {key: 0 for key in SensorNoiseInjector.channels}
    task = StepScenario(noise=SensorNoiseInjector(variances=zero))
    fake_env.set_command_hook(task)
    obs, info = fake_env.reset(seed=1)
    info["telemetry"] = replace(info["telemetry"], psi_rad=math.radians(5))
    noisy, info = task.observe(obs, info, fake_env.config)
    assert math.degrees(info["errors"].eps_psi_rad) == pytest.approx(-15)
    assert noisy[3] == pytest.approx(-15 / 180)


def test_waypoint_sequence_advance():
    config = EnvConfig()
    config = replace(config, ic=replace(config.ic, psi_rad=0, randomize_psi=False))
    env = FakeFlightEnv(config)
    points = tuple(Waypoint(47 + delta, 122, 9100, i) for i, delta in enumerate((0.01, 0.02, 0.03), 1))
    run = run_scenario(env, LevelPolicy(), WaypointScenario(points))
    assert run.meta["completed"]
    indices = [c.waypoint_index for c in run.commands]
    assert sorted(set(indices)) == [1, 2, 3]
    for i in (1, 2):
        j = indices.index(i + 1)
        wp = points[i - 1]
        assert haversine_m(run.telemetry[j - 1].lat_deg, 122, wp.lat_deg, wp.lon_deg) >= 800
        assert haversine_m(run.telemetry[j].lat_deg, 122, wp.lat_deg, wp.lon_deg) < 800
        assert run.commands[j].h_c_ft * M_PER_FT == pytest.approx(9100)


def test_fixed_waypoints_route_length():
    points = [(47, 122)] + [(wp.lat_deg, wp.lon_deg) for wp in WaypointGenerator.fixed()]
    assert len(points) == 11
    distance = sum(haversine_m(*a, *b) for a, b in itertools.pairwise(points))
    # Digitized Paper Fig. 23/24 route spans ~100.05 km across 10 legs (~8.4-12.4 km each).
    assert distance / 1000 == pytest.approx(100.05, rel=0.01)
    assert all(haversine_m(*a, *b) >= 8000 for a, b in itertools.pairwise(points))


def test_random_waypoints_respect_disk_leg_and_height_bounds():
    gen = WaypointGenerator()
    points = gen.generate(47, 122, 9144, seed=912)
    assert len(points) == 10 and points == gen.generate(47, 122, 9144, seed=912)
    prev = Waypoint(47, 122, 9144)
    for p in points:
        assert haversine_m(47, 122, p.lat_deg, p.lon_deg) <= 12000
        assert haversine_m(prev.lat_deg, prev.lon_deg, p.lat_deg, p.lon_deg) >= 3000
        assert 2000 <= p.h_m <= 12500 and abs(p.h_m - prev.h_m) <= 2000
        prev = p


@pytest.mark.parametrize("factory", [HeadingAltitudeScenario, WaypointScenario, StepScenario])
def test_single_aircraft_dry_run(factory, fake_env, tmp_path):
    scenario = factory()
    run = run_scenario(fake_env, LevelPolicy(), scenario, seed=123, max_steps=5, out=tmp_path)
    assert run.actions.shape == run.actions_norm.shape == (5, 4)
    assert run.rewards.shape == run.sim_time_s.shape == (5,)
    assert len(run.telemetry) == len(run.commands) == len(run.infos) == 5
    np.testing.assert_allclose(run.sim_time_s, np.arange(1, 6) / 5)
    record = load_result(tmp_path)
    np.testing.assert_array_equal(record.actions, run.actions)
    assert record.telemetry == run.telemetry and record.commands == run.commands
    if isinstance(scenario, StepScenario):
        assert record.infos[-1]["sensor_telemetry"] == run.infos[-1]["sensor_telemetry"]


def test_noisy_policy_input_and_rewards(fake_env):
    observed = []

    class RecordingPolicy(LevelPolicy):
        def act_physical(self, obs):
            observed.append(obs.copy())
            return super().act_physical(obs)

    def reward(errors):
        return -(
            abs(errors.eps_h_ft) / 2000
            + abs(errors.eps_phi_rad)
            + abs(errors.eps_theta_rad)
            + abs(errors.eps_psi_rad)
        )

    result = run_scenario(
        fake_env, RecordingPolicy(), StepScenario(), max_steps=2, seed=0, reward_model=reward
    )
    errors = result.infos[0]["errors"]
    assert result.rewards[0] == pytest.approx(reward(errors))
    assert observed[1][4] == pytest.approx(errors.eps_p_rad_s)
    assert observed[1][6] == pytest.approx(2 * result.infos[0]["sensor_telemetry"].alpha_rad)
    assert result.telemetry[0].p_rad_s == 0


def test_prey_chaser_initial_offset():
    prey_ic = EnvConfig().ic
    chaser_ic = build_chaser_ic(prey_ic, ChaserConfig())
    dn, de, dd = lla_to_ned(
        chaser_ic.lat_deg,
        chaser_ic.lon_deg,
        ft_to_m(chaser_ic.h_ft),
        prey_ic.lat_deg,
        prey_ic.lon_deg,
        ft_to_m(prey_ic.h_ft),
    )
    dist = math.sqrt(dn * dn + de * de + dd * dd)
    assert dist == pytest.approx(math.sqrt(6000**2 + 800**2 + 300**2), abs=0.2)


def test_prey_chaser_uses_same_policy_and_two_envs(tmp_path):
    created_envs = []

    def factory(cfg):
        env = FakeFlightEnv(cfg)
        created_envs.append(env)
        return env

    policy = LevelPolicy()
    scenario = PreyChaserScenario()
    result = scenario.run(factory, EnvConfig(), policy, seed=0, max_steps=5, out=tmp_path)
    assert len(created_envs) == 2
    assert created_envs[0] is not created_envs[1]
    assert result.prey.meta["same_policy_id"] is True
    assert result.chaser.meta["same_policy_id"] is True
    assert len(result.prey.telemetry) == len(result.chaser.telemetry) == 5
    assert (tmp_path / "result.json").exists()
    assert (tmp_path / "prey" / "telemetry.npz").exists()
    assert (tmp_path / "chaser" / "telemetry.npz").exists()


def test_engagement_metrics():
    env = FakeFlightEnv()
    _, info = env.reset(seed=0)
    base = info["telemetry"]
    # Construct known vertical separation sequence: 3000m -> 500m -> 3500m (one overshoot)
    prey = [
        replace(base, h_ft=base.h_ft + h / M_PER_FT, sim_time_s=i * 0.2)
        for i, h in enumerate((3000.0, 500.0, 1500.0, 3500.0))
    ]
    chaser = [replace(base, sim_time_s=i * 0.2) for i in range(4)]
    m = compute_engagement_metrics(prey, chaser, control_dt_s=0.2, overshoot_window_s=30.0, overshoot_gain_m=2000.0)
    assert m["min_range_m"] == pytest.approx(500.0, abs=1e-3)
    assert m["mean_range_m"] == pytest.approx((3000 + 500 + 1500 + 3500) / 4, abs=1e-3)
    assert m["overshoot_count"] == 1
    env.close()
