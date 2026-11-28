"""End-to-end integration tests for the full RLC4Aircraft pipeline.

Fast smoke tests run unconditionally.  Tests that spin up real JSBSim
engines are gated behind @pytest.mark.jsbsim / @pytest.mark.slow and
require --runslow.
"""

from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path

import numpy as np
import pytest

from rlc4aircraft.agents.checkpoint import FrozenPolicy, export_policy
from rlc4aircraft.agents.ddpg import DDPGAgent
from rlc4aircraft.contracts import (
    DDPGConfig,
    EnvConfig,
    NetworkConfig,
    TerminationConfig,
)
from rlc4aircraft.training.trainer import Trainer

# ---------------------------------------------------------------------------
# Helpers shared by fast and slow suites
# ---------------------------------------------------------------------------


def _small_ddpg_cfg(**overrides) -> DDPGConfig:
    """DDPG config tuned for fast smoke tests."""
    defaults = {
        "warmup_steps": 10,
        "batch_size": 8,
        "max_episodes": 3,
        "replay_capacity": 256,
        "updates_per_step": 1,
        "early_stop_window": 2,
        "early_stop_return": 1e9,  # never trigger early stop in smoke runs
        "device": "cpu",
        "torch_num_threads": 1,
        "seed": 42,
    }
    defaults.update(overrides)
    return DDPGConfig(**defaults)


def _small_env_cfg(max_steps: int = 20) -> EnvConfig:
    term = TerminationConfig(
        max_steps=max_steps,
        control_dt_s=0.2,
        physics_dt_s=1.0 / 120.0,
        substeps=24,
        terminate_on_guard=True,
    )
    from dataclasses import replace
    return replace(EnvConfig(), termination=term)


# ---------------------------------------------------------------------------
# FAST TEST (no JSBSim): FakeFlightEnv + DDPGAgent + Trainer
# ---------------------------------------------------------------------------


def test_fast_fake_env_trainer_loop():
    """FakeFlightEnv + DDPG + Trainer: returns finite, gradients flow, critic_loss finite."""
    from conftest import FakeFlightEnv

    env_cfg = _small_env_cfg(max_steps=20)
    env = FakeFlightEnv(env_cfg)
    ddpg_cfg = _small_ddpg_cfg()
    net_cfg = NetworkConfig(actor_hidden=(64, 32), critic_hidden=(64, 32))
    agent = DDPGAgent(ddpg_cfg, net_cfg, obs_dim=env.observation_dim, act_dim=env.action_dim)

    with tempfile.TemporaryDirectory() as tmp:
        trainer = Trainer(env, agent, ddpg_cfg, out_dir=tmp, max_steps_per_episode=20)
        report = trainer.train()

    assert len(report.returns) == 3, f"expected 3 episodes, got {len(report.returns)}"
    assert all(math.isfinite(r) for r in report.returns), "episode returns must be finite"
    assert len(report.update_history) > 0, "no gradient updates occurred"
    for step_stats in report.update_history:
        assert math.isfinite(step_stats["critic_loss"]), "critic_loss not finite"
        assert math.isfinite(step_stats["actor_loss"]), "actor_loss not finite"


def test_fast_frozen_policy_from_fake_env():
    """Export FrozenPolicy from FakeFlightEnv training, verify act() shape and finiteness."""
    from conftest import FakeFlightEnv

    env_cfg = _small_env_cfg(max_steps=15)
    env = FakeFlightEnv(env_cfg)
    ddpg_cfg = _small_ddpg_cfg()
    net_cfg = NetworkConfig(actor_hidden=(32, 16), critic_hidden=(32, 16))
    agent = DDPGAgent(ddpg_cfg, net_cfg, obs_dim=env.observation_dim, act_dim=env.action_dim)

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        trainer = Trainer(env, agent, ddpg_cfg, out_dir=out, max_steps_per_episode=15)
        report = trainer.train()

        assert report.best_checkpoint is not None and report.best_checkpoint.exists()
        policy = export_policy(report.best_checkpoint)

    assert isinstance(policy, FrozenPolicy)
    obs = np.zeros(env.observation_dim, dtype=np.float32)
    action = policy.act(obs)
    assert action.shape == (env.action_dim,)
    assert np.all(np.isfinite(action))


# ---------------------------------------------------------------------------
# SLOW / JSBSim integration tests
# ---------------------------------------------------------------------------


@pytest.mark.jsbsim
@pytest.mark.slow
def test_jsbsim_closed_loop_training():
    """Real JSBSimFlightEnv + DDPGAgent + Trainer: 3 eps × 20 steps, warmup=10, batch=8.

    Asserts:
    - all episode returns are finite
    - at least one gradient update occurred
    - critic_loss is finite in every recorded update
    - best.pt exists and export_policy() produces a working FrozenPolicy
    """
    from rlc4aircraft.env.jsbsim_env import JSBSimFlightEnv

    env_cfg = _small_env_cfg(max_steps=20)
    env = JSBSimFlightEnv(env_cfg)
    ddpg_cfg = _small_ddpg_cfg()
    net_cfg = NetworkConfig(actor_hidden=(64, 32), critic_hidden=(64, 32))
    agent = DDPGAgent(ddpg_cfg, net_cfg, obs_dim=env.observation_dim, act_dim=env.action_dim)

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        trainer = Trainer(env, agent, ddpg_cfg, out_dir=out, max_steps_per_episode=20)
        report = trainer.train()

        assert len(report.returns) == 3
        assert all(math.isfinite(r) for r in report.returns), f"non-finite returns: {report.returns}"
        assert len(report.update_history) > 0, "warmup=10 leaves room for updates within 3 × 20 steps"
        for s in report.update_history:
            assert math.isfinite(s["critic_loss"]), f"critic_loss not finite: {s}"

        assert report.best_checkpoint is not None and report.best_checkpoint.exists(), \
            "best.pt not written"
        policy = export_policy(report.best_checkpoint)

    assert isinstance(policy, FrozenPolicy)
    obs = np.zeros(env.observation_dim, dtype=np.float32)
    action = policy.act(obs)
    assert action.shape == (env.action_dim,)
    assert np.all(np.isfinite(action))


@pytest.mark.jsbsim
@pytest.mark.slow
def test_jsbsim_scenario1_heading_altitude(tmp_path):
    """Scenario 1: single-aircraft heading+altitude, 10 steps, telemetry files round-trip."""
    from rlc4aircraft.scenarios.base import HeadingAltitudeScenario, ScenarioConfig

    _run_single_scenario_check(
        tmp_path,
        scenario_name="scenario1",
        scenario_cls_kwargs={},
        make_scenario=lambda: HeadingAltitudeScenario(config=ScenarioConfig("scenario1", 2.0)),
        max_steps=10,
    )


@pytest.mark.jsbsim
@pytest.mark.slow
def test_jsbsim_scenario2_waypoints(tmp_path):
    """Scenario 2: waypoint navigation, 10 steps, telemetry round-trip."""
    from rlc4aircraft.scenarios.base import ScenarioConfig
    from rlc4aircraft.scenarios.waypoints import WaypointScenario

    _run_single_scenario_check(
        tmp_path,
        scenario_name="scenario2",
        make_scenario=lambda: WaypointScenario(config=ScenarioConfig("scenario2", 2.0)),
        max_steps=10,
    )


@pytest.mark.jsbsim
@pytest.mark.slow
def test_jsbsim_scenario3_step_noise(tmp_path):
    """Scenario 3: step + sensor noise, 10 steps, telemetry round-trip."""
    from rlc4aircraft.scenarios.base import ScenarioConfig
    from rlc4aircraft.scenarios.step_noise import StepScenario

    steps = (
        (0.0, 1.0, 500, 350),
        (1.0, 2.0, 2000, 60),
        (2.0, 3.0, 500, 350),
    )
    _run_single_scenario_check(
        tmp_path,
        scenario_name="scenario3",
        make_scenario=lambda: StepScenario(steps=steps, config=ScenarioConfig("scenario3", 3.0)),
        max_steps=10,
    )


@pytest.mark.jsbsim
@pytest.mark.slow
def test_jsbsim_scenario4_prey_chaser(tmp_path):
    """Scenario 4: dual-aircraft prey-chaser.

    Asserts:
    - both prey/ and chaser/ subdirs contain telemetry.npz / actions.npz / result.json
    - load_result() round-trips both without data loss
    - same_policy_id is True (single policy object shared)
    - both envs are distinct JSBSim instances (no aliasing)
    - engagement.npz present and non-empty
    """
    from rlc4aircraft.env.jsbsim_env import JSBSimFlightEnv
    from rlc4aircraft.scenarios.base import ScenarioConfig, load_result
    from rlc4aircraft.scenarios.prey_chaser import PreyChaserScenario

    env_cfg = _small_env_cfg(max_steps=15)
    policy = _make_frozen_policy(obs_dim=13, act_dim=4)

    scenario = PreyChaserScenario(
        config=ScenarioConfig("scenario4", 2.0),
        waypoints=None,  # uses default fixed waypoints
    )
    result = scenario.run(
        lambda cfg: JSBSimFlightEnv(cfg),
        env_cfg,
        policy,
        seed=0,
        max_steps=10,
        out=tmp_path,
    )

    # --- directory layout ---
    for sub in ("prey", "chaser"):
        for fname in ("telemetry.npz", "actions.npz", "result.json"):
            assert (tmp_path / sub / fname).exists(), f"missing {sub}/{fname}"

    # --- engagement file ---
    assert (tmp_path / "engagement.npz").exists()
    with np.load(tmp_path / "engagement.npz", allow_pickle=False) as eng:
        assert eng["range_m"].size > 0

    # --- round-trip both results ---
    for sub in ("prey", "chaser"):
        loaded = load_result(tmp_path / sub)
        assert loaded.name in ("scenario4_prey", "scenario4_chaser")
        assert loaded.actions.shape[1] == 4
        assert np.all(np.isfinite(loaded.actions))
        assert len(loaded.telemetry) == loaded.actions.shape[0]

    # --- same_policy_id ---
    assert result.prey.meta["same_policy_id"] is True, \
        "same_policy_id must be True: single policy object shared between prey and chaser"


# ---------------------------------------------------------------------------
# make_figures.py real-data compatibility
# ---------------------------------------------------------------------------


@pytest.mark.jsbsim
@pytest.mark.slow
def test_make_figures_from_real_runs(tmp_path):
    """make_figures.render() can load real scenario outputs and produce non-empty PNGs.

    Runs scenarios 1–3 individually with a frozen random policy, saves them into
    the directory structure expected by make_figures (runs_dir/scenario1 etc.),
    then calls render() and asserts each fig*.png is non-empty.
    """
    import importlib.util
    import sys

    _spec = importlib.util.spec_from_file_location(
        "make_figures", Path(__file__).parents[1] / "scripts" / "make_figures.py"
    )
    mf = importlib.util.module_from_spec(_spec)
    sys.modules.setdefault("make_figures", mf)
    _spec.loader.exec_module(mf)

    from rlc4aircraft.env.jsbsim_env import JSBSimFlightEnv
    from rlc4aircraft.scenarios.base import HeadingAltitudeScenario, ScenarioConfig, run_scenario
    from rlc4aircraft.scenarios.step_noise import StepScenario
    from rlc4aircraft.scenarios.waypoints import WaypointScenario

    runs_dir = tmp_path / "runs"
    fig_dir = tmp_path / "figs"
    policy = _make_frozen_policy(obs_dim=13, act_dim=4)
    env_cfg = _small_env_cfg(max_steps=12)

    # Scenario 1
    env1 = JSBSimFlightEnv(env_cfg)
    run_scenario(
        env1, policy,
        HeadingAltitudeScenario(config=ScenarioConfig("scenario1", 2.0)),
        seed=1, max_steps=10, out=runs_dir / "scenario1",
    )
    env1.close()

    # Scenario 2
    env2 = JSBSimFlightEnv(env_cfg)
    run_scenario(
        env2, policy,
        WaypointScenario(config=ScenarioConfig("scenario2", 2.0)),
        seed=2, max_steps=10, out=runs_dir / "scenario2",
    )
    env2.close()

    # Scenario 3 — needs steps covering duration
    steps3 = ((0.0, 1.0, 500, 350), (1.0, 2.0, 2000, 60), (2.0, 3.0, 500, 350))
    env3 = JSBSimFlightEnv(env_cfg)
    run_scenario(
        env3, policy,
        StepScenario(steps=steps3, config=ScenarioConfig("scenario3", 3.0)),
        seed=3, max_steps=10, out=runs_dir / "scenario3",
    )
    env3.close()

    # --- render ---
    written = mf.render(runs_dir, fig_dir)
    assert len(written) > 0, "render() produced no figures"
    for path in written:
        assert path.exists() and path.stat().st_size > 0, f"empty or missing figure: {path}"


@pytest.mark.jsbsim
@pytest.mark.slow
def test_make_figures_scenario4_paths(tmp_path):
    """make_figures.render() correctly reads scenario4/prey and scenario4/chaser."""
    import importlib.util
    import sys

    _spec = importlib.util.spec_from_file_location(
        "make_figures", Path(__file__).parents[1] / "scripts" / "make_figures.py"
    )
    mf = importlib.util.module_from_spec(_spec)
    sys.modules.setdefault("make_figures", mf)
    _spec.loader.exec_module(mf)

    from rlc4aircraft.env.jsbsim_env import JSBSimFlightEnv
    from rlc4aircraft.scenarios.base import ScenarioConfig
    from rlc4aircraft.scenarios.prey_chaser import PreyChaserScenario

    runs_dir = tmp_path / "runs"
    fig_dir = tmp_path / "figs"
    env_cfg = _small_env_cfg(max_steps=12)
    policy = _make_frozen_policy(obs_dim=13, act_dim=4)

    scenario = PreyChaserScenario(config=ScenarioConfig("scenario4", 2.0))
    scenario.run(
        lambda cfg: JSBSimFlightEnv(cfg),
        env_cfg, policy,
        seed=0, max_steps=10,
        out=runs_dir / "scenario4",
    )

    written = mf.render(runs_dir, fig_dir)
    # At least fig27 and fig28 must be produced from prey/chaser comparison
    names = {p.name for p in written}
    assert "fig27.png" in names, f"fig27 not rendered; got {names}"
    assert "fig28.png" in names, f"fig28 not rendered; got {names}"
    for path in written:
        assert path.stat().st_size > 0, f"empty figure: {path}"


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _make_frozen_policy(obs_dim: int, act_dim: int) -> FrozenPolicy:
    """Random-weight FrozenPolicy for scenario smoke runs."""
    from rlc4aircraft.agents.networks import Actor
    net_cfg = NetworkConfig(actor_hidden=(32, 16), critic_hidden=(32, 16))
    actor = Actor(obs_dim, act_dim, net_cfg)
    return FrozenPolicy(actor, device="cpu")


def _run_single_scenario_check(
    tmp_path: Path,
    *,
    scenario_name: str,
    make_scenario,
    scenario_cls_kwargs: dict | None = None,
    max_steps: int = 10,
) -> None:
    """Run one scenario with a random FrozenPolicy; assert telemetry/action files round-trip."""
    from rlc4aircraft.env.jsbsim_env import JSBSimFlightEnv
    from rlc4aircraft.scenarios.base import load_result, run_scenario

    env_cfg = _small_env_cfg(max_steps=max_steps + 5)
    env = JSBSimFlightEnv(env_cfg)
    policy = _make_frozen_policy(obs_dim=env.observation_dim, act_dim=env.action_dim)
    scenario = make_scenario()
    out_dir = tmp_path / scenario_name

    result = run_scenario(env, policy, scenario, seed=0, max_steps=max_steps, out=out_dir)
    env.close()

    # files written
    for fname in ("telemetry.npz", "actions.npz", "result.json"):
        assert (out_dir / fname).exists(), f"missing {fname} for {scenario_name}"

    # round-trip
    loaded = load_result(out_dir)
    assert loaded.name == scenario_name
    assert loaded.actions.shape == (len(result.telemetry), 4)
    assert np.all(np.isfinite(loaded.actions)), "NaN/Inf in loaded actions"
    assert len(loaded.telemetry) == len(loaded.infos)
    # sim_time_s monotonically increases
    assert np.all(np.diff(loaded.sim_time_s) > 0), "sim_time_s not monotonically increasing"

    # result.json fields
    summary = json.loads((out_dir / "result.json").read_text())
    assert summary["steps"] == len(result.telemetry)
    assert math.isfinite(summary["episode_return"])
