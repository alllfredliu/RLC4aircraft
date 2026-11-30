"""Tests for Trainer, EarlyStop, FrozenPolicy export, and physical action mapping."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

from conftest import FakeFlightEnv
from rlc4aircraft.agents.checkpoint import FrozenPolicy, export_policy, save_checkpoint
from rlc4aircraft.agents.ddpg import DDPGAgent
from rlc4aircraft.contracts import (
    ACT_HIGH,
    ACT_LOW,
    DDPGConfig,
    DeterministicPolicyProtocol,
    EnvConfig,
    NetworkConfig,
    NoiseConfig,
)
from rlc4aircraft.training.callbacks import EarlyStop
from rlc4aircraft.training.trainer import Trainer


def test_early_stop_window_semantics():
    stop = EarlyStop()
    assert not any(stop(value) for value in (-200, -200, -200, -200, -49))
    assert not any(stop(-49) for _ in range(3))
    assert stop(-49)
    stop = EarlyStop()
    assert [stop(-50) for _ in range(5)] == [False, False, False, False, True]


def test_early_stop_triggers():
    # Per DESIGN_PLAN 4.2 #14: constant -49.0 return triggers at episode 5; -51.0 runs max_episodes.
    env_cfg = EnvConfig()
    env_cfg = replace(env_cfg, ic=replace(env_cfg.ic, h_ft=27_000.0))
    env_pass = FakeFlightEnv(env_cfg, max_steps=1, step_reward=-49.0)
    cfg = DDPGConfig(max_episodes=10, warmup_steps=100, batch_size=8, early_stop_return=-50.0, early_stop_window=5)
    agent = DDPGAgent(cfg, NetworkConfig())
    report = Trainer(env_pass, agent, cfg, max_steps_per_episode=1).train()
    assert report.early_stopped is True
    assert report.n_episodes == 5

    env_fail = FakeFlightEnv(env_cfg, max_steps=1, step_reward=-51.0)
    agent2 = DDPGAgent(cfg, NetworkConfig())
    report2 = Trainer(env_fail, agent2, cfg, max_steps_per_episode=1).train()
    assert report2.early_stopped is False
    assert report2.n_episodes == 10


def test_trainer_smoke(tmp_path):
    env = FakeFlightEnv(max_steps=5)
    cfg = DDPGConfig(max_episodes=3, warmup_steps=2, batch_size=4, replay_capacity=100, seed=7)
    agent = DDPGAgent(cfg, NetworkConfig())
    report = Trainer(
        env,
        agent,
        cfg,
        noise_cfg=NoiseConfig(seed=7),
        out_dir=tmp_path,
        config_snapshot={"seed": 7},
        max_steps_per_episode=5,
    ).train()
    assert report.n_episodes == 3
    assert len(report.returns) == 3
    assert len(report.update_history) > 0
    assert (tmp_path / "returns.npy").exists()
    assert (tmp_path / "config_snapshot.yaml").exists()
    assert (tmp_path / "checkpoints" / "best.pt").exists()
    assert (tmp_path / "checkpoints" / "latest.pt").exists()


def test_ddpg_act_physical_and_export_policy(tmp_path):
    agent = DDPGAgent(DDPGConfig(seed=3), NetworkConfig())
    obs = np.linspace(-0.5, 0.5, 13, dtype=np.float32)
    phys = agent.act_physical(obs)
    assert phys.shape == (4,)
    assert np.all(phys >= ACT_LOW) and np.all(phys <= ACT_HIGH)

    ckpt = tmp_path / "policy.pt"
    save_checkpoint(ckpt, agent, {"episode": 1})
    frozen = export_policy(ckpt)
    assert isinstance(frozen, FrozenPolicy)
    assert isinstance(frozen, DeterministicPolicyProtocol)
    torch.testing.assert_close(
        torch.as_tensor(frozen.act(obs)), torch.as_tensor(agent.act(obs, deterministic=True))
    )
    np.testing.assert_allclose(frozen.act_physical(obs), phys, atol=1e-7)
    assert all(not p.requires_grad for p in frozen.actor.parameters())


def test_p1_01_nan_guard_in_replay_and_bellman():
    from rlc4aircraft.agents.replay_buffer import ReplayBuffer, Transition

    buf = ReplayBuffer(16, 13, 4)
    obs = np.zeros(13, dtype=np.float32)
    act = np.zeros(4, dtype=np.float32)
    nan_obs = np.full(13, np.nan, dtype=np.float32)
    with pytest.raises(ValueError, match="non-finite"):
        buf.push(obs, act, -1.0, nan_obs, True, 1)
    with pytest.raises(ValueError, match="non-finite"):
        buf.push(obs, act, float("nan"), obs, True, 1)

    # Even if a terminated row carries NaN next_obs in a mixed batch, Bellman target stays finite.
    agent = DDPGAgent(DDPGConfig(seed=1), NetworkConfig())
    batch = Transition(
        obs=np.zeros((2, 13), dtype=np.float32),
        action_norm=np.zeros((2, 4), dtype=np.float32),
        reward=np.array([-1000.0, -5.0], dtype=np.float32),
        next_obs=np.vstack([nan_obs, obs]),
        terminated=np.array([True, False], dtype=np.bool_),
        episode_id=np.array([1, 1], dtype=np.int64),
    )
    target = agent._target(batch)
    assert torch.isfinite(target).all()
    assert float(target[0, 0]) == pytest.approx(-1000.0)


def test_p2_01_and_p2_04_env_guards():
    from rlc4aircraft.env.jsbsim_env import JSBSimFlightEnv

    bad_cfg = replace(EnvConfig(), termination=replace(EnvConfig().termination, control_dt_s=0.0, substeps=0))
    with pytest.raises(ValueError, match="positive"):
        JSBSimFlightEnv(bad_cfg)

    env_cfg = replace(EnvConfig(), observation=replace(EnvConfig().observation, wrap_heading=False))
    env = JSBSimFlightEnv(env_cfg)
    tel = FakeFlightEnv().reset(seed=0)[1]["telemetry"]
    tel = replace(tel, psi_rad=np.radians(359.0))
    cmd = replace(env.config.command.as_command(), psi_c_rad=np.radians(1.0))
    errs = env._compute_errors(tel, cmd)
    assert np.degrees(errs.eps_psi_rad) == pytest.approx(2.0, abs=1e-6)


def test_trainer_eval_fn_selects_best_checkpoint(tmp_path):
    env = FakeFlightEnv(max_steps=5)
    cfg = DDPGConfig(
        max_episodes=4, warmup_steps=2, batch_size=4, replay_capacity=100, eval_interval=2, seed=11
    )
    agent = DDPGAgent(cfg, NetworkConfig(actor_hidden=(16,), critic_hidden=(16,)))
    scores = iter([-500.0, -120.0])
    calls = []

    def fake_eval(_agent):
        val = next(scores)
        calls.append(val)
        return val

    report = Trainer(
        env, agent, cfg, noise_cfg=NoiseConfig(seed=11), out_dir=tmp_path, max_steps_per_episode=5, eval_fn=fake_eval
    ).train()
    assert calls == [-500.0, -120.0]
    assert report.best_checkpoint is not None and report.best_checkpoint.exists()
    _, meta = __import__("rlc4aircraft.agents.checkpoint", fromlist=["load_checkpoint"]).load_checkpoint(
        report.best_checkpoint
    )
    assert meta["eval_return"] == pytest.approx(-120.0)
    assert meta["episode"] == 4
