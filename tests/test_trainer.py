"""Tests for Trainer, EarlyStop, FrozenPolicy export, and physical action mapping."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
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
