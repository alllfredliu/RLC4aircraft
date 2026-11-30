from dataclasses import replace

import numpy as np
import pytest
import torch

from rlc4aircraft.agents.checkpoint import load_checkpoint, save_checkpoint
from rlc4aircraft.agents.ddpg import DDPGAgent, resolve_device
from rlc4aircraft.agents.replay_buffer import Transition
from rlc4aircraft.contracts import DDPGConfig, NetworkConfig


@pytest.fixture
def agent():
    return DDPGAgent(DDPGConfig(polyak_tau=0.1), NetworkConfig(actor_hidden=(16,), critic_hidden=(16,)))


@pytest.fixture
def batch():
    rng = np.random.default_rng(42)
    return Transition(
        rng.normal(size=(32, 13)),
        rng.uniform(-1, 1, (32, 4)),
        rng.normal(size=32),
        rng.normal(size=(32, 13)),
        np.arange(32) % 2 == 0,
        np.arange(32),
    )


def test_grad_clip_is_one(agent, batch):
    with torch.no_grad():
        agent.critic.net[0].weight.fill_(2)
        agent.critic.net[0].bias.fill_(10)
        agent.critic.net[-1].weight.fill_(100)
    stats = agent.update(replace(batch, reward=batch.reward * 1e5))
    for name in ("actor", "critic"):
        assert stats[f"grad_norm_{name}"] > 1
        params = getattr(agent, name).parameters()
        norm = torch.cat([p.grad.flatten() for p in params]).norm().item()
        assert norm == pytest.approx(1, abs=1e-5)


def test_polyak_direction(agent):
    with torch.no_grad():
        for online, target in ((agent.actor, agent.target_actor), (agent.critic, agent.target_critic)):
            for p in online.parameters():
                p.fill_(1)
            for p in target.parameters():
                p.zero_()
    agent.soft_update()
    for target in (agent.target_actor, agent.target_critic):
        assert all(torch.all(p == 0.1) for p in target.parameters())
    for _ in range(100):
        agent.soft_update()
    for target in (agent.target_actor, agent.target_critic):
        assert all(torch.all(p > 0.99) for p in target.parameters())


def test_bellman_mask_on_terminated(agent, batch):
    with torch.no_grad():
        agent.target_critic.net[-1].weight.zero_()
        agent.target_critic.net[-1].bias.fill_(100)
    batch = replace(batch, reward=np.full_like(batch.reward, -1))
    np.testing.assert_array_equal(agent._target(batch).flatten(), np.where(batch.terminated, -1, 98))


def test_checkpoint_roundtrip(agent, batch, tmp_path):
    for _ in range(20):
        agent.update(batch)
    agent.noise_sigma = 0.123
    path = tmp_path / "latest.pt"
    save_checkpoint(path, agent, {"updates": 20})
    restored, meta = load_checkpoint(path)
    assert meta == {"updates": 20}
    assert restored.noise_sigma == agent.noise_sigma
    assert restored.cfg == agent.cfg and restored.net_cfg == agent.net_cfg
    assert torch.equal(torch.tensor(agent.act(batch.obs[0])), torch.tensor(restored.act(batch.obs[0])))
    for name in ("target_actor", "target_critic", "actor_optimizer", "critic_optimizer"):
        torch.testing.assert_close(
            getattr(restored, name).state_dict(), getattr(agent, name).state_dict(), rtol=0, atol=0
        )
    assert restored.update(batch) == agent.update(batch)
    np.testing.assert_array_equal(agent.act(batch.obs[0]), restored.act(batch.obs[0]))


def test_update_return_stats(agent, batch):
    stats = agent.update(batch)
    assert set(stats) == {"critic_loss", "actor_loss", "q_mean", "grad_norm_actor", "grad_norm_critic"}
    assert all(isinstance(v, float) and np.isfinite(v) for v in stats.values())


def test_device_resolution():
    assert resolve_device("auto", 999_999) == "cpu"


def test_ddpg_reward_scale_delay_and_target_smoothing(batch, tmp_path):
    cfg = DDPGConfig(
        polyak_tau=0.1,
        reward_scale=0.05,
        actor_update_delay=2,
        target_noise_std=0.05,
        target_noise_clip=0.1,
        twin_critic=True,
        seed=5,
    )
    ag = DDPGAgent(cfg, NetworkConfig(actor_hidden=(16,), critic_hidden=(16,)))
    assert ag.critic2 is not None and ag.target_critic2 is not None
    w0 = ag.actor.net[0].weight.detach().clone()
    s1 = ag.update(batch)
    # Step 1: delayed actor must NOT have updated yet.
    assert torch.equal(ag.actor.net[0].weight, w0)
    assert np.isfinite(s1["critic_loss"])
    s2 = ag.update(batch)
    # Step 2: actor updates on delay boundary.
    assert not torch.equal(ag.actor.net[0].weight, w0)
    assert np.isfinite(s2["actor_loss"])
    # Terminated rows use scaled reward.
    term_batch = replace(batch, reward=np.full_like(batch.reward, -100.0), terminated=np.ones(32, dtype=bool))
    np.testing.assert_allclose(ag._target(term_batch).flatten().numpy(), -5.0, atol=1e-5)
    # Twin-critic checkpoint round-trip preserves critic2 weights.
    ckpt = tmp_path / "twin.pt"
    save_checkpoint(ckpt, ag, {"ep": 2})
    restored, meta = load_checkpoint(ckpt)
    assert meta == {"ep": 2} and restored.critic2 is not None
    torch.testing.assert_close(restored.critic2.state_dict(), ag.critic2.state_dict(), rtol=0, atol=0)
