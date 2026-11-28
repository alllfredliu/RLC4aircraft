from dataclasses import replace

import numpy as np
import pytest
import torch

from rlc4aircraft.agents.ddpg import DDPGAgent
from rlc4aircraft.agents.noise import build_noise
from rlc4aircraft.contracts import (
    DDPGConfig,
    NetworkConfig,
    NoiseConfig,
    NoiseProtocol,
    map_action_norm_to_physical,
)


def test_noise_decay():
    for kind in ("gaussian", "ou"):
        cfg = NoiseConfig(kind=kind)
        noise, unclamped = build_noise(cfg), build_noise(replace(cfg, sigma_min=0))
        assert isinstance(noise, NoiseProtocol)
        for n in range(1, 433_351):
            noise.decay()
            unclamped.decay()
            # The crossing is at step 230257.358..., so the first clamped step is 230258.
            if n in (1, 100, 10000, 230_256, 230_257):
                assert noise.sigma == pytest.approx(0.2 * (1 - 1e-5) ** n, abs=1e-9, rel=0)
            if n in (230_258, 433_350):
                assert noise.sigma == cfg.sigma_min
        assert unclamped.sigma == pytest.approx(2.624e-3, abs=1e-6)
        noise.reset(np.random.default_rng(3))
        assert noise.sigma == cfg.sigma0


def test_ou_stationarity():
    noise = build_noise(NoiseConfig(seed=14))
    samples = np.stack([noise.sample() for _ in range(200_000)])
    np.testing.assert_allclose(samples.std(axis=0), 0.2, rtol=0.03)
    np.testing.assert_allclose(samples.mean(axis=0), 0, atol=0.01)


def test_noise_added_in_norm_space():
    agent = DDPGAgent(DDPGConfig(), NetworkConfig(actor_hidden=(8,), critic_hidden=(8,)))
    with torch.no_grad():
        agent.actor.net[-1].weight.zero_()
        agent.actor.net[-1].bias.fill_(-10)
    obs = np.zeros(13, np.float32)
    clean = agent.act(obs)
    cfg = NoiseConfig(kind="gaussian", seed=16)
    noise, reference = build_noise(cfg), build_noise(cfg)
    assert np.array_equal(agent.act(obs, noise), clean)
    for _ in range(32):
        action = agent.act(obs, noise, deterministic=False)
        np.testing.assert_allclose(action, np.clip(clean + reference.sample(), -1, 1), atol=1e-7)
        assert 0 <= map_action_norm_to_physical(action)[3] <= 1
