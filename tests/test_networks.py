import numpy as np
import torch

from rlc4aircraft.agents.networks import Actor, Critic
from rlc4aircraft.contracts import ACT_HIGH, ACT_LOW, map_action_norm_to_physical


def test_actor_shape():
    actor = Actor(13, 4)
    assert actor(torch.zeros(16, 13)).shape == (16, 4)
    assert 120_000 < sum(p.numel() for p in actor.parameters()) < 145_000


@torch.no_grad()
def test_actor_output_range():
    actor = Actor(13, 4)
    obs = torch.randn(10_000, 13, generator=torch.Generator().manual_seed(7))
    actions = actor(obs * 1e5).numpy()
    assert np.all(np.abs(actions) < 1)
    physical = np.stack([map_action_norm_to_physical(action) for action in actions])
    assert np.all((physical >= ACT_LOW) & (physical <= ACT_HIGH))


def test_critic_shape():
    critic = Critic(13, 4)
    seen = []
    critic.net[0].register_forward_pre_hook(lambda layer, args: seen.append(args[0]))
    obs, action = torch.randn(7, 13), torch.randn(7, 4)
    action[0].zero_()
    assert critic(obs, action).shape == (7, 1)
    torch.testing.assert_close(seen[0], torch.cat([obs, action], dim=-1))


def test_output_layer_small_init():
    actor, critic = Actor(13, 4), Critic(13, 4)
    for model in (actor, critic):
        for p in model.net[-1].parameters():
            assert torch.all(p.abs() <= 0.003)
    assert torch.all(actor(torch.zeros(1, 13)).abs() < 0.02)
