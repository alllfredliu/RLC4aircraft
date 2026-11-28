"""Fully connected actor and critic for continuous, normalized actions."""

import torch
from torch import nn

from rlc4aircraft.contracts import NetworkConfig

_DEFAULT_CONFIG = NetworkConfig()


def init_output_layer(layer: nn.Linear, bound: float = 3e-3) -> None:
    nn.init.uniform_(layer.weight, -bound, bound)
    nn.init.uniform_(layer.bias, -bound, bound)


def _mlp(inputs: int, hidden: tuple[int, ...], outputs: int, cfg: NetworkConfig) -> nn.Sequential:
    activation = {"relu": nn.ReLU, "tanh": nn.Tanh, "elu": nn.ELU}[cfg.activation]
    layers = []
    for width in hidden:
        layers.extend([nn.Linear(inputs, width), activation()])
        inputs = width
    head = nn.Linear(inputs, outputs)
    init_output_layer(head, cfg.out_init_bound)
    return nn.Sequential(*layers, head)


class Actor(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, cfg: NetworkConfig = _DEFAULT_CONFIG):
        super().__init__()
        if not 0 <= cfg.out_squash < 1:
            raise ValueError("out_squash must be in [0, 1)")
        self.net = _mlp(obs_dim, cfg.actor_hidden, act_dim, cfg)
        self.bound = 1 - cfg.out_squash

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs).tanh().clamp(-self.bound, self.bound)


class Critic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, cfg: NetworkConfig = _DEFAULT_CONFIG):
        super().__init__()
        self.net = _mlp(obs_dim + act_dim, cfg.critic_hidden, 1, cfg)

    def forward(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([obs, action], dim=-1))


build_actor = Actor
build_critic = Critic
