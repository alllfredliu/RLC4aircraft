"""DDPG optimization on batches of normalized continuous actions."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from rlc4aircraft.agents.networks import Actor, Critic
from rlc4aircraft.agents.replay_buffer import Transition
from rlc4aircraft.contracts import (
    DDPGConfig,
    DeterministicPolicyProtocol,
    NetworkConfig,
    NoiseProtocol,
    map_action_norm_to_physical,
)


def resolve_device(device: str, param_count: int) -> str:
    if device == "auto":
        return "mps" if param_count >= 1_000_000 and torch.backends.mps.is_available() else "cpu"
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Requested MPS device is unavailable")
    if device not in {"cpu", "mps"}:
        raise ValueError(f"Unknown device {device!r}")
    return device


class DDPGAgent:
    def __init__(self, ddpg_cfg: DDPGConfig, net_cfg: NetworkConfig, obs_dim: int = 13, act_dim: int = 4):
        self.cfg, self.net_cfg = ddpg_cfg, net_cfg
        self.obs_dim, self.act_dim = obs_dim, act_dim
        torch.set_num_threads(ddpg_cfg.torch_num_threads)
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(ddpg_cfg.seed)
            self.actor = Actor(obs_dim, act_dim, net_cfg)
            self.critic = Critic(obs_dim, act_dim, net_cfg)
        self.param_count = sum(p.numel() for m in (self.actor, self.critic) for p in m.parameters())
        self.device = resolve_device(ddpg_cfg.device, self.param_count)
        self.actor.to(self.device)
        self.critic.to(self.device)
        self.target_actor = deepcopy(self.actor).requires_grad_(False)
        self.target_critic = deepcopy(self.critic).requires_grad_(False)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=ddpg_cfg.actor_lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=ddpg_cfg.critic_lr)
        self.noise_sigma: float | None = None

    @torch.no_grad()
    def act(
        self, obs: np.ndarray, noise: NoiseProtocol | None = None, deterministic: bool = True
    ) -> np.ndarray:
        action = self.actor(self._tensor(obs)).cpu().numpy()
        if noise is not None and not deterministic:
            action = np.clip(action + noise.sample(), -1, 1).astype(np.float32)
            self.noise_sigma = noise.sigma
        return action

    @torch.no_grad()
    def act_physical(
        self, obs: np.ndarray, noise: NoiseProtocol | None = None, deterministic: bool = True
    ) -> np.ndarray:
        a_norm = self.act(obs, noise=noise, deterministic=deterministic)
        return map_action_norm_to_physical(a_norm)

    def _tensor(self, array: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(array, device=self.device, dtype=torch.float32)

    @torch.no_grad()
    def _target(self, batch: Transition) -> torch.Tensor:
        reward = self._tensor(batch.reward).reshape(-1, 1)
        terminated = torch.as_tensor(batch.terminated, device=self.device, dtype=torch.bool).reshape(-1)
        target = reward.clone()
        alive = ~terminated
        if alive.any():
            next_obs = self._tensor(batch.next_obs)[alive]
            next_q = self.target_critic(next_obs, self.target_actor(next_obs))
            target[alive] = reward[alive] + self.cfg.gamma * next_q
        return target

    def update(self, batch: Transition) -> dict[str, float]:
        obs = self._tensor(batch.obs)
        q = self.critic(obs, self._tensor(batch.action_norm))
        critic_loss = F.mse_loss(q, self._target(batch))
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        critic_norm = nn.utils.clip_grad_norm_(self.critic.parameters(), self.cfg.grad_clip_norm)
        self.critic_optimizer.step()

        self.critic.requires_grad_(False)
        try:
            actor_loss = -self.critic(obs, self.actor(obs)).mean()
            self.actor_optimizer.zero_grad(set_to_none=True)
            actor_loss.backward()
            actor_norm = nn.utils.clip_grad_norm_(self.actor.parameters(), self.cfg.grad_clip_norm)
            self.actor_optimizer.step()
        finally:
            self.critic.requires_grad_(True)
        self.soft_update()
        # PyTorch returns the pre-clipping norms. Transfer all scalars together.
        stats = torch.stack(
            [critic_loss.detach(), actor_loss.detach(), q.detach().mean(), actor_norm, critic_norm]
        ).tolist()
        keys = ("critic_loss", "actor_loss", "q_mean", "grad_norm_actor", "grad_norm_critic")
        return dict(zip(keys, stats, strict=True))

    @torch.no_grad()
    def soft_update(self) -> None:
        for online, target in ((self.actor, self.target_actor), (self.critic, self.target_critic)):
            for src, dst in zip(online.parameters(), target.parameters(), strict=True):
                dst.lerp_(src, self.cfg.polyak_tau)

    def save(self, path: str | Path, meta: dict | None = None) -> None:
        from rlc4aircraft.agents.checkpoint import save_checkpoint

        save_checkpoint(path, self, meta or {})

    @classmethod
    def load(cls, path: str | Path) -> "DDPGAgent":
        from rlc4aircraft.agents.checkpoint import load_checkpoint

        agent, _ = load_checkpoint(path)
        return agent


assert issubclass(DDPGAgent, DeterministicPolicyProtocol)
