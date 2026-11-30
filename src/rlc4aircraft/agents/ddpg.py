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
            self.critic2: Critic | None = Critic(obs_dim, act_dim, net_cfg) if ddpg_cfg.twin_critic else None
        modules = (self.actor, self.critic, self.critic2) if self.critic2 is not None else (self.actor, self.critic)
        self.param_count = sum(p.numel() for m in modules for p in m.parameters())
        self.device = resolve_device(ddpg_cfg.device, self.param_count)
        self.actor.to(self.device)
        self.critic.to(self.device)
        self.target_actor = deepcopy(self.actor).requires_grad_(False)
        self.target_critic = deepcopy(self.critic).requires_grad_(False)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=ddpg_cfg.actor_lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=ddpg_cfg.critic_lr)
        if self.critic2 is not None:
            self.critic2.to(self.device)
            self.target_critic2: Critic | None = deepcopy(self.critic2).requires_grad_(False)
            self.critic2_optimizer: torch.optim.Adam | None = torch.optim.Adam(
                self.critic2.parameters(), lr=ddpg_cfg.critic_lr
            )
        else:
            self.target_critic2 = None
            self.critic2_optimizer = None
        self.noise_sigma: float | None = None
        self._update_count: int = 0
        self._last_actor_loss: float = 0.0
        self._last_actor_norm: float = 0.0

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
        reward = self._tensor(batch.reward).reshape(-1, 1) * self.cfg.reward_scale
        terminated = torch.as_tensor(batch.terminated, device=self.device, dtype=torch.bool).reshape(-1)
        target = reward.clone()
        alive = ~terminated
        if alive.any():
            next_obs = self._tensor(batch.next_obs)[alive]
            next_act = self.target_actor(next_obs)
            if self.cfg.target_noise_std > 0.0:
                eps = torch.randn_like(next_act) * self.cfg.target_noise_std
                if self.cfg.target_noise_clip > 0.0:
                    eps = eps.clamp(-self.cfg.target_noise_clip, self.cfg.target_noise_clip)
                next_act = (next_act + eps).clamp(-1.0, 1.0)
            next_q = self.target_critic(next_obs, next_act)
            if self.target_critic2 is not None:
                next_q = torch.minimum(next_q, self.target_critic2(next_obs, next_act))
            target[alive] = reward[alive] + self.cfg.gamma * next_q
        return target

    def update(self, batch: Transition) -> dict[str, float]:
        self._update_count += 1
        obs = self._tensor(batch.obs)
        act = self._tensor(batch.action_norm)
        target = self._target(batch)
        q = self.critic(obs, act)
        critic_loss = F.mse_loss(q, target)
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        critic_norm = nn.utils.clip_grad_norm_(self.critic.parameters(), self.cfg.grad_clip_norm)
        self.critic_optimizer.step()

        if self.critic2 is not None and self.critic2_optimizer is not None:
            q2 = self.critic2(obs, act)
            critic2_loss = F.mse_loss(q2, target)
            self.critic2_optimizer.zero_grad(set_to_none=True)
            critic2_loss.backward()
            nn.utils.clip_grad_norm_(self.critic2.parameters(), self.cfg.grad_clip_norm)
            self.critic2_optimizer.step()

        delay = max(1, self.cfg.actor_update_delay)
        if self._update_count % delay == 0:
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
            self._last_actor_loss = stats[1]
            self._last_actor_norm = stats[3]
        else:
            c_loss, q_mean, c_norm = torch.stack(
                [critic_loss.detach(), q.detach().mean(), critic_norm]
            ).tolist()
            stats = [c_loss, self._last_actor_loss, q_mean, self._last_actor_norm, c_norm]
        keys = ("critic_loss", "actor_loss", "q_mean", "grad_norm_actor", "grad_norm_critic")
        return dict(zip(keys, stats, strict=True))

    @torch.no_grad()
    def soft_update(self) -> None:
        pairs = [(self.actor, self.target_actor), (self.critic, self.target_critic)]
        if self.critic2 is not None and self.target_critic2 is not None:
            pairs.append((self.critic2, self.target_critic2))
        for online, target in pairs:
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
