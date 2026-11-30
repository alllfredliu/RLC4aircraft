"""Atomic training snapshots and frozen deterministic policy export."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from rlc4aircraft.agents.ddpg import DDPGAgent
from rlc4aircraft.agents.networks import Actor
from rlc4aircraft.contracts import (
    DDPGConfig,
    DeterministicPolicyProtocol,
    NetworkConfig,
    map_action_norm_to_physical,
)

_STATEFUL = ("actor", "critic", "target_actor", "target_critic", "actor_optimizer", "critic_optimizer")
_OPTIONAL_STATEFUL = ("critic2", "target_critic2", "critic2_optimizer")


class FrozenPolicy:
    """Stateless, eval-mode frozen actor satisfying DeterministicPolicyProtocol."""

    def __init__(self, actor: Actor, *, device: str = "cpu") -> None:
        self.device = device
        self.actor = deepcopy(actor).to(device)
        self.actor.eval()
        self.actor.requires_grad_(False)

    @torch.no_grad()
    def act(self, obs: np.ndarray, *, deterministic: bool = True) -> np.ndarray:
        del deterministic
        tensor = torch.as_tensor(obs, device=self.device, dtype=torch.float32)
        return self.actor(tensor).cpu().numpy()

    @torch.no_grad()
    def act_physical(self, obs: np.ndarray) -> np.ndarray:
        return map_action_norm_to_physical(self.act(obs, deterministic=True))


assert issubclass(FrozenPolicy, DeterministicPolicyProtocol)


def save_checkpoint(path: str | Path, agent: DDPGAgent, meta: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {name: getattr(agent, name).state_dict() for name in _STATEFUL}
    for name in _OPTIONAL_STATEFUL:
        member = getattr(agent, name, None)
        if member is not None:
            state[name] = member.state_dict()
    snapshot = {
        "ddpg": asdict(agent.cfg),
        "network": asdict(agent.net_cfg),
        "obs_dim": agent.obs_dim,
        "act_dim": agent.act_dim,
        "noise_sigma": meta.get("noise_sigma", agent.noise_sigma),
        "meta": meta,
        "state": state,
    }
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
    try:
        torch.save(snapshot, tmp)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def load_checkpoint(path: str | Path) -> tuple[DDPGAgent, dict]:
    snapshot = torch.load(path, map_location="cpu", weights_only=True)
    ddpg_raw = dict(snapshot["ddpg"])
    net_raw = dict(snapshot["network"])
    if "actor_hidden" in net_raw:
        net_raw["actor_hidden"] = tuple(net_raw["actor_hidden"])
    if "critic_hidden" in net_raw:
        net_raw["critic_hidden"] = tuple(net_raw["critic_hidden"])
    agent = DDPGAgent(
        DDPGConfig(**ddpg_raw),
        NetworkConfig(**net_raw),
        snapshot["obs_dim"],
        snapshot["act_dim"],
    )
    for name in _STATEFUL:
        getattr(agent, name).load_state_dict(snapshot["state"][name])
    for name in _OPTIONAL_STATEFUL:
        member = getattr(agent, name, None)
        if member is not None and name in snapshot["state"]:
            member.load_state_dict(snapshot["state"][name])
    agent.noise_sigma = snapshot["noise_sigma"]
    return agent, snapshot["meta"]


def export_policy(path: str | Path, *, device: str = "cpu") -> FrozenPolicy:
    """Load a saved DDPG checkpoint and return a frozen deterministic policy."""
    agent, _ = load_checkpoint(path)
    return FrozenPolicy(agent.actor, device=device)
