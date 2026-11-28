"""Atomic training snapshots for the normalized-action optimizer."""

from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from rlc4aircraft.agents.ddpg import DDPGAgent
from rlc4aircraft.contracts import DDPGConfig, NetworkConfig

_STATEFUL = ("actor", "critic", "target_actor", "target_critic", "actor_optimizer", "critic_optimizer")


def save_checkpoint(path: str | Path, agent: DDPGAgent, meta: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    snapshot = {
        "ddpg": asdict(agent.cfg),
        "network": asdict(agent.net_cfg),
        "obs_dim": agent.obs_dim,
        "act_dim": agent.act_dim,
        "noise_sigma": meta.get("noise_sigma", agent.noise_sigma),
        "meta": meta,
        "state": {name: getattr(agent, name).state_dict() for name in _STATEFUL},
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
    agent = DDPGAgent(
        DDPGConfig(**snapshot["ddpg"]),
        NetworkConfig(**snapshot["network"]),
        snapshot["obs_dim"],
        snapshot["act_dim"],
    )
    for name in _STATEFUL:
        getattr(agent, name).load_state_dict(snapshot["state"][name])
    agent.noise_sigma = snapshot["noise_sigma"]
    return agent, snapshot["meta"]
