"""Measure single-observation inference and batch DDPG update latency."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from rlc4aircraft.agents.ddpg import DDPGAgent
from rlc4aircraft.agents.replay_buffer import Transition
from rlc4aircraft.contracts import DDPGConfig, NetworkConfig


def measure(device: str, batch: Transition) -> dict:
    agent = DDPGAgent(DDPGConfig(device=device), NetworkConfig())
    obs = batch.obs[0]
    for _ in range(10):
        agent.act(obs)
        agent.update(batch)

    def timer() -> float:
        if device == "mps":
            torch.mps.synchronize()
        return perf_counter()

    start = timer()
    for _ in range(200):
        agent.update(batch)
    update_ms = (timer() - start) * 1000 / 200
    start = timer()
    for _ in range(2000):
        agent.act(obs)
    act_us = (timer() - start) * 1e6 / 2000
    return {"available": True, "params": agent.param_count, "update_ms": update_ms, "act_us": act_us}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("artifacts/probe/bench_device.json"))
    args = parser.parse_args()
    rng = np.random.default_rng(0)
    batch = Transition(
        rng.standard_normal((256, 13), dtype=np.float32),
        rng.uniform(-1, 1, (256, 4)).astype(np.float32),
        rng.standard_normal(256, dtype=np.float32),
        rng.standard_normal((256, 13), dtype=np.float32),
        rng.random(256) < 0.1,
        np.arange(256),
    )
    cpu = measure("cpu", batch)
    results = {"cpu": cpu}
    if torch.backends.mps.is_available():
        results["mps"] = measure("mps", batch)
    else:
        results["mps"] = {"available": False, "params": cpu["params"], "update_ms": None, "act_us": None}
    recommended = min(
        (d for d, row in results.items() if row["available"]),
        key=lambda d: results[d]["update_ms"] + results[d]["act_us"] / 1000,
    )
    results["recommended_device"] = recommended
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Recommended device for one update and one action per step: {recommended}")


if __name__ == "__main__":
    main()
