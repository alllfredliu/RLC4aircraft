"""Train the DDPG flight controller on JSBSim F-16 (or FakeFlightEnv with --smoke)."""

from __future__ import annotations

import argparse
import importlib.util
import math
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path

from rlc4aircraft.agents.ddpg import DDPGAgent
from rlc4aircraft.config import (
    build_ddpg_config,
    build_env_config,
    build_network_config,
    build_noise_config,
    load_config,
)
from rlc4aircraft.training.trainer import Trainer

ROOT = Path(__file__).resolve().parents[1]


def _build_smoke_env(env_cfg):
    spec = importlib.util.spec_from_file_location("train_smoke_fixture", ROOT / "tests/conftest.py")
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module.FakeFlightEnv(env_cfg)


def _build_eval_fn(env_cfg):
    """Deterministic multi-IC validation suite covering both dives and climbs across 4 headings."""
    from rlc4aircraft.env.jsbsim_env import JSBSimFlightEnv

    cases = (
        (30_000.0, 95.0, 750.0),
        (30_000.0, 265.0, 750.0),
        (22_000.0, 170.0, 750.0),
        (22_000.0, 190.0, 750.0),
    )

    def _evaluate(agent: DDPGAgent) -> float:
        total = 0.0
        for h_ft, psi_deg, u_fps in cases:
            ic = replace(
                env_cfg.ic,
                h_ft=h_ft,
                u_fps=u_fps,
                psi_rad=math.radians(psi_deg),
                randomize_psi=False,
                h_range_ft=None,
                u_range_fps=None,
            )
            eval_env = JSBSimFlightEnv(replace(env_cfg, ic=ic))
            try:
                obs, _ = eval_env.reset(seed=0)
                ep_ret = 0.0
                for _ in range(env_cfg.termination.max_steps):
                    a_phys = agent.act_physical(obs, deterministic=True)
                    obs, rew, term, trunc, _ = eval_env.step(a_phys)
                    ep_ret += float(rew)
                    if term or trunc:
                        break
                total += ep_ret
            finally:
                eval_env.close()
        return total / len(cases)

    return _evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/train_baseline.yaml")
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--warmup-override", type=int, default=None)
    parser.add_argument("--batch-size-override", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default=None)
    parser.add_argument("--smoke", action="store_true", help="Use FakeFlightEnv without loading JSBSim")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    raw = load_config(args.config)
    env_cfg = build_env_config(raw)
    ddpg_cfg = build_ddpg_config(raw)
    net_cfg = build_network_config(raw)
    noise_cfg = build_noise_config(raw)

    if args.max_episodes is not None:
        ddpg_cfg = replace(ddpg_cfg, max_episodes=args.max_episodes)
    if args.warmup_override is not None:
        ddpg_cfg = replace(ddpg_cfg, warmup_steps=args.warmup_override)
    if args.batch_size_override is not None:
        ddpg_cfg = replace(ddpg_cfg, batch_size=args.batch_size_override)
    if args.seed is not None:
        ddpg_cfg = replace(ddpg_cfg, seed=args.seed)
    if args.device is not None:
        ddpg_cfg = replace(ddpg_cfg, device=args.device)

    out_dir = args.out
    if out_dir is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = Path("artifacts/runs") / stamp

    if args.smoke:
        env = _build_smoke_env(env_cfg)
    else:
        from rlc4aircraft.env.jsbsim_env import JSBSimFlightEnv

        env = JSBSimFlightEnv(env_cfg)

    run_source = "mock" if args.smoke else "simulation"
    effective_snapshot = dict(raw)
    effective_snapshot["ddpg"] = asdict(ddpg_cfg)
    effective_snapshot["run_source"] = run_source

    agent = DDPGAgent(ddpg_cfg, net_cfg, obs_dim=env.observation_dim, act_dim=env.action_dim)
    eval_fn = None if args.smoke or ddpg_cfg.eval_interval <= 0 else _build_eval_fn(env_cfg)
    trainer = Trainer(
        env,
        agent,
        ddpg_cfg,
        noise_cfg=noise_cfg,
        out_dir=out_dir,
        config_snapshot=effective_snapshot,
        run_source=run_source,
        eval_fn=eval_fn,
    )
    try:
        report = trainer.train()
    finally:
        env.close()

    print(
        f"Training complete ({'smoke' if args.smoke else 'jsbsim'}): "
        f"{report.n_episodes} episodes, {report.total_steps} steps, "
        f"best_return={report.best_return:.2f}, updates={len(report.update_history)}, "
        f"early_stopped={report.early_stopped}, out={out_dir}"
    )


if __name__ == "__main__":
    main()
