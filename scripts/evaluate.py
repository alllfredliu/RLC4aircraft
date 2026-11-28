"""Evaluate one frozen policy on Scenarios 1-4."""

import argparse
import importlib.util
import math
from dataclasses import replace
from pathlib import Path

import numpy as np

from rlc4aircraft.config import build_env_config, load_config
from rlc4aircraft.contracts import ACTION_DIM, OBS_DIM, map_action_norm_to_physical
from rlc4aircraft.scenarios.base import HeadingAltitudeScenario, ScenarioConfig, run_scenario, save_result
from rlc4aircraft.scenarios.noise import SensorNoiseInjector
from rlc4aircraft.scenarios.prey_chaser import (
    ChaserConfig,
    EngagementMetricsConfig,
    PreyChaserScenario,
)
from rlc4aircraft.scenarios.step_noise import StepScenario
from rlc4aircraft.scenarios.waypoints import WaypointGenerator, WaypointScenario

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = {
    1: "scenario1_heading_alt.yaml",
    2: "scenario2_waypoints.yaml",
    3: "scenario3_step_noise.yaml",
    4: "scenario4_prey_chaser.yaml",
}


class RandomPolicy:
    """Seeded, randomly initialized policy; parameters stay fixed across episodes."""

    def __init__(self, seed):
        rng = np.random.default_rng(seed)
        self.weight = rng.normal(0, 1 / np.sqrt(OBS_DIM), (ACTION_DIM, OBS_DIM))
        self.bias = rng.normal(0, 0.1, ACTION_DIM)

    def act(self, obs, *, deterministic=True):
        del deterministic
        return np.tanh(self.weight @ obs + self.bias)

    def act_physical(self, obs):
        return map_action_norm_to_physical(self.act(obs))


def load_policy(checkpoint, random_policy, dry_run, seed):
    if dry_run or random_policy:
        return RandomPolicy(seed)
    if checkpoint is None:
        raise ValueError("specify --checkpoint, --random-policy or --dry-run")
    from rlc4aircraft.agents.checkpoint import export_policy

    return export_policy(checkpoint)


def build_task(raw):
    env = build_env_config(raw)
    cfg = raw.get("scenario", {})
    name = cfg.get("name", "scenario1")
    duration = cfg.get(
        "duration_s",
        255.0 if name in ("scenario2", "scenario4") else env.termination.max_steps * env.termination.control_dt_s,
    )
    scenario_cfg = ScenarioConfig(name, duration)
    term = replace(env.termination, max_steps=math.ceil(duration / env.termination.control_dt_s))
    env = replace(env, termination=term)
    if name == "scenario1":
        if "psi0_random" in cfg:
            ic = replace(env.ic, randomize_psi=cfg["psi0_random"])
            if "psi0_deg" in cfg:
                ic = replace(ic, psi_rad=math.radians(cfg["psi0_deg"]))
            env = replace(env, ic=ic)
        task = HeadingAltitudeScenario(env.command.as_command(), scenario_cfg)
    elif name == "scenario2":
        random_cfg = dict(cfg.get("random", {}))
        enabled = random_cfg.pop("enabled", False)
        route_seed = random_cfg.pop("seed", None)
        task = WaypointScenario(
            None if enabled else WaypointGenerator.fixed(cfg["fixed_waypoints"]),
            generator=WaypointGenerator(**random_cfg) if enabled else None,
            switch_radius_m=cfg["switch_radius_m"],
            seed=route_seed,
            config=scenario_cfg,
        )
    elif name == "scenario3":
        noise = dict(cfg["sensor_noise"])
        enabled = noise.pop("enabled", True)
        injector = SensorNoiseInjector(noise.pop("seed", 12345), {k: v["var"] for k, v in noise.items()})
        steps = [(s["t0"], s["t1"], s["h_c_m"], s["psi_c_deg"]) for s in cfg["steps"]]
        task = StepScenario(steps, noise=injector, enabled=enabled, config=scenario_cfg)
    elif name == "scenario4":
        chaser = ChaserConfig(**cfg.get("chaser", {}))
        metrics = EngagementMetricsConfig(**cfg.get("metrics", {}))
        waypoints = (
            WaypointGenerator.fixed(cfg["fixed_waypoints"])
            if "fixed_waypoints" in cfg
            else WaypointGenerator.fixed()
        )
        task = PreyChaserScenario(
            waypoints=waypoints,
            switch_radius_m=cfg.get("switch_radius_m", 800.0),
            prey_psi0_deg=cfg.get("prey_psi0_deg", 0.0),
            chaser_cfg=chaser,
            metrics_cfg=metrics,
            config=scenario_cfg,
        )
    else:
        raise ValueError(f"Unsupported scenario: {name}")
    return env, task


def _mock_environment(config):
    spec = importlib.util.spec_from_file_location("scenario_smoke_fixture", ROOT / "tests/conftest.py")
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module.FakeFlightEnv(config)


def _mock_reward(errors):
    return -(
        abs(errors.eps_h_ft) / 2000
        + abs(errors.eps_psi_rad)
        + abs(errors.eps_phi_rad)
        + abs(errors.eps_theta_rad)
    )


def evaluate(raw, policy, *, dry_run, seed, out):
    config, task = build_task(raw)
    source = "mock" if dry_run else "simulation"

    if isinstance(task, PreyChaserScenario):
        if dry_run:
            env_factory = _mock_environment
        else:
            from rlc4aircraft.env.jsbsim_env import JSBSimFlightEnv

            env_factory = JSBSimFlightEnv
        dual = task.run(
            env_factory,
            config,
            policy,
            seed=seed,
            max_steps=5 if dry_run else None,
            out=out,
        )
        print(
            f"scenario4 ({source}): {len(dual.prey.rewards)} steps, "
            f"min_range={dual.metrics['min_range_m']:.1f} m, {out}"
        )
        return dual

    reward_model = None
    if dry_run:
        env = _mock_environment(config)
        reward_model = _mock_reward
    else:
        from rlc4aircraft.env.jsbsim_env import JSBSimFlightEnv

        env = JSBSimFlightEnv(config)
    try:
        result = run_scenario(
            env, policy, task, seed=seed, reward_model=reward_model, max_steps=5 if dry_run else None
        )
    finally:
        env.close()
    result = replace(
        result,
        meta={
            **result.meta,
            "source": source,
            "policy": "random" if isinstance(policy, RandomPolicy) else "checkpoint",
        },
    )
    save_result(result, out)
    print(f"{result.name} ({source}): {len(result.rewards)} steps, return {result.rewards.sum():.2f}, {out}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / CONFIGS[1])
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--checkpoint", type=Path)
    group.add_argument("--random-policy", action="store_true")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("artifacts/runs/evaluation"))
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    raw = load_config(args.config)
    seed = raw.get("seed") or 0
    if not (args.random_policy or args.dry_run or args.checkpoint):
        parser.error("choose --checkpoint, --random-policy or --dry-run")
    policy = load_policy(args.checkpoint, args.random_policy, args.dry_run, seed)
    for i in range(args.episodes):
        out = args.out if args.episodes == 1 else args.out / f"episode{i + 1:04d}"
        evaluate(raw, policy, dry_run=args.dry_run, seed=seed + i, out=out)


if __name__ == "__main__":
    main()
