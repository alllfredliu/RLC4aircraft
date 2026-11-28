"""Policy rollouts and portable, column-oriented flight records."""

from __future__ import annotations

import json
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

from rlc4aircraft.contracts import (
    ACT_HIGH,
    ACT_LOW,
    AircraftTelemetry,
    Command,
    CommandHookProtocol,
    DeterministicPolicyProtocol,
    ErrorState,
    FlightEnvProtocol,
    ScenarioResult,
)


@dataclass(frozen=True)
class ScenarioConfig:
    name: str = "scenario1"
    duration_s: float = 30.0

    def __post_init__(self):
        if not np.isfinite(self.duration_s) or self.duration_s <= 0:
            raise ValueError("duration_s must be finite and positive")


class ScenarioBase(CommandHookProtocol):
    def __init__(self, config: ScenarioConfig):
        self.config = config

    def reset(self, telemetry, rng):
        pass

    def __call__(self, telemetry, step_index):
        raise NotImplementedError

    def observe(self, obs, info, env_config):
        return obs, info

    def metadata(self):
        return {}


class HeadingAltitudeScenario(ScenarioBase):
    def __init__(self, command=None, config=None):
        super().__init__(config or ScenarioConfig())
        self.command = command or Command(27000.0, 0.0)

    def __call__(self, telemetry, step_index):
        return self.command


def run_scenario(
    env: FlightEnvProtocol,
    policy: DeterministicPolicyProtocol,
    scenario: ScenarioBase,
    *,
    seed=None,
    max_steps=None,
    out=None,
    reward_model=None,
) -> ScenarioResult:
    """Record one post-step sample per applied action. The caller owns the environment.

    A custom environment may supply its shaping function as reward_model to evaluate
    noisy errors while retaining its original terminal penalties. With channel configs
    the default scorer is the repository reward model.
    """
    dt = env.config.termination.control_dt_s
    limit = int(np.ceil(scenario.config.duration_s / dt))
    if max_steps is not None:
        limit = min(limit, max_steps)
    if limit < 1:
        raise ValueError("rollout requires at least one step")

    env.set_command_hook(scenario)
    obs, info = env.reset(seed=seed)
    obs, info = scenario.observe(obs, info, env.config)
    if "sensor_telemetry" in info and reward_model is None and env.config.reward.channels:
        from rlc4aircraft.reward import build_reward

        reward_model = build_reward(env.config.reward)
    infos, actions, rewards = [], [], []
    total_reward = 0.0
    for _ in range(limit):
        action = np.asarray(policy.act_physical(obs), dtype=float)
        if action.shape != (4,) or not np.isfinite(action).all():
            raise ValueError("policy must return four finite physical controls")
        action = np.clip(action, ACT_LOW, ACT_HIGH)
        obs, reward, terminated, truncated, raw = env.step(action)
        obs, info = scenario.observe(obs, raw, env.config)
        if reward_model is not None and "sensor_telemetry" in info:
            if (
                env.config.reward.terminal_penalty_mode == "clamp_return"
                and info["termination_reason"] == "time_limit_fail"
            ):
                reward = env.config.reward.terminal_penalty - total_reward
            else:
                reward += reward_model(info["errors"]) - reward_model(raw["errors"])
        infos.append(dict(info, terminated=terminated, truncated=truncated))
        rewards.append(float(reward))
        total_reward += reward
        actions.append(action)
        if terminated or truncated or getattr(scenario, "completed", False):
            break
    telemetry = [i["telemetry"] for i in infos]
    result = ScenarioResult(
        name=scenario.config.name,
        sim_time_s=np.array([t.sim_time_s for t in telemetry]),
        telemetry=telemetry,
        actions=np.stack(actions),
        actions_norm=np.stack([i["action_norm"] for i in infos]),
        commands=[i["command"] for i in infos],
        rewards=np.asarray(rewards),
        infos=infos,
        meta={
            "seed": seed,
            "control_dt_s": dt,
            **scenario.metadata(),
            "reward_source": "sensor_errors"
            if reward_model and "sensor_telemetry" in infos[0]
            else "environment",
        },
    )
    if out is not None:
        save_result(result, out)
    return result


def _columns(rows, cls, prefix=""):
    return {prefix + f.name: np.array([getattr(row, f.name) for row in rows]) for f in fields(cls)}


def save_result(result: ScenarioResult, out):
    path = Path(out)
    path.mkdir(parents=True, exist_ok=True)
    info = result.infos
    columns = _columns(result.telemetry, AircraftTelemetry)
    columns.update(_columns(result.commands, Command, "cmd_"))
    columns.update(_columns([i["errors"] for i in info], ErrorState, "err_"))
    if "sensor_telemetry" in info[0]:
        columns.update(_columns([i["sensor_telemetry"] for i in info], AircraftTelemetry, "sensor_"))
    for key in ("step_index", "termination_reason", "terminated", "truncated"):
        columns[key] = np.array([i[key] for i in info])
    np.savez_compressed(path / "telemetry.npz", **columns, rewards=result.rewards)
    np.savez_compressed(path / "actions.npz", actions=result.actions, actions_norm=result.actions_norm)
    summary = {
        "name": result.name,
        "steps": len(info),
        "episode_return": float(result.rewards.sum()),
        "termination_reason": info[-1]["termination_reason"],
        "meta": dict(result.meta),
    }
    (path / "result.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


def load_result(path) -> ScenarioResult:
    path = Path(path)
    summary = json.loads((path / "result.json").read_text())
    n = summary["steps"]
    with np.load(path / "telemetry.npz", allow_pickle=False) as archive:
        data = dict(archive)
    with np.load(path / "actions.npz", allow_pickle=False) as archive:
        actions, norm = archive["actions"], archive["actions_norm"]
    if any(len(v) != n for v in data.values()) or actions.shape != (n, 4) or norm.shape != (n, 4):
        raise ValueError(f"Misaligned flight records in {path}")

    def rows(cls, prefix):
        columns = [data[prefix + f.name] for f in fields(cls)]
        return [cls(*values) for values in zip(*columns, strict=True)]

    telemetry, commands, errors = rows(AircraftTelemetry, ""), rows(Command, "cmd_"), rows(ErrorState, "err_")
    infos = [
        dict(
            telemetry=telemetry[j],
            command=commands[j],
            errors=errors[j],
            action_norm=norm[j],
            **{k: data[k][j].item() for k in ("step_index", "termination_reason", "terminated", "truncated")},
        )
        for j in range(n)
    ]
    if "sensor_h_ft" in data:
        for info, sensor in zip(infos, rows(AircraftTelemetry, "sensor_"), strict=True):
            info["sensor_telemetry"] = sensor
    return ScenarioResult(
        summary["name"],
        data["sim_time_s"],
        telemetry,
        actions,
        norm,
        commands,
        data["rewards"],
        infos,
        summary["meta"],
    )
