"""End-to-end DDPG training loop following DESIGN_PLAN.md Section 2.3-C."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from rlc4aircraft.agents.checkpoint import save_checkpoint
from rlc4aircraft.agents.ddpg import DDPGAgent
from rlc4aircraft.agents.noise import build_noise
from rlc4aircraft.agents.replay_buffer import ReplayBuffer
from rlc4aircraft.contracts import (
    DDPGConfig,
    FlightEnvProtocol,
    NoiseConfig,
    NoiseProtocol,
    map_action_norm_to_physical,
)
from rlc4aircraft.training.callbacks import EarlyStop, EpisodeLogger, ReturnCurveWriter


@dataclass(frozen=True)
class TrainingReport:
    n_episodes: int
    total_steps: int
    returns: tuple[float, ...]
    best_return: float
    early_stopped: bool
    update_history: tuple[dict[str, float], ...]
    out_dir: Path | None = None
    best_checkpoint: Path | None = None
    last_checkpoint: Path | None = None
    returns_path: Path | None = None


class Trainer:
    """Protocol-driven DDPG trainer supporting both real JSBSim and mock environments."""

    def __init__(
        self,
        env: FlightEnvProtocol,
        agent: DDPGAgent,
        cfg: DDPGConfig,
        *,
        noise: NoiseProtocol | None = None,
        noise_cfg: NoiseConfig | None = None,
        out_dir: str | Path | None = None,
        config_snapshot: Mapping[str, Any] | None = None,
        run_source: str = "unknown",
        max_steps_per_episode: int | None = None,
        progress_every: int = 50,
        eval_fn: Callable[[DDPGAgent], float] | None = None,
    ) -> None:
        self.env = env
        self.agent = agent
        self.cfg = cfg
        self.noise: NoiseProtocol = noise if noise is not None else build_noise(noise_cfg or env.config.noise)
        self.out_dir: Path | None = Path(out_dir) if out_dir is not None else None
        self.config_snapshot = dict(config_snapshot) if config_snapshot is not None else None
        self.run_source = run_source
        self.progress_every = progress_every
        self.eval_fn = eval_fn
        self.max_steps = (
            max_steps_per_episode
            if max_steps_per_episode is not None
            else env.config.termination.max_steps
        )
        self.buffer = ReplayBuffer(cfg.replay_capacity, env.observation_dim, env.action_dim)
        self.early_stop = EarlyStop(cfg.early_stop_return, cfg.early_stop_window)

    def train(self) -> TrainingReport:
        rng = np.random.default_rng(self.cfg.seed)
        noise_rng = np.random.default_rng(self.cfg.seed + 10_000)
        sample_rng = np.random.default_rng(self.cfg.seed + 20_000)
        self.noise.reset(noise_rng)

        logger: EpisodeLogger | None = None
        curve_writer: ReturnCurveWriter | None = None
        best_ckpt: Path | None = None
        last_ckpt: Path | None = None
        returns_path: Path | None = None

        if self.out_dir is not None:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            ckpt_dir = self.out_dir / "checkpoints"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            best_ckpt = ckpt_dir / "best.pt"
            last_ckpt = ckpt_dir / "latest.pt"
            returns_path = self.out_dir / "returns.npy"
            logger = EpisodeLogger(self.out_dir / "metrics.csv")
            curve_writer = ReturnCurveWriter(returns_path)
            if self.config_snapshot is not None:
                (self.out_dir / "config_snapshot.yaml").write_text(
                    yaml.safe_dump(self.config_snapshot, sort_keys=False), encoding="utf-8"
                )

        returns: list[float] = []
        update_history: list[dict[str, float]] = []
        best_return = -math.inf
        best_eval_return = -math.inf
        total_steps = 0
        early_stopped = False
        t_start = time.monotonic()

        for episode in range(1, self.cfg.max_episodes + 1):
            obs, _ = self.env.reset(seed=int(rng.integers(0, 2**31 - 1)))
            if total_steps >= self.cfg.warmup_steps:
                # Reset OU temporal correlation at episode boundary while preserving decayed sigma.
                current_sigma = self.noise.sigma
                self.noise.reset(noise_rng)
                if hasattr(self.noise, "_sigma"):
                    self.noise._sigma = current_sigma

            ep_return = 0.0
            ep_steps = 0
            for _ in range(self.max_steps):
                if total_steps >= self.cfg.warmup_steps:
                    a_norm_clean = self.agent.act(obs, deterministic=True)
                    noise_vec = self.noise.sample()
                    a_norm = np.clip(a_norm_clean + noise_vec, -1.0, 1.0).astype(np.float32)
                else:
                    # Uniform random action exploration during warmup for diverse initial replay transitions.
                    a_norm = noise_rng.uniform(-1.0, 1.0, size=self.env.action_dim).astype(np.float32)
                a_phys = map_action_norm_to_physical(a_norm)
                next_obs, reward, terminated, truncated, _ = self.env.step(a_phys)

                self.buffer.push(obs, a_norm, float(reward), next_obs, bool(terminated), episode)
                obs = next_obs
                ep_return += float(reward)
                ep_steps += 1
                total_steps += 1

                if total_steps == self.cfg.warmup_steps:
                    self.noise.reset(noise_rng)
                elif total_steps > self.cfg.warmup_steps:
                    self.noise.decay()
                self.agent.noise_sigma = self.noise.sigma

                if total_steps >= self.cfg.warmup_steps and len(self.buffer) >= self.cfg.batch_size:
                    for _ in range(self.cfg.updates_per_step):
                        batch = self.buffer.sample(self.cfg.batch_size, sample_rng)
                        stats = self.agent.update(batch)
                        update_history.append(stats)

                if terminated or truncated:
                    break

            returns.append(ep_return)
            if logger is not None:
                logger(episode, ep_return, ep_steps)
            if curve_writer is not None:
                curve_writer(returns)

            if ep_return > best_return:
                best_return = ep_return
                if best_ckpt is not None and (self.eval_fn is None or self.cfg.eval_interval <= 0):
                    save_checkpoint(
                        best_ckpt,
                        self.agent,
                        {
                            "episode": episode,
                            "total_steps": total_steps,
                            "episode_return": ep_return,
                            "noise_sigma": self.noise.sigma,
                        },
                    )

            run_eval = (
                self.eval_fn is not None
                and self.cfg.eval_interval > 0
                and (episode % self.cfg.eval_interval == 0 or episode == self.cfg.max_episodes)
            )
            if run_eval and self.eval_fn is not None:
                eval_ret = float(self.eval_fn(self.agent))
                if eval_ret > best_eval_return:
                    best_eval_return = eval_ret
                    if best_ckpt is not None:
                        save_checkpoint(
                            best_ckpt,
                            self.agent,
                            {
                                "episode": episode,
                                "total_steps": total_steps,
                                "episode_return": ep_return,
                                "eval_return": eval_ret,
                                "noise_sigma": self.noise.sigma,
                            },
                        )
                if self.out_dir is not None:
                    print(
                        f"[ep {episode}/{self.cfg.max_episodes}] EVAL "
                        f"eval_ret={eval_ret:.1f} best_eval={best_eval_return:.1f} "
                        f"sigma={self.noise.sigma:.4f} elapsed={time.monotonic() - t_start:.1f}s",
                        flush=True,
                    )

            if last_ckpt is not None:
                save_checkpoint(
                    last_ckpt,
                    self.agent,
                    {
                        "episode": episode,
                        "total_steps": total_steps,
                        "episode_return": ep_return,
                        "noise_sigma": self.noise.sigma,
                    },
                )

            if self.early_stop(ep_return):
                early_stopped = True
                if self.eval_fn is not None and self.cfg.eval_interval > 0:
                    eval_ret = float(self.eval_fn(self.agent))
                    if eval_ret > best_eval_return:
                        best_eval_return = eval_ret
                        if best_ckpt is not None:
                            save_checkpoint(
                                best_ckpt,
                                self.agent,
                                {
                                    "episode": episode,
                                    "total_steps": total_steps,
                                    "episode_return": ep_return,
                                    "eval_return": eval_ret,
                                    "noise_sigma": self.noise.sigma,
                                },
                            )
                if self.out_dir is not None:
                    avg5 = float(np.mean(returns[-self.cfg.early_stop_window :]))
                    print(
                        f"[ep {episode}/{self.cfg.max_episodes}] EARLY STOP "
                        f"ret={ep_return:.2f} avg5={avg5:.2f} best={best_return:.2f} "
                        f"sigma={self.noise.sigma:.4f} elapsed={time.monotonic() - t_start:.1f}s",
                        flush=True,
                    )
                break

            if (
                self.out_dir is not None
                and self.progress_every > 0
                and (episode == 1 or episode % self.progress_every == 0 or episode == self.cfg.max_episodes)
            ):
                avg5 = float(np.mean(returns[-min(len(returns), self.cfg.early_stop_window) :]))
                avg50 = float(np.mean(returns[-min(len(returns), 50) :]))
                closs = update_history[-1]["critic_loss"] if update_history else float("nan")
                print(
                    f"[ep {episode}/{self.cfg.max_episodes}] steps={total_steps} "
                    f"ret={ep_return:.1f} avg5={avg5:.1f} avg50={avg50:.1f} best={best_return:.1f} "
                    f"sigma={self.noise.sigma:.4f} closs={closs:.3f} elapsed={time.monotonic() - t_start:.1f}s",
                    flush=True,
                )

        if self.out_dir is not None:
            summary = {
                "run_source": self.run_source,
                "n_episodes": len(returns),
                "total_steps": total_steps,
                "best_return": float(best_return) if returns else None,
                "best_eval_return": float(best_eval_return) if math.isfinite(best_eval_return) else None,
                "last_return": float(returns[-1]) if returns else None,
                "early_stopped": early_stopped,
                "n_updates": len(update_history),
                "critic_loss_first": update_history[0]["critic_loss"] if update_history else None,
                "critic_loss_last": update_history[-1]["critic_loss"] if update_history else None,
            }
            (self.out_dir / "summary.json").write_text(
                json.dumps(summary, indent=2) + "\n", encoding="utf-8"
            )

        return TrainingReport(
            n_episodes=len(returns),
            total_steps=total_steps,
            returns=tuple(returns),
            best_return=float(best_return) if returns else float("nan"),
            early_stopped=early_stopped,
            update_history=tuple(update_history),
            out_dir=self.out_dir,
            best_checkpoint=best_ckpt,
            last_checkpoint=last_ckpt,
            returns_path=returns_path,
        )
