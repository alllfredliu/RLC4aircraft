"""Preallocated, uniform replay for normalized continuous actions."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Transition:
    obs: np.ndarray
    action_norm: np.ndarray
    reward: np.ndarray
    next_obs: np.ndarray
    terminated: np.ndarray
    episode_id: np.ndarray


class ReplayBuffer:
    def __init__(self, capacity: int, obs_dim: int, act_dim: int):
        if min(capacity, obs_dim, act_dim) <= 0:
            raise ValueError("Capacity and dimensions must be positive")
        self.capacity = capacity
        self._obs = np.empty((capacity, obs_dim), np.float32)
        self._next_obs = np.empty_like(self._obs)
        self._action = np.empty((capacity, act_dim), np.float32)
        self._reward = np.empty(capacity, np.float32)
        self._terminated = np.empty(capacity, np.bool_)
        self._episode = np.empty(capacity, np.int64)
        self._size = 0
        self._next = 0

    def __len__(self) -> int:
        return self._size

    def push(self, obs, a_norm, r, next_obs, terminated, episode_id) -> None:
        obs = np.asarray(obs, dtype=np.float32)
        next_obs = np.asarray(next_obs, dtype=np.float32)
        action = np.asarray(a_norm, dtype=np.float32)
        if obs.shape != self._obs.shape[1:] or next_obs.shape != obs.shape:
            raise ValueError("Unexpected observation shape")
        if action.shape != self._action.shape[1:] or not np.all(np.abs(action) <= 1):
            raise ValueError("Expected a normalized action vector")
        if any(np.ndim(field) != 0 for field in (r, terminated, episode_id)):
            raise ValueError("Reward, termination flag and episode ID must be scalar")
        reward, done, episode = np.float32(r), bool(terminated), np.int64(episode_id)
        if not (
            np.isfinite(obs).all()
            and np.isfinite(next_obs).all()
            and np.isfinite(action).all()
            and np.isfinite(reward)
        ):
            raise ValueError("Transition contains non-finite values")
        i = self._next
        self._obs[i], self._next_obs[i], self._action[i] = obs, next_obs, action
        self._reward[i], self._terminated[i], self._episode[i] = reward, done, episode
        self._next = (i + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(self, batch: int, rng: np.random.Generator) -> Transition:
        if not 0 < batch <= len(self):
            raise ValueError("Batch size must be between one and the number of stored transitions")
        i = rng.choice(len(self), batch, replace=False)
        return Transition(
            self._obs[i],
            self._action[i],
            self._reward[i],
            self._next_obs[i],
            self._terminated[i],
            self._episode[i],
        )
