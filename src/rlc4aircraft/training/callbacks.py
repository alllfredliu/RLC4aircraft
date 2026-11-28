"""Return-based stopping and progress recording."""

import csv
from collections import deque
from pathlib import Path
from statistics import fmean

import numpy as np


class EarlyStop:
    def __init__(self, return_threshold: float = -50.0, window: int = 5):
        if window < 1:
            raise ValueError("window must be positive")
        self.threshold = return_threshold
        self.returns: deque[float] = deque(maxlen=window)

    def __call__(self, episode_return: float) -> bool:
        self.returns.append(episode_return)
        return len(self.returns) == self.returns.maxlen and fmean(self.returns) >= self.threshold


class EpisodeLogger:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, episode: int, episode_return: float, steps: int) -> None:
        with self.path.open("a", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            if stream.tell() == 0:
                writer.writerow(("episode", "episode_return", "steps"))
            writer.writerow((episode, episode_return, steps))


class ReturnCurveWriter:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, returns: list[float]) -> None:
        with self.path.open("wb") as stream:
            np.save(stream, np.asarray(returns, dtype=np.float64), allow_pickle=False)
