"""Episode-end classification for single-aircraft telemetry and physical-unit errors."""

import math
from dataclasses import fields
from typing import NamedTuple

from rlc4aircraft.contracts import AircraftTelemetry, EnvConfig, ErrorState


class EpisodeOutcome(NamedTuple):
    terminated: bool
    truncated: bool
    termination_reason: str
    reward_adjustment: float


def episode_outcome(
    telemetry: AircraftTelemetry, errors: ErrorState, step_index: int, config: EnvConfig
) -> EpisodeOutcome:
    """Classify a sample after its physics interval, giving safety guards priority."""
    limits = config.termination
    if limits.terminate_on_guard:
        finite = all(math.isfinite(getattr(telemetry, f.name)) for f in fields(AircraftTelemetry))
        if not finite or telemetry.h_ft <= limits.h_min_ft:
            return EpisodeOutcome(True, False, "crash", config.reward.crash_penalty)
        if telemetry.vt_fps < limits.v_min_fps or abs(telemetry.h_ft) > limits.h_max_ft:
            return EpisodeOutcome(True, False, "lost_control", 0.0)

    if step_index >= limits.max_steps:
        if abs(errors.eps_h_ft) > limits.alt_tolerance_ft:
            return EpisodeOutcome(True, False, "time_limit_fail", config.reward.terminal_penalty)
        return EpisodeOutcome(False, True, "time_limit_success", 0.0)
    return EpisodeOutcome(False, False, "", 0.0)
