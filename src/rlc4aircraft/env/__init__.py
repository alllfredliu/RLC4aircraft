"""JSBSim F-16 environment package."""

from rlc4aircraft.env.aircraft import F16Aircraft, read_telemetry
from rlc4aircraft.env.ic import apply_initial_condition
from rlc4aircraft.env.jsbsim_env import EpisodeOutcome, JSBSimFlightEnv, episode_outcome

__all__ = [
    "EpisodeOutcome",
    "F16Aircraft",
    "JSBSimFlightEnv",
    "apply_initial_condition",
    "episode_outcome",
    "read_telemetry",
]
