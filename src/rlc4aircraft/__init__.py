"""RLC4Aircraft: DDPG flight control for 6-DoF JSBSim F-16 (De Marco et al., 2023)."""

from rlc4aircraft.contracts import (
    ACT_HIGH,
    ACT_INDEX,
    ACT_LOW,
    ACT_NAMES,
    ACTION_DIM,
    OBS_DIM,
    OBS_INDEX,
    OBS_NAMES,
    REWARD_DIM,
    REWARD_INDEX,
    REWARD_ORDER,
)

__all__ = [
    "ACTION_DIM",
    "ACT_HIGH",
    "ACT_INDEX",
    "ACT_LOW",
    "ACT_NAMES",
    "OBS_DIM",
    "OBS_INDEX",
    "OBS_NAMES",
    "REWARD_DIM",
    "REWARD_INDEX",
    "REWARD_ORDER",
]
__version__ = "0.1.0"
