"""Unit conversion constants. NO function should hard-code these numbers elsewhere."""

from __future__ import annotations

import math

FT_PER_M: float = 3.280839895013123  # 1 m = 3.28084 ft
M_PER_FT: float = 0.3048
RAD_PER_DEG: float = math.pi / 180.0
DEG_PER_RAD: float = 180.0 / math.pi
KT_PER_MPS: float = 1.9438444924406046  # 1 m/s = 1.94384 kt
FPS_PER_MPS: float = 3.280839895013123
EARTH_RADIUS_M: float = 6_371_000.0  # spherical mean radius used by geodesy
G_STANDARD: float = 9.80665  # m/s^2


def ft_to_m(ft: float) -> float:
    return ft * M_PER_FT


def m_to_ft(meters: float) -> float:
    return meters * FT_PER_M


def deg_to_rad(deg: float) -> float:
    return deg * RAD_PER_DEG


def rad_to_deg(rad: float) -> float:
    return rad * DEG_PER_RAD


def fps_to_mps(fps: float) -> float:
    return fps * M_PER_FT


def mps_to_fps(mps: float) -> float:
    return mps * FPS_PER_MPS
