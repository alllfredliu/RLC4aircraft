"""Initial conditions for the airborne Table 1 F-16 simulation."""

from __future__ import annotations

import math

import numpy as np
from jsbsim import FGFDMExec

from rlc4aircraft.contracts import EnvConfig, wrap_to_2pi
from rlc4aircraft.env import properties as prop


def apply_initial_condition(
    fdm: FGFDMExec,
    cfg: EnvConfig,
    rng: np.random.Generator,
    *,
    retract_gear: bool = True,
    start_engine: bool = True,
) -> float:
    """Write the configured airborne IC, gear state, engine state, and throttle before run_ic.

    Returns the selected initial true heading in radians in [0, 2*pi).
    """
    ic = cfg.ic
    psi = rng.uniform(0.0, math.tau) if ic.randomize_psi else wrap_to_2pi(ic.psi_rad or 0.0)
    if ic.h_range_ft is not None:
        h_lo, h_hi = ic.h_range_ft
        if h_lo > h_hi:
            raise ValueError(f"ic.h_range_ft must satisfy low <= high, got {ic.h_range_ft}")
        h_ft = float(rng.uniform(h_lo, h_hi))
    else:
        h_ft = ic.h_ft
    if ic.u_range_fps is not None:
        u_lo, u_hi = ic.u_range_fps
        if u_lo > u_hi:
            raise ValueError(f"ic.u_range_fps must satisfy low <= high, got {ic.u_range_fps}")
        u_fps = float(rng.uniform(u_lo, u_hi))
    else:
        u_fps = ic.u_fps
    assignments: list[tuple[str, float]] = [
        (prop.IC_LAT, ic.lat_deg),
        (prop.IC_LON, ic.lon_deg),
        (prop.IC_H, h_ft),
        (prop.IC_PHI, ic.phi_rad),
        (prop.IC_THETA, ic.theta_rad),
        (prop.IC_PSI, psi),
        (prop.IC_U, u_fps),
        (prop.IC_V, ic.v_fps),
        (prop.IC_W, ic.w_fps),
        (prop.IC_P, 0.0),
        (prop.IC_Q, 0.0),
        (prop.IC_R, 0.0),
        (prop.AILERON_CMD, 0.0),
        (prop.ELEVATOR_CMD, 0.0),
        (prop.RUDDER_CMD, 0.0),
        (prop.THROTTLE_CMD, cfg.aircraft.throttle_ic),
    ]
    if retract_gear:
        assignments.extend(((prop.GEAR_CMD, 0.0), (prop.GEAR_POS, 0.0)))
    if start_engine:
        assignments.append((prop.ENGINE_RUNNING, 1.0))
    for name, value in assignments:
        fdm[name] = float(value)
    return float(psi)
