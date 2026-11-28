"""Initial conditions for the airborne Table 1 free-response experiment."""

import math

import numpy as np
from jsbsim import FGFDMExec

from rlc4aircraft.contracts import EnvConfig, wrap_to_2pi
from rlc4aircraft.env import properties as prop


def apply_initial_condition(fdm: FGFDMExec, cfg: EnvConfig, rng: np.random.Generator) -> None:
    """Write the configured IC and throttle before the caller invokes run_ic."""
    ic = cfg.ic
    psi = rng.uniform(0.0, math.tau) if ic.randomize_psi else wrap_to_2pi(ic.psi_rad or 0.0)
    for name, value in (
        (prop.IC_LAT, ic.lat_deg),
        (prop.IC_LON, ic.lon_deg),
        (prop.IC_H, ic.h_ft),
        (prop.IC_PHI, ic.phi_rad),
        (prop.IC_THETA, ic.theta_rad),
        (prop.IC_PSI, psi),
        (prop.IC_U, ic.u_fps),
        (prop.IC_V, ic.v_fps),
        (prop.IC_W, ic.w_fps),
        (prop.IC_P, 0.0),
        (prop.IC_Q, 0.0),
        (prop.IC_R, 0.0),
        (prop.THROTTLE_CMD, cfg.aircraft.throttle_ic),
    ):
        fdm[name] = float(value)
