"""Fixed Eq. 43 projection of physical errors, telemetry and previous commands."""

from __future__ import annotations

import numpy as np

from rlc4aircraft.contracts import (
    ACTION_DIM,
    OBS_DIM,
    AircraftTelemetry,
    ErrorState,
    ObservationConfig,
    wrap_to_pi,
)


class ObservationBuilder:
    def __init__(self, config: ObservationConfig):
        self.config = config
        self.scale = np.asarray(config.scale, dtype=np.float64)
        self.offset = np.asarray(config.offset, dtype=np.float64)
        if self.scale.shape != (OBS_DIM,) or self.offset.shape != (OBS_DIM,):
            raise ValueError("scale and offset each require 13 entries")
        if config.clip is not None and config.clip < 0:
            raise ValueError("clip must be nonnegative")

    def __call__(self, errors: ErrorState, telemetry: AircraftTelemetry, prev_action_phys=None) -> np.ndarray:
        if prev_action_phys is None:
            # At reset the sticks are neutral. The FCS reports twice the throttle command.
            prev_action_phys = (0.0, 0.0, 0.0, 0.5 * telemetry.throttle_pos_norm)
        action = np.asarray(prev_action_phys, dtype=np.float64)
        if action.shape != (ACTION_DIM,):
            raise ValueError("prev_action_phys must have shape (4,)")
        aileron, elevator, rudder, throttle = action
        match self.config.flap_channel:
            case "lef":
                flap = telemetry.lef_pos_norm
            case "tef":
                flap = telemetry.tef_pos_norm
            case "both":
                flap = np.clip(telemetry.lef_pos_norm + telemetry.tef_pos_norm, -1.0, 1.0)
            case other:
                raise ValueError(f"Unknown flap channel {other!r}")
        heading = wrap_to_pi(errors.eps_psi_rad) if self.config.wrap_heading else errors.eps_psi_rad
        raw = np.array(
            (
                errors.eps_h_ft,
                errors.eps_phi_rad,
                errors.eps_theta_rad,
                heading,
                errors.eps_p_rad_s,
                errors.eps_q_rad_s,
                telemetry.alpha_rad,
                telemetry.beta_rad,
                throttle,
                aileron,
                elevator,
                rudder,
                flap,
            )
        )
        projected = (raw - self.offset) * self.scale
        if self.config.clip is not None:
            np.clip(projected, -self.config.clip, self.config.clip, out=projected)
        return projected.astype(np.float32)


def build_observation(
    errors: ErrorState,
    telemetry: AircraftTelemetry,
    config: ObservationConfig,
    prev_action_phys=None,
) -> np.ndarray:
    return ObservationBuilder(config)(errors, telemetry, prev_action_phys)
