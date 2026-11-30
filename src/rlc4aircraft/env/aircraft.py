"""JSBSim F-16 aircraft wrapper and telemetry snapshot reader."""

from __future__ import annotations

import math

import jsbsim
import numpy as np
from jsbsim import FGFDMExec

from rlc4aircraft.contracts import (
    ACT_HIGH,
    ACT_LOW,
    ACTION_DIM,
    AircraftTelemetry,
    EnvConfig,
    InitialConditionConfig,
    wrap_to_2pi,
)
from rlc4aircraft.env import properties as p
from rlc4aircraft.env.ic import apply_initial_condition


def read_telemetry(fdm: FGFDMExec) -> AircraftTelemetry:
    """Read a single JSBSim telemetry snapshot in the frozen contract's units."""
    altitude = float(fdm[p.H_FT])
    return AircraftTelemetry(
        sim_time_s=float(fdm[p.SIM_TIME]),
        h_ft=altitude,
        lat_deg=float(fdm[p.LAT_DEG]),
        lon_deg=float(fdm[p.LON_DEG]),
        phi_rad=float(fdm[p.PHI]),
        theta_rad=float(fdm[p.THETA]),
        psi_rad=wrap_to_2pi(float(fdm[p.PSI])),
        p_rad_s=float(fdm[p.P]),
        q_rad_s=float(fdm[p.Q]),
        r_rad_s=float(fdm[p.R]),
        u_fps=float(fdm[p.U]),
        v_fps=float(fdm[p.V]),
        w_fps=float(fdm[p.W]),
        alpha_rad=float(fdm[p.ALPHA]),
        beta_rad=float(fdm[p.BETA]),
        mach=float(fdm[p.MACH]),
        vc_kts=float(fdm[p.VC]),
        # JSBSim n-pilot-z-norm is positive downward (-1g in level flight); negate for upward-positive pilot load factor (Fig. 17).
        nz_g=-float(fdm[p.NZ]),
        gamma_rad=float(fdm[p.GAMMA]),
        throttle_pos_norm=float(fdm[p.THROTTLE_POS]),
        aileron_pos_rad=float(fdm[p.AILERON_RAD]),
        elevator_pos_rad=float(fdm[p.ELEVATOR_RAD]),
        rudder_pos_rad=float(fdm[p.RUDDER_RAD]),
        lef_pos_norm=float(fdm[p.LEF]),
        tef_pos_norm=float(fdm[p.TEF]),
        speedbrake_pos_rad=float(fdm[p.SPEEDBRAKE_RAD]),
        z_ft=-altitude,
    )


class F16Aircraft:
    """Thin stateful wrapper around one independent JSBSim FGFDMExec F-16 instance."""

    def __init__(self, config: EnvConfig) -> None:
        self.config = config
        self._fdm: FGFDMExec | None = None

    @property
    def fdm(self) -> FGFDMExec:
        if self._fdm is None:
            raise RuntimeError("F16Aircraft is not initialized; call reset() first")
        return self._fdm

    def _create_fdm(self) -> FGFDMExec:
        root_dir = self.config.aircraft.root_dir or jsbsim.get_default_root_dir()
        fdm = FGFDMExec(root_dir)
        fdm.set_debug_level(0)
        fdm.set_dt(self.config.termination.physics_dt_s)
        if not fdm.load_model(self.config.aircraft.model):
            raise RuntimeError(f"Failed to load JSBSim model {self.config.aircraft.model!r}")
        return fdm

    def reset(
        self,
        ic: InitialConditionConfig | None = None,
        rng: np.random.Generator | None = None,
    ) -> AircraftTelemetry:
        """Create a fresh F-16 FDM instance, apply airborne IC, retract gear, start engine."""
        cfg = self.config
        if ic is not None and ic is not cfg.ic:
            from dataclasses import replace

            cfg = replace(cfg, ic=ic)
        generator = rng if rng is not None else np.random.default_rng(cfg.seed)
        self._fdm = self._create_fdm()
        apply_initial_condition(self._fdm, cfg, generator, retract_gear=True, start_engine=True)
        if not self._fdm.run_ic():
            raise RuntimeError("JSBSim run_ic() failed")
        # Re-assert retracted gear & running engine after run_ic so FCS/aerodynamics start clean airborne.
        self._fdm[p.GEAR_CMD] = 0.0
        self._fdm[p.GEAR_POS] = 0.0
        self._fdm.get_propulsion().init_running(0)
        return read_telemetry(self._fdm)

    def set_actions(self, a_phys: np.ndarray) -> np.ndarray:
        """Apply physical-range pilot commands [delta_a, delta_e, delta_r, delta_T] to FCS."""
        action = np.asarray(a_phys, dtype=np.float64)
        if action.shape != (ACTION_DIM,):
            raise ValueError(f"Expected action shape ({ACTION_DIM},), got {action.shape}")
        if not np.isfinite(action).all():
            raise ValueError("Action contains non-finite values")
        clipped = np.clip(action, ACT_LOW, ACT_HIGH)
        fdm = self.fdm
        fdm[p.AILERON_CMD] = float(clipped[0])
        fdm[p.ELEVATOR_CMD] = float(clipped[1])
        fdm[p.RUDDER_CMD] = float(clipped[2])
        fdm[p.THROTTLE_CMD] = float(clipped[3])
        return clipped

    def step_substeps(
        self,
        n: int,
        *,
        h_min_ft: float | None = None,
    ) -> tuple[bool, int]:
        """Advance n physics ticks, checking only altitude per substep (R9).

        Returns (integration_ok, ran_substeps). integration_ok is False if fdm.run()
        failed or produced a non-finite altitude; hitting h_min_ft stops early with
        integration_ok=True so episode_outcome() classifies the altitude crash.
        """
        fdm = self.fdm
        ran = 0
        for _ in range(n):
            ok = bool(fdm.run())
            ran += 1
            if not ok:
                return False, ran
            h_ft = float(fdm[p.H_FT])
            if not math.isfinite(h_ft):
                return False, ran
            if h_min_ft is not None and h_ft <= h_min_ft:
                return True, ran
        return True, ran

    def telemetry(self) -> AircraftTelemetry:
        return read_telemetry(self.fdm)

    def close(self) -> None:
        self._fdm = None
