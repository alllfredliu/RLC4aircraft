"""Read a single JSBSim telemetry snapshot in the frozen contract's units."""

from jsbsim import FGFDMExec

from rlc4aircraft.contracts import AircraftTelemetry, wrap_to_2pi
from rlc4aircraft.env import properties as p


def read_telemetry(fdm: FGFDMExec) -> AircraftTelemetry:
    altitude = fdm[p.H_FT]
    return AircraftTelemetry(
        sim_time_s=fdm[p.SIM_TIME],
        h_ft=altitude,
        lat_deg=fdm[p.LAT_DEG],
        lon_deg=fdm[p.LON_DEG],
        phi_rad=fdm[p.PHI],
        theta_rad=fdm[p.THETA],
        psi_rad=wrap_to_2pi(fdm[p.PSI]),
        p_rad_s=fdm[p.P],
        q_rad_s=fdm[p.Q],
        r_rad_s=fdm[p.R],
        u_fps=fdm[p.U],
        v_fps=fdm[p.V],
        w_fps=fdm[p.W],
        alpha_rad=fdm[p.ALPHA],
        beta_rad=fdm[p.BETA],
        mach=fdm[p.MACH],
        vc_kts=fdm[p.VC],
        nz_g=fdm[p.NZ],
        gamma_rad=fdm[p.GAMMA],
        throttle_pos_norm=fdm[p.THROTTLE_POS],
        aileron_pos_rad=fdm[p.AILERON_RAD],
        elevator_pos_rad=fdm[p.ELEVATOR_RAD],
        rudder_pos_rad=fdm[p.RUDDER_RAD],
        lef_pos_norm=fdm[p.LEF],
        tef_pos_norm=fdm[p.TEF],
        speedbrake_pos_rad=fdm[p.SPEEDBRAKE_RAD],
        z_ft=-altitude,
    )
