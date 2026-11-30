"""Figures 10–26. Functions return figures for saving or further annotation."""

import numpy as np

from rlc4aircraft.units import DEG_PER_RAD, M_PER_FT
from rlc4aircraft.viz.style import BLUE, GREEN, ORANGE, canvas


def series(rows, field):
    return np.array([getattr(row, field) for row in rows])


def plot_fig10_reward_presets():
    fig, (left, right) = canvas("Reward functions", 1, 2)
    x = np.linspace(-5, 5, 1001)
    log = np.full_like(x, -5.0)
    inner = np.abs(x) < 2
    log[inner] = np.maximum(-5, np.log1p(-((x[inner] / 2) ** 2)))
    left.plot(x, log, color=BLUE)
    left.set_title("Logarithmic barrier")
    right.set_title("Hyperbolic penalty")
    for tau, color in [(0.5, BLUE), (0, ORANGE)]:
        a, b = x + 2, 2 - x
        right.plot(x, a - np.hypot(a, tau) + b - np.hypot(b, tau), label=f"τ = {tau:g}", color=color)
    right.legend()
    for ax in (left, right):
        ax.set(xlabel="Error", ylabel="Reward")
    return fig


def plot_fig12_training_curve(returns, episodes=None):
    values = np.asarray(returns, dtype=float)
    x = np.arange(1, len(values) + 1) if episodes is None else np.asarray(episodes)
    if values.ndim != 1 or values.size == 0 or x.shape != values.shape:
        raise ValueError("expected one return per episode")
    fig, (ax,) = canvas("Training return")
    ax.plot(x, values, color=BLUE, alpha=0.55, label="Episode return")
    if len(values) >= 5:
        ax.plot(x[4:], np.convolve(values, np.ones(5) / 5, mode="valid"), color=GREEN, label="5-episode mean")
    ax.axhline(-50, color=ORANGE, ls="--", label="Stopping threshold")
    ax.set(xlabel="Episode", ylabel="Cumulative reward")
    ax.legend()
    return fig


def _time_fig(title, run, panels, cols=1):
    """Each panel supplies a y-axis label and a sequence of (legend, values)."""
    fig, axes = canvas(title, (len(panels) + cols - 1) // cols, cols, sharex=True)
    for ax, (ylabel, traces) in zip(axes, panels):
        for i, (label, y) in enumerate(traces):
            ax.plot(
                run.sim_time_s,
                y,
                color=(BLUE, ORANGE, GREEN)[i % 3],
                ls=("-", "--", "-.")[i % 3],
                label=label,
            )
        ax.set_ylabel(ylabel)
        if len(traces) > 1:
            ax.legend(loc="best", fontsize=8)
    for ax in axes[len(panels) :]:
        ax.set_visible(False)
    for ax in axes[max(0, len(panels) - cols) : len(panels)]:
        ax.set_xlabel("Time (s)")
    return fig


SURFACES = (
    ("Aileron", "aileron_pos_rad", 0.375),
    ("Elevator", "elevator_pos_rad", 0.436),
    ("Rudder", "rudder_pos_rad", 0.524),
)


def plot_fig13_commands_vs_fcs(run):
    panels = []
    for i, (name, field, full_scale) in enumerate((*SURFACES, ("Throttle", "throttle_pos_norm", 1))):
        panels.append(
            (
                name + " (norm)",
                [("Command", run.actions[:, i]), ("FCS position", series(run.telemetry, field) / full_scale)],
            )
        )
    return _time_fig("Pilot commands and FCS response", run, panels, cols=2)


def _surfaces(run):
    return [(name, series(run.telemetry, field) * DEG_PER_RAD) for name, field, _ in SURFACES]


def plot_fig14_surfaces(run):
    return _time_fig("Primary control surfaces", run, [("Deflection (°)", _surfaces(run))])


def plot_fig15_flaps(run):
    t = run.telemetry
    return _time_fig(
        "Scheduled flap deflections",
        run,
        [
            (
                "Scheduled deflection (°)",
                [
                    ("Leading edge (scheduled)", series(t, "lef_pos_norm") * 25),
                    ("Trailing edge (scheduled)", series(t, "tef_pos_norm") * 20),
                ],
            )
        ],
    )


def _alt_heading(run, *, signed_heading=False):
    t, c = run.telemetry, run.commands
    psi_deg = series(t, "psi_rad") * DEG_PER_RAD
    psi_c_deg = series(c, "psi_c_rad") * DEG_PER_RAD
    if signed_heading:
        psi_deg = (psi_deg + 180.0) % 360.0 - 180.0
        psi_c_deg = (psi_c_deg + 180.0) % 360.0 - 180.0
    return [
        (
            "Altitude (m)",
            [("Aircraft", series(t, "h_ft") * M_PER_FT), ("Reference", series(c, "h_c_ft") * M_PER_FT)],
        ),
        (
            "Heading (°)",
            [
                ("Aircraft", psi_deg),
                ("Reference", psi_c_deg),
            ],
        ),
    ]


def plot_fig16_17_states(run):
    t = run.telemetry
    signed = run.name == "scenario1"
    altitude, heading = _alt_heading(run, signed_heading=signed)
    attitude = (
        "Attitude (°)",
        [(label, series(t, f) * DEG_PER_RAD) for label, f in [("Roll", "phi_rad"), ("Pitch", "theta_rad")]],
    )
    aero = ("Aerodynamic angle (°)", [(k, series(t, k + "_rad") * DEG_PER_RAD) for k in ("alpha", "beta")])
    velocity = ("Body velocity (m/s)", [(k, series(t, k + "_fps") * M_PER_FT) for k in ("u", "v", "w")])
    rates = ("Body rate (°/s)", [(k, series(t, k + "_rad_s") * DEG_PER_RAD) for k in ("p", "q", "r")])
    fig16 = _time_fig("Flight path and attitude", run, [altitude, heading, attitude, aero], cols=2)
    fig17 = _time_fig(
        "Aircraft motion",
        run,
        [
            velocity,
            rates,
            ("Load factor (g)", [("Load", series(t, "nz_g"))]),
            ("Mach", [("Mach", series(t, "mach"))]),
        ],
        cols=2,
    )
    return fig16, fig17


def plot_fig19_23_waypoint_series(run):
    cmd = plot_fig13_commands_vs_fcs(run)
    surf = plot_fig14_surfaces(run)
    path, motion = plot_fig16_17_states(run)
    panels = []
    points = {int(row[3]): row for row in run.meta["waypoints"]}
    for index, (label, field) in enumerate([("Latitude (°N)", "lat_deg"), ("Longitude (°E)", "lon_deg")]):
        target = [points[c.waypoint_index][index] for c in run.commands]
        panels.append((label, [("Aircraft", series(run.telemetry, field)), ("Active waypoint", target)]))
    panels.append(_alt_heading(run)[1])
    nav = _time_fig("Waypoint references", run, panels)
    return cmd, surf, path, motion, nav


def plot_fig26_step_noise(run):
    panels = _alt_heading(run)
    if "sensor_telemetry" in run.infos[0]:
        measured = [i["sensor_telemetry"] for i in run.infos]
        panels[0][1].append(("Sensor", series(measured, "h_ft") * M_PER_FT))
        panels[1][1].append(("Sensor", series(measured, "psi_rad") * DEG_PER_RAD))
    # Use a signed axis so a noisy sample crossing north does not draw a 360° spike.
    panels[1] = ("Heading from north (°)", [(name, (y + 180) % 360 - 180) for name, y in panels[1][1]])
    panels.append(("Surface deflection (°)", _surfaces(run)))
    return _time_fig("Step response with sensor noise", run, panels)
