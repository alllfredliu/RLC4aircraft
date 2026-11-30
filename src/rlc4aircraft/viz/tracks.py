"""Offline geographic views of recorded flight paths."""

import math

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import ScalarFormatter

from rlc4aircraft.geodesy import lla_to_ned
from rlc4aircraft.units import M_PER_FT
from rlc4aircraft.viz.figures import series
from rlc4aircraft.viz.style import BLUE, ORANGE, canvas


def _map_axes(ax, latitude):
    ax.set(
        xlabel="Longitude (°E)",
        ylabel="Latitude (°N)",
        aspect=1 / max(1e-5, abs(math.cos(math.radians(latitude)))),
    )
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(ScalarFormatter(useOffset=False))
    ax.tick_params(axis="x", labelrotation=20)


def _waypoints(ax, run):
    points = run.meta.get("waypoints", [])
    if points:
        lat, lon, _, labels = zip(*points)
        ax.plot(lon, lat, ls=":", marker="o", ms=4, color="#555555", label="Planned waypoints")
        for x, y, label in zip(lon, lat, labels, strict=True):
            ax.annotate(str(label), (x, y), xytext=(3, 4), textcoords="offset points", fontsize=8)


def plot_fig24_ground_track(run):
    fig, (ax,) = canvas("Ground track and waypoints", size=(7.4, 6.0))
    t = run.telemetry
    ax.plot(series(t, "lon_deg"), series(t, "lat_deg"), color=BLUE, lw=0.8)
    cloud = ax.scatter(
        series(t, "lon_deg"),
        series(t, "lat_deg"),
        c=series(t, "h_ft") * M_PER_FT,
        cmap="viridis",
        s=8,
        label="Recorded path",
    )
    fig.colorbar(cloud, ax=ax, label="Altitude (m)", shrink=0.75)
    _waypoints(ax, run)
    _map_axes(ax, t[0].lat_deg)
    ax.legend()
    return fig


def plot_fig25_3d_track(run):
    fig = Figure(figsize=(7.8, 6), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(projection="3d")
    t = run.telemetry
    origin = (t[0].lat_deg, t[0].lon_deg, t[0].h_ft * M_PER_FT)

    def ned(lat, lon, alt):
        return np.asarray(lla_to_ned(lat, lon, alt, *origin)) / 1000

    north, east, down = np.array([ned(s.lat_deg, s.lon_deg, s.h_ft * M_PER_FT) for s in t]).T
    ax.plot(north, east, down, color=BLUE, label="Recorded path")
    points = run.meta.get("waypoints", [])
    if points:
        ax.plot(
            *np.asarray([ned(*w[:3]) for w in points]).T, color=ORANGE, ls=":", marker="o", label="Waypoints"
        )
    length = max(np.ptp(north), np.ptp(east), 0.01) * 0.035
    ix = np.unique(np.linspace(0, len(t) - 1, min(12, len(t))).astype(int))
    yaw, pitch = series(t, "psi_rad")[ix], series(t, "theta_rad")[ix]
    ax.quiver(
        north[ix],
        east[ix],
        down[ix],
        np.cos(pitch) * np.cos(yaw),
        np.cos(pitch) * np.sin(yaw),
        -np.sin(pitch),
        length=length,
        color="#287869",
        label="Body axis",
    )
    ax.set(xlabel="North (km)", ylabel="East (km)", zlabel="Down (km)", title="Local NED trajectory")
    ax.invert_zaxis()
    ax.legend()
    return fig


def plot_fig27_prey_chaser_windows(first, second, *, labels=("Prey", "Chaser")):
    """Compare two already recorded tracks in four consecutive, equal time windows."""
    start = max(first.sim_time_s[0], second.sim_time_s[0])
    end = min(first.sim_time_s[-1], second.sim_time_s[-1])
    if end <= start:
        raise ValueError("flight records require overlapping times")
    fig, axes = canvas("Prey–Chaser tracks over time", 2, 2, size=(9, 8))
    edges = np.linspace(start, end, 5)
    for i, ax in enumerate(axes):
        for run, label, color in [(first, labels[0], BLUE), (second, labels[1], ORANGE)]:
            mask = (run.sim_time_s >= edges[i]) & (run.sim_time_s <= edges[i + 1])
            ax.plot(
                series(run.telemetry, "lon_deg")[mask],
                series(run.telemetry, "lat_deg")[mask],
                color=color,
                label=label,
            )
        ax.set_title(f"{edges[i]:g}–{edges[i + 1]:g} s")
        _map_axes(ax, first.telemetry[0].lat_deg)
    axes[0].legend()
    return fig


def plot_fig28_prey_chaser_map(first, second, *, labels=("Prey", "Chaser")):
    fig, (ax,) = canvas("Prey–Chaser ground tracks", size=(7.4, 6))
    for run, label, color in [(first, labels[0], BLUE), (second, labels[1], ORANGE)]:
        ax.plot(series(run.telemetry, "lon_deg"), series(run.telemetry, "lat_deg"), color=color, label=label)
    _waypoints(ax, first)
    _map_axes(ax, first.telemetry[0].lat_deg)
    ax.legend()
    return fig
