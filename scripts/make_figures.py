"""Render paper figures from saved runs or clearly labelled synthetic examples."""

import argparse
import json
from dataclasses import astuple, replace
from pathlib import Path

import numpy as np

from rlc4aircraft.contracts import AircraftTelemetry, Command, ScenarioResult, map_action_physical_to_norm
from rlc4aircraft.geodesy import initial_bearing_rad
from rlc4aircraft.scenarios.base import load_result
from rlc4aircraft.scenarios.noise import SensorNoiseInjector
from rlc4aircraft.scenarios.waypoints import WaypointGenerator
from rlc4aircraft.units import FT_PER_M
from rlc4aircraft.viz import figures, tracks


def synthetic_run(number, *, alternate=False):
    """Analytic chart inputs. No simulated flight dynamics or policy evaluation."""
    duration = {1: 30, 2: 255, 3: 240}[number]
    times = np.arange(round(duration / 0.2) + 1) / 5
    points = WaypointGenerator.fixed()
    latitudes, longitudes, heights = np.array([(47, 122, 9144)] + [astuple(w)[:3] for w in points]).T
    knots = np.linspace(0, duration, len(latitudes))
    lat = np.interp(times, knots, latitudes)
    lon = np.interp(times, knots, longitudes)
    if alternate:
        lon += 0.015 * np.cos(times / 22)
        lat += 0.01 * np.sin(times / 18)
    h = np.interp(times, knots, heights)
    injector = SensorNoiseInjector()
    telemetry, commands, infos, actions = [], [], [], []
    t0 = AircraftTelemetry(
        sim_time_s=0,
        h_ft=0,
        lat_deg=47,
        lon_deg=122,
        phi_rad=0,
        theta_rad=0,
        psi_rad=0,
        p_rad_s=0,
        q_rad_s=0,
        r_rad_s=0,
        u_fps=750,
        v_fps=0,
        w_fps=0,
        alpha_rad=0,
        beta_rad=0,
        mach=0.75,
        vc_kts=280,
        nz_g=1,
        gamma_rad=0,
        throttle_pos_norm=1,
        aileron_pos_rad=0,
        elevator_pos_rad=0,
        rudder_pos_rad=0,
        lef_pos_norm=0,
        tef_pos_norm=0,
        speedbrake_pos_rad=0,
    )
    for i, t in enumerate(times):
        phase = 2 * np.pi * t / duration
        active = min(len(points) - 1, np.searchsorted(knots[1:], t, side="right"))
        wp = points[active]
        cmd = Command(
            wp.h_m * FT_PER_M,
            initial_bearing_rad(lat[i], lon[i], wp.lat_deg, wp.lon_deg),
            waypoint_index=wp.index,
        )
        altitude, heading = h[i], cmd.psi_c_rad
        if number == 1:
            cmd = Command(27000, 0)
            altitude = (27000 + 3000 * np.exp(-t / 6)) / FT_PER_M
            heading = np.radians(95) * np.exp(-t / 7)
        elif number == 3:
            high = 80 <= t < 160
            cmd = Command((2000 if high else 500) * FT_PER_M, np.radians(60 if high else 350))
            rise = 1 - np.exp(-max(t - 80, 0) / 6)
            fall = 1 - np.exp(-max(t - 160, 0) / 6)
            altitude = 500 + 1500 * (rise - fall)
            heading = np.radians((350 + 70 * (rise - fall)) % 360)
        roll, pitch = 0.3 * np.sin(phase), 0.12 * np.cos(phase)
        a = np.array(
            [0.4 * np.sin(phase), 0.3 * np.cos(phase), 0.1 * np.sin(2 * phase), 0.5 + 0.2 * np.sin(phase)]
        )
        sample = replace(
            t0,
            sim_time_s=t,
            lat_deg=lat[i],
            lon_deg=lon[i],
            h_ft=altitude * FT_PER_M,
            psi_rad=heading,
            phi_rad=roll,
            theta_rad=pitch,
            p_rad_s=np.cos(phase) * 0.05,
            q_rad_s=-0.02 * np.sin(phase),
            r_rad_s=0.01 * np.cos(2 * phase),
            alpha_rad=0.1 + 0.1 * np.cos(phase),
            beta_rad=0.02 * np.sin(phase),
            u_fps=750 + 70 * np.sin(phase),
            v_fps=4 * np.sin(phase),
            w_fps=10 * np.cos(phase),
            nz_g=1 + 0.4 * np.cos(phase),
            mach=0.75 + 0.05 * np.sin(phase),
            gamma_rad=pitch - 0.1,
            throttle_pos_norm=2 * a[3],
            aileron_pos_rad=0.35 * a[0],
            elevator_pos_rad=0.36 * a[1],
            rudder_pos_rad=0.4 * a[2],
            lef_pos_norm=0.6 * float(np.cos(phase) > 0),
        )
        telemetry.append(sample)
        actions.append(a)
        commands.append(cmd)
        infos.append({"sensor_telemetry": injector.apply(sample)} if number == 3 else {})
    return ScenarioResult(
        f"scenario{number}",
        times,
        telemetry,
        np.asarray(actions),
        np.stack([map_action_physical_to_norm(a) for a in actions]),
        commands,
        np.zeros(len(times)),
        infos,
        {"source": "synthetic", "waypoints": [astuple(w) for w in points]},
    )


def render(source, out, *, returns_path=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    written = []

    def save(number, fig, provenance):
        if provenance:
            fig.suptitle(
                f"{fig.get_suptitle() or 'Local NED trajectory'}  ·  {provenance}",
                x=0.02,
                ha="left",
                fontsize=12,
                weight="bold",
            )
        path = out / f"fig{number:02d}.png"
        fig.savefig(path, dpi=150)
        fig.clear()
        written.append(path)

    synthetic = str(source) == "synthetic"
    root = Path(source)
    if synthetic:
        runs = {i: synthetic_run(i) for i in (1, 2, 3)}
        comparison = (runs[2], synthetic_run(2, alternate=True))
        rng = np.random.default_rng(0)
        ep = np.arange(180)
        returns = -2500 * np.exp(-ep / 35) - 30 + rng.normal(0, 180 * np.exp(-ep / 60), len(ep))
    else:
        if not root.is_dir():
            raise ValueError(f"Run directory does not exist: {root}")
        runs = {}
        candidates = (
            [root] if (root / "result.json").is_file() else [root / f"scenario{i}" for i in (1, 2, 3)]
        )
        for path in candidates:
            if (path / "result.json").is_file():
                result = load_result(path)
                if result.name in ("scenario1", "scenario2", "scenario3"):
                    runs[int(result.name[-1])] = result
        comparison = ()
        paths = [root / "scenario4" / name for name in ("prey", "chaser")]
        if all((p / "result.json").is_file() for p in paths):
            comparison = tuple(load_result(p) for p in paths)
        if returns_path is None:
            matches = sorted(root.glob("**/returns.npy"))
            if len(matches) > 1:
                raise ValueError("Multiple training histories found. Select one with --returns.")
            returns_path = next(iter(matches), None)
        returns = np.load(returns_path, allow_pickle=False) if returns_path is not None else None
        if not runs and returns is None and not comparison:
            raise ValueError(f"No saved runs or training history in {root}")

    save(10, figures.plot_fig10_reward_presets(), "")
    if returns is not None:
        returns_label = "Synthetic" if synthetic else ""
        if not synthetic and returns_path is not None:
            summary_path = Path(returns_path).parent / "summary.json"
            if summary_path.is_file():
                meta_src = json.loads(summary_path.read_text(encoding="utf-8")).get("run_source")
                returns_label = {"mock": "Mock run", "simulation": ""}.get(meta_src, "Recorded")
        save(12, figures.plot_fig12_training_curve(returns), returns_label)
    for number, run in runs.items():
        label = {"synthetic": "Synthetic", "mock": "Mock run"}.get(run.meta.get("source"), "")
        if number == 1:
            for figure_number, plot in [
                (13, figures.plot_fig13_commands_vs_fcs),
                (14, figures.plot_fig14_surfaces),
                (15, figures.plot_fig15_flaps),
            ]:
                save(figure_number, plot(run), label)
            for n, fig in enumerate(figures.plot_fig16_17_states(run), 16):
                save(n, fig, label)
        elif number == 2:
            for n, fig in enumerate(figures.plot_fig19_23_waypoint_series(run), 19):
                save(n, fig, label)
            save(24, tracks.plot_fig24_ground_track(run), label)
            save(25, tracks.plot_fig25_3d_track(run), label)
        else:
            save(26, figures.plot_fig26_step_noise(run), label)
    if comparison:
        label = "Synthetic" if synthetic else "Recorded tracks"
        save(27, tracks.plot_fig27_prey_chaser_windows(*comparison), label)
        save(28, tracks.plot_fig28_prey_chaser_map(*comparison), label)
    return written


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="artifacts/runs", help="synthetic or a saved run directory")
    parser.add_argument("--out", type=Path, default=Path("artifacts/figures"))
    parser.add_argument("--returns", type=Path, help="select a training returns.npy")
    args = parser.parse_args()
    try:
        paths = render(args.source, args.out, returns_path=args.returns)
    except ValueError as exc:
        parser.error(str(exc))
    print(f"Rendered {len(paths)} figures in {args.out}")


if __name__ == "__main__":
    main()
