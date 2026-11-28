"""Measure the packaged F-16 model with fixed inputs and fresh ICs for each sample."""

import argparse
import csv
import math
import time
import xml.etree.ElementTree as ET
from dataclasses import astuple, fields, replace
from pathlib import Path

import jsbsim
import numpy as np

from rlc4aircraft.config import build_env_config, load_config
from rlc4aircraft.contracts import AircraftTelemetry, EnvConfig
from rlc4aircraft.env import properties as p
from rlc4aircraft.env.aircraft import read_telemetry
from rlc4aircraft.env.ic import apply_initial_condition
from rlc4aircraft.units import rad_to_deg

CONFIG = Path(__file__).resolve().parents[1] / "configs/default.yaml"
DEFAULT_OUT = Path("artifacts/probe/jsbsim_probe.md")


def initial_sample(cfg: EnvConfig, *, gear_up=False):
    fdm = jsbsim.FGFDMExec(cfg.aircraft.root_dir)
    fdm.set_debug_level(0)
    fdm.set_dt(cfg.termination.physics_dt_s)
    if not fdm.load_model(cfg.aircraft.model):
        raise RuntimeError(f"Could not load {cfg.aircraft.model}")
    fdm.disable_output()
    apply_initial_condition(fdm, cfg, np.random.default_rng(0), retract_gear=gear_up)
    if gear_up:
        fdm[p.GEAR_CMD] = 0
        fdm[p.GEAR_POS] = 0
    else:
        fdm[p.GEAR_CMD] = 1
        fdm[p.GEAR_POS] = 1
    if not fdm.run_ic():
        raise RuntimeError("JSBSim could not initialize the sample")
    fdm.get_propulsion().init_running(0)
    return fdm


def alpha_sample(cfg: EnvConfig, alpha: float, *, gear_up=True):
    speed = cfg.ic.u_fps
    ic = replace(cfg.ic, u_fps=speed * math.cos(alpha), w_fps=speed * math.sin(alpha))
    return initial_sample(replace(cfg, ic=ic), gear_up=gear_up)


def free_response(cfg: EnvConfig):
    fdm = initial_sample(cfg)
    telemetry = [read_telemetry(fdm)]
    start = time.perf_counter_ns()
    for _ in range(cfg.termination.max_steps):
        for _ in range(cfg.termination.substeps):
            if not fdm.run():
                raise RuntimeError("JSBSim stopped during the free response")
            if fdm[p.H_FT] <= cfg.termination.h_min_ft:
                raise RuntimeError("Free response reached the altitude guard")
        telemetry.append(read_telemetry(fdm))
    ms_per_step = (time.perf_counter_ns() - start) / 1e6 / cfg.termination.max_steps
    return telemetry, ms_per_step


def write_report(out: Path):
    cfg = build_env_config(load_config(CONFIG))
    out.parent.mkdir(parents=True, exist_ok=True)
    fdm = initial_sample(cfg)
    catalog = [line for line in fdm.get_property_catalog() if line.startswith(p.ENGINE_PREFIX)]
    print("\n".join(catalog))
    root = Path(jsbsim.get_default_root_dir())
    model = ET.parse(root / "aircraft" / cfg.aircraft.model / f"{cfg.aircraft.model}.xml")
    gain = model.findtext(f".//pure_gain[@name='{p.THROTTLE_GAIN}']/gain")
    if gain is None:
        raise RuntimeError("Throttle gain element missing from the model")
    nodes = fdm.get_property_manager()
    lines = [
        "# JSBSim open-loop F-16 probe",
        "",
        f"Version {jsbsim.__version__}, default data root `{root}`.",
        "",
        "## Engine catalog",
        "",
        "```",
        *catalog,
        "```",
        "",
        (
            f"Engine count {fdm.get_propulsion().get_num_engines()}. "
            f"Unindexed node {nodes.hasNode(p.THRUST)}, [0] {nodes.hasNode(p.THRUST_0)}, "
            f"[1] {nodes.hasNode(p.THRUST_1)}. "
            f"Unindexed and [0] thrust readings in lbf are {fdm[p.THRUST]:.6f} and {fdm[p.THRUST_0]:.6f}."
        ),
        "",
        "## Integrator defaults",
        "",
    ]
    for name in (p.RATE_ROTATIONAL, p.RATE_TRANSLATIONAL, p.POSITION_ROTATIONAL, p.POSITION_TRANSLATIONAL):
        lines.append(f"- `{name}` = {fdm[name]:g}")
    lines.extend(
        [
            "",
            "## Throttle sweep",
            "",
            (
                f"Packaged XML gain {float(gain):g}. "
                "Each row starts from the same airborne IC with a running engine and is sampled "
                "one physics tick after the command. Thrust includes the engine transient."
            ),
            "",
            "| Command | Position | Thrust (lbf) |",
            "|---:|---:|---:|",
        ]
    )
    for throttle in (0, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0):
        sample = initial_sample(cfg)
        sample[p.THROTTLE_CMD] = throttle
        if not sample.run():
            raise RuntimeError("JSBSim stopped during the throttle sweep")
        lines.append(f"| {throttle:g} | {sample[p.THROTTLE_POS]:.6f} | {sample[p.THRUST]:.6f} |")
    lines.extend(
        [
            "",
            "## Flap schedule at initialization",
            "",
            (
                "LEF angle is the scheduled position converted from radians. "
                "The two gear settings isolate the condition for the upper schedule."
            ),
            "",
            "| Alpha (rad) | Gear position | LEF (deg) | LEF norm | TEF norm | Generic flap | CAS (kt) |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for gear_up in (False, True):
        for alpha in (0, 0.05, 0.09, 0.15, 0.3):
            sample = alpha_sample(cfg, alpha, gear_up=gear_up)
            lines.append(
                f"| {sample[p.ALPHA]:.4f} | {sample[p.GEAR_POS]:g} | "
                f"{rad_to_deg(sample[p.LEF_RAD]):.3f} | {sample[p.LEF]:.9f} | "
                f"{sample[p.TEF]:.6f} | {sample[p.FLAP]:.6f} | {sample[p.VC]:.4f} |"
            )
    snapshots, ms = free_response(cfg)
    csv_path = out.with_name("free_response.csv")
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(field.name for field in fields(AircraftTelemetry))
        writer.writerows(astuple(snapshot) for snapshot in snapshots)
    loss = snapshots[0].h_ft - min(snapshot.h_ft for snapshot in snapshots)
    lines.extend(
        [
            "",
            "## Free response",
            "",
            (
                f"Seed 0, engine running, model-default gear position {fdm[p.GEAR_POS]:g}, "
                f"neutral sticks, throttle {cfg.aircraft.throttle_ic:g}, no trim. "
                f"At {snapshots[-1].sim_time_s:.3f} s altitude was {snapshots[-1].h_ft:.3f} ft. "
                f"Maximum altitude loss was {loss:.3f} ft. "
                f"The 2000 ft acceptance criterion {'passed' if loss < 2000 else 'failed'}."
            ),
            "",
            (
                f"TEF norm ranged from {min(s.tef_pos_norm for s in snapshots):.6f} to "
                f"{max(s.tef_pos_norm for s in snapshots):.6f} during the run."
            ),
            "",
            (
                f"Mean {ms:.4f} ms for {cfg.termination.substeps} physics ticks, "
                "including altitude reads on each tick and one telemetry snapshot. "
                "Timing excludes initialization, CSV I/O and Gymnasium overhead."
            ),
            "",
            f"[Free-response samples]({csv_path.name})",
            "",
        ]
    )
    out.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    write_report(parser.parse_args().out)
