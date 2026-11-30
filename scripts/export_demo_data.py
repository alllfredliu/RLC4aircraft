"""Regenerate the offline replay from full_train and full_eval.

Run PYTHONPATH=src uv run --frozen python scripts/export_demo_data.py,
then open web_demo/index.html or run python3 -m http.server --directory web_demo.
"""

import json
from pathlib import Path

import numpy as np

from rlc4aircraft.units import DEG_PER_RAD, M_PER_FT

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "artifacts" / "runs"

# Output name, archive channel, display-unit scale, decimal places.
TRACK = [
    ("lat", "lat_deg", 1, 6),
    ("lon", "lon_deg", 1, 6),
    ("alt", "h_ft", M_PER_FT, 2),
    ("hdg", "psi_rad", DEG_PER_RAD, 2),
]
INSTRUMENTS = [
    ("time", "sim_time_s", 1, 3),
    ("roll", "phi_rad", DEG_PER_RAD, 2),
    ("pitch", "theta_rad", DEG_PER_RAD, 2),
    ("alpha", "alpha_rad", DEG_PER_RAD, 2),
    ("beta", "beta_rad", DEG_PER_RAD, 2),
    ("cas", "vc_kts", 1, 1),
    ("mach", "mach", 1, 3),
    ("load", "nz_g", 1, 3),
    ("lef", "lef_pos_norm", 1, 3),
    ("throttle", "throttle_pos_norm", 1, 5),
    ("altRef", "cmd_h_c_ft", M_PER_FT, 2),
    ("hdgRef", "cmd_psi_c_rad", DEG_PER_RAD, 2),
    ("aileron", "aileron_pos_rad", 1 / 0.375, 3),
    ("elevator", "elevator_pos_rad", 1 / 0.436, 3),
    ("rudder", "rudder_pos_rad", 1 / 0.524, 3),
]


def rounded(values, digits):
    return np.asarray(values, dtype=float).round(digits).tolist()


def columns(archive, fields):
    return {name: rounded(archive[key] * scale, places) for name, key, scale, places in fields}


def read_scenario(number):
    directory = RUNS / "full_eval" / f"scenario{number}"
    primary = directory / "prey" if number == 4 else directory
    meta = json.loads((directory / "result.json").read_text())["meta"]
    with np.load(primary / "telemetry.npz") as archive:
        times = archive["sim_time_s"]
        data = columns(archive, TRACK + INSTRUMENTS)
        data["wp"] = archive["cmd_waypoint_index"].tolist()
        if number == 3:
            data.update(
                columns(
                    archive,
                    [
                        ("altSensor", "sensor_h_ft", M_PER_FT, 2),
                        ("hdgSensor", "sensor_psi_rad", DEG_PER_RAD, 2),
                    ],
                )
            )
    with np.load(primary / "actions.npz") as archive:
        for key, values in zip(
            ("aileron", "elevator", "rudder", "throttle"), archive["actions"].T, strict=True
        ):
            data[key + "Cmd"] = rounded(values, 3)
    if len(times) == 0 or np.any(np.diff(times) <= 0) or any(len(v) != len(times) for v in data.values()):
        raise ValueError(f"Misaligned or missing telemetry in {primary}")
    scenario = {"data": data, "dt": meta["control_dt_s"], "waypoints": meta.get("waypoints", [])}
    if number == 4:
        with (
            np.load(directory / "chaser" / "telemetry.npz") as chaser,
            np.load(directory / "engagement.npz") as pair,
        ):
            if not all(np.array_equal(a["sim_time_s"], times) for a in (chaser, pair)):
                raise ValueError("Dual-aircraft timestamps disagree")
            scenario["chaser"] = columns(chaser, TRACK)
            data["range"] = rounded(pair["range_m"], 1)
    return scenario


def main():
    data = {
        "scenarios": [read_scenario(n) for n in range(1, 5)],
        "returns": rounded(np.load(RUNS / "full_train" / "returns.npy"), 2),
    }
    payload = "window.FLIGHT_REPLAY = " + json.dumps(data, separators=(",", ":"), allow_nan=False) + ";\n"
    if len(payload.encode()) >= 1_500_000:
        raise ValueError("Export exceeds the 1.5 MB replay budget")
    target = ROOT / "web_demo" / "demo_data.js"
    target.parent.mkdir(exist_ok=True)
    target.write_text(payload, encoding="utf-8")
    print(f"{target.relative_to(ROOT)}  {target.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
