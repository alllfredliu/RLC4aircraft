"""Following a prescribed sequence of stationary geographic waypoints."""

from dataclasses import astuple, dataclass
from math import sqrt
from pathlib import Path

import numpy as np

from rlc4aircraft.config import load_config
from rlc4aircraft.contracts import Command, Waypoint
from rlc4aircraft.geodesy import destination_point, haversine_m, initial_bearing_rad
from rlc4aircraft.scenarios.base import ScenarioBase, ScenarioConfig
from rlc4aircraft.units import ft_to_m, m_to_ft


@dataclass(frozen=True)
class WaypointGenerator:
    count: int = 10
    radius_max_m: float = 12000.0
    min_leg_m: float = 3000.0
    h_range_m: tuple[float, float] = (2000.0, 12500.0)
    max_dh_m: float = 2000.0

    @staticmethod
    def fixed(rows=None):
        if rows is None:
            path = Path(__file__).resolve().parents[3] / "configs/scenario2_waypoints.yaml"
            rows = load_config(path)["scenario"]["fixed_waypoints"]
        return tuple(Waypoint(*row, index=i) for i, row in enumerate(rows, start=1))

    def generate(self, lat, lon, h_m, *, seed=None):
        rng = np.random.default_rng(seed)
        if (
            self.count < 1
            or self.radius_max_m <= 0
            or not 0 <= self.min_leg_m < self.radius_max_m
            or self.h_range_m[0] > self.h_range_m[1]
            or self.max_dh_m < 0
        ):
            raise ValueError("invalid random waypoint constraints")
        points = []
        previous = (lat, lon)
        for i in range(1, self.count + 1):
            for _ in range(10000):
                candidate = destination_point(
                    lat, lon, rng.uniform(0, 360), self.radius_max_m * sqrt(rng.random())
                )
                if haversine_m(*previous, *candidate) >= self.min_leg_m:
                    break
            else:
                raise ValueError("could not sample a leg meeting min_leg_m")
            low = max(self.h_range_m[0], h_m - self.max_dh_m)
            high = min(self.h_range_m[1], h_m + self.max_dh_m)
            if low > high:
                raise ValueError("no reachable altitude inside h_range_m")
            h_m = rng.uniform(low, high)
            points.append(Waypoint(*candidate, h_m, i))
            previous = candidate
        return tuple(points)


class WaypointScenario(ScenarioBase):
    def __init__(
        self,
        waypoints=None,
        *,
        switch_radius_m=800.0,
        generator=None,
        seed=None,
        compat_printed=False,
        config=None,
    ):
        super().__init__(config or ScenarioConfig("scenario2", 255.0))
        if generator is not None and waypoints is not None:
            raise ValueError("choose a fixed or generated route")
        self.generator, self.seed = generator, seed
        self.waypoints = tuple(waypoints) if waypoints is not None else ()
        if not self.waypoints and generator is None:
            if waypoints is not None:
                raise ValueError("empty route")
            self.waypoints = WaypointGenerator.fixed()
        if switch_radius_m <= 0:
            raise ValueError("switch_radius_m must be positive")
        self.switch_radius_m = switch_radius_m
        self.compat_printed = compat_printed
        self.index, self.completed = 0, False
        self.route_seed = None

    def reset(self, telemetry, rng):
        self.index, self.completed = 0, False
        if self.generator is not None:
            self.route_seed = self.seed if self.seed is not None else int(rng.integers(2**32))
            self.waypoints = self.generator.generate(
                telemetry.lat_deg, telemetry.lon_deg, ft_to_m(telemetry.h_ft), seed=self.route_seed
            )

    def __call__(self, telemetry, step_index):
        position = telemetry.lat_deg, telemetry.lon_deg
        wp = self.waypoints[self.index]
        if haversine_m(*position, wp.lat_deg, wp.lon_deg) < self.switch_radius_m:
            if self.index + 1 < len(self.waypoints):
                self.index += 1
                wp = self.waypoints[self.index]
            else:
                self.completed = True
        bearing = initial_bearing_rad(*position, wp.lat_deg, wp.lon_deg, self.compat_printed)
        return Command(m_to_ft(wp.h_m), bearing, waypoint_index=wp.index)

    def observe(self, obs, info, env_config):
        return obs, dict(info, route_seed=self.route_seed)

    def metadata(self):
        return {
            "waypoints": [astuple(w) for w in self.waypoints],
            "route_seed": self.route_seed,
            "completed": self.completed,
        }
