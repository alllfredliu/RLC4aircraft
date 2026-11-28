import math

import numpy as np
import pytest

from rlc4aircraft.geodesy import (
    destination_point,
    haversine_m,
    initial_bearing_deg,
    initial_bearing_rad,
    lla_to_ned,
    offset_point,
)


def test_haversine_identical():
    assert haversine_m(47, 122, 47, 122) == 0


def test_haversine_meridian():
    assert haversine_m(47, 122, 47.01, 122) == pytest.approx(1111.949, abs=0.01)


def test_haversine_parallel():
    assert haversine_m(47, 122, 47, 122.01) == pytest.approx(758.348, abs=0.01)


def test_haversine_symmetry():
    assert haversine_m(47, 122, 46, 130) == pytest.approx(haversine_m(46, 130, 47, 122), abs=1e-9)


def test_bearing_cardinal():
    assert initial_bearing_deg(47, 122, 47.01, 122) == pytest.approx(0, abs=1e-6)
    assert initial_bearing_deg(47, 122, 47, 122.01) == pytest.approx(89.9963, abs=1e-3)


def test_bearing_matches_printed_variant():
    rng = np.random.default_rng(42)
    # Local legs in the Fig. 24 region. Relative bearing error is not globally bounded.
    for _ in range(10000):
        lat, lon = rng.uniform(47, 47.28), rng.uniform(121.885, 122.07)
        dest = destination_point(lat, lon, rng.uniform(0, 360), rng.uniform(1, 10000))
        bearing = initial_bearing_rad(lat, lon, *dest)
        printed = initial_bearing_rad(lat, lon, *dest, compat_printed=True)
        assert abs(printed - bearing) < 0.003 * bearing
    assert initial_bearing_deg(30, 0, 60, 30, True) == pytest.approx(
        math.degrees(math.atan2(0.5 * math.cos(math.radians(30)), 0.75 - 0.25 * math.cos(math.radians(30))))
    )
    assert initial_bearing_deg(30, 0, 60, 30) != initial_bearing_deg(30, 0, 60, 30, True)


def test_bearing_wraps_north():
    assert 359 < initial_bearing_deg(47, 122, 47.1, 121.9999) < 360


def test_destination_point_inverse():
    for lat, lon, b, d in [(47, 122, 215, 12345), (-14, 179.99, 90, 27000)]:
        dest = destination_point(lat, lon, b, d)
        assert haversine_m(lat, lon, *dest) == pytest.approx(d, abs=0.1)
        assert initial_bearing_deg(lat, lon, *dest) == pytest.approx(b, abs=0.01)
    point = offset_point(47, 122, 1800, -720)
    assert lla_to_ned(*point, 300, 47, 122, 100) == pytest.approx((1800, -720, -200), abs=1e-5)


def test_geodetic_vs_geocentric_guard():
    # WGS84 surface relation between geocentric and geodetic latitude.
    f = 1 / 298.257223563
    geocentric = math.degrees(math.atan((1 - f) ** 2 * math.tan(math.radians(47))))
    assert lla_to_ned(47, 122, 0, 47, 122, 0) == (0, 0, 0)
    n, e, d = lla_to_ned(geocentric, 122, 0, 47, 122, 0)
    assert -22000 < n < -20500
    assert (e, d) == pytest.approx((0, 0), abs=1e-8)
