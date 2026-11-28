"""Spherical navigation using geodetic latitude in degrees (JSBSim lat-geod-deg)."""

import math

from rlc4aircraft.units import EARTH_RADIUS_M


def haversine_m(lat1, lon1, lat2, lon2):
    p, q = map(math.radians, (lat1, lat2))
    dl = math.radians(lon2 - lon1)
    a = math.sin((q - p) / 2) ** 2 + math.cos(p) * math.cos(q) * math.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_M * math.asin(math.sqrt(min(1.0, max(0.0, a))))


def initial_bearing_rad(lat1, lon1, lat2, lon2, compat_printed=False):
    """Forward azimuth clockwise from north. E3 optionally uses the printed numerator."""
    p, q = map(math.radians, (lat1, lat2))
    dl = math.radians(lon2 - lon1)
    y = math.sin(dl) * math.cos(p if compat_printed else q)
    x = math.cos(p) * math.sin(q) - math.sin(p) * math.cos(q) * math.cos(dl)
    return math.atan2(y, x) % math.tau


def initial_bearing_deg(lat1, lon1, lat2, lon2, compat_printed=False):
    return math.degrees(initial_bearing_rad(lat1, lon1, lat2, lon2, compat_printed)) % 360


def destination_point(lat, lon, bearing_deg, dist_m):
    """Spherical direct problem; return (geodetic latitude, longitude) in degrees."""
    p, b = map(math.radians, (lat, bearing_deg))
    d = dist_m / EARTH_RADIUS_M
    sin_q = math.sin(p) * math.cos(d) + math.cos(p) * math.sin(d) * math.cos(b)
    q = math.asin(max(-1.0, min(1.0, sin_q)))
    dl = math.atan2(math.sin(b) * math.sin(d) * math.cos(p), math.cos(d) - math.sin(p) * math.sin(q))
    return math.degrees(q), (lon + math.degrees(dl) + 180) % 360 - 180


def offset_point(lat, lon, north_m, east_m):
    return destination_point(lat, lon, math.degrees(math.atan2(east_m, north_m)), math.hypot(north_m, east_m))


def lla_to_ned(lat, lon, h_m, lat0, lon0, h0_m):
    """Local north/east arc distances and down in m. Both latitudes must be geodetic.

    Mixing geocentric and geodetic latitude near 47° introduces ~21 km of north error.
    """
    distance = haversine_m(lat0, lon0, lat, lon)
    azimuth = initial_bearing_rad(lat0, lon0, lat, lon)
    return distance * math.cos(azimuth), distance * math.sin(azimuth), h0_m - h_m
