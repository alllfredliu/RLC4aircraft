import math

import pytest

from rlc4aircraft.units import (
    KT_PER_MPS,
    deg_to_rad,
    fps_to_mps,
    ft_to_m,
    m_to_ft,
    mps_to_fps,
    rad_to_deg,
)


def test_altitude_units():
    assert ft_to_m(30_000) == pytest.approx(9144)
    assert m_to_ft(8229.6) == pytest.approx(27_000)


def test_speed_units():
    assert fps_to_mps(750) == pytest.approx(228.6)
    assert mps_to_fps(228.6) == pytest.approx(750)
    assert KT_PER_MPS * (1852 / 3600) == pytest.approx(1.0)


def test_angle_units():
    assert deg_to_rad(-90) == pytest.approx(-math.pi / 2)
    assert rad_to_deg(2 * math.pi) == pytest.approx(360)
