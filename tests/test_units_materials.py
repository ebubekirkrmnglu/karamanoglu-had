import numpy as np
import pytest

from cfd.core import units
from cfd.physics.materials import builtin_materials
from cfd.physics.yplus import first_cell_height, yplus_from_wall_shear


def test_length_pressure_roundtrip():
    assert units.to_si(250, "length", "mm") == pytest.approx(0.25)
    assert units.convert(1, "pressure", "atm", "Pa") == pytest.approx(101325.0)
    assert units.convert(14.6959, "pressure", "psi", "atm") == pytest.approx(1.0, rel=1e-4)


def test_temperature_offsets():
    assert units.to_si(15, "temperature", "C") == pytest.approx(288.15)
    assert units.convert(32, "temperature", "F", "K") == pytest.approx(273.15)
    assert units.convert(0, "temperature", "K", "C") == pytest.approx(-273.15)


def test_invalid_unit_raises():
    with pytest.raises(KeyError):
        units.to_si(1, "length", "parsec")


def test_gauge_absolute():
    assert units.gauge_to_absolute(0.0, 101325.0) == 101325.0
    assert units.absolute_to_gauge(201325.0, 101325.0) == pytest.approx(100000.0)


def test_air_properties_isa():
    air = builtin_materials()["air"]
    T = 288.15
    assert float(air.speed_of_sound(T)) == pytest.approx(340.29, rel=2e-3)
    assert float(air.rho(101325.0, T)) == pytest.approx(1.225, rel=2e-3)
    assert float(air.mu(T)) == pytest.approx(1.789e-5, rel=1e-2)
    assert air.gamma == pytest.approx(1.4, rel=1e-2)


def test_first_cell_height_and_yplus_consistency():
    r = first_cell_height(1.0, 50.0, 1.0, 1.225, 1.789e-5)
    y = yplus_from_wall_shear(r["tau_w"], r["y_center"], 1.225, 1.789e-5)
    assert y == pytest.approx(1.0, rel=1e-9)
    assert 1e-6 < r["first_cell_height"] < 1e-4
