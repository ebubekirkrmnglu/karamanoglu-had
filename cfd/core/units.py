"""Unit conversion.

Internal rule: every stored physical value is in SI. Conversion happens only
at the GUI / file boundary through :func:`to_si` and :func:`from_si`.
"""
from __future__ import annotations

import numpy as np

# factor: value_in_SI = value * factor
_FACTORS: dict[str, dict[str, float]] = {
    "length": {"m": 1.0, "mm": 1e-3, "cm": 1e-2, "um": 1e-6, "in": 0.0254, "ft": 0.3048},
    "velocity": {"m/s": 1.0, "km/h": 1 / 3.6, "ft/s": 0.3048, "knot": 1852 / 3600},
    "pressure": {
        "Pa": 1.0, "kPa": 1e3, "MPa": 1e6, "bar": 1e5, "atm": 101325.0,
        "psi": 6894.757293168, "mmHg": 133.322387415,
    },
    "density": {"kg/m3": 1.0, "g/cm3": 1000.0, "lb/ft3": 16.01846337},
    "dynamic_viscosity": {"Pa.s": 1.0, "cP": 1e-3, "lb/(ft.s)": 1.488163944},
    "kinematic_viscosity": {"m2/s": 1.0, "cSt": 1e-6, "ft2/s": 0.09290304},
    "time": {"s": 1.0, "ms": 1e-3, "min": 60.0, "h": 3600.0},
    "mass_flow": {"kg/s": 1.0, "g/s": 1e-3, "kg/h": 1 / 3600, "lb/s": 0.45359237},
    "angle": {"rad": 1.0, "deg": np.pi / 180.0},
    "specific_heat": {"J/(kg.K)": 1.0, "kJ/(kg.K)": 1e3},
    "thermal_conductivity": {"W/(m.K)": 1.0},
    "heat_flux": {"W/m2": 1.0, "kW/m2": 1e3},
    "dimensionless": {"-": 1.0, "%": 0.01},
}

# temperature handled separately because of offsets: T_K = a * value + b
_TEMP = {"K": (1.0, 0.0), "C": (1.0, 273.15), "F": (5 / 9, 273.15 - 32 * 5 / 9), "R": (5 / 9, 0.0)}


def quantities() -> list[str]:
    return sorted(list(_FACTORS) + ["temperature"])


def units_for(quantity: str) -> list[str]:
    if quantity == "temperature":
        return list(_TEMP)
    try:
        return list(_FACTORS[quantity])
    except KeyError as exc:
        raise KeyError(f"Unknown quantity '{quantity}'") from exc


def to_si(value, quantity: str, unit: str):
    """Convert ``value`` given in ``unit`` to SI."""
    value = np.asarray(value, dtype=float) if not np.isscalar(value) else float(value)
    if quantity == "temperature":
        a, b = _TEMP[_check(unit, _TEMP, quantity)]
        return a * value + b
    return value * _FACTORS[quantity][_check(unit, _FACTORS[quantity], quantity)]


def from_si(value, quantity: str, unit: str):
    """Convert an SI ``value`` to ``unit``."""
    value = np.asarray(value, dtype=float) if not np.isscalar(value) else float(value)
    if quantity == "temperature":
        a, b = _TEMP[_check(unit, _TEMP, quantity)]
        return (value - b) / a
    return value / _FACTORS[quantity][_check(unit, _FACTORS[quantity], quantity)]


def convert(value, quantity: str, from_unit: str, to_unit: str):
    return from_si(to_si(value, quantity, from_unit), quantity, to_unit)


def _check(unit: str, table: dict, quantity: str) -> str:
    if unit not in table:
        raise KeyError(f"Unit '{unit}' is not valid for '{quantity}'. Valid: {list(table)}")
    return unit


def gauge_to_absolute(p_gauge, p_operating):
    """Absolute pressure = gauge + operating (reference) pressure, all in Pa."""
    return np.asarray(p_gauge) + p_operating if not np.isscalar(p_gauge) else p_gauge + p_operating


def absolute_to_gauge(p_abs, p_operating):
    return np.asarray(p_abs) - p_operating if not np.isscalar(p_abs) else p_abs - p_operating
