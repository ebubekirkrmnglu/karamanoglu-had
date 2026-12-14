"""First-cell-height *estimate* from a target y+ (flat-plate correlation).

This is a pre-processing estimate only (Schlichting: Cf = 0.026 Re_x^(-1/7)).
The actual y+ must be evaluated from the solved wall shear stress (post-processing).
"""
from __future__ import annotations

import math


def first_cell_height(y_plus: float, velocity: float, length: float, rho: float, mu: float) -> dict:
    """Return dict(Re, Cf, tau_w, u_tau, y_center, first_cell_height).

    ``y_center`` is the wall distance of the first cell *centre* (where y+ is evaluated);
    ``first_cell_height`` = 2*y_center for a cell-centred FVM solver.
    """
    if min(y_plus, velocity, length, rho, mu) <= 0:
        raise ValueError("all inputs must be positive")
    Re = rho * velocity * length / mu
    Cf = 0.026 * Re ** (-1.0 / 7.0)
    tau = 0.5 * Cf * rho * velocity**2
    u_tau = math.sqrt(tau / rho)
    y_c = y_plus * mu / (rho * u_tau)
    return dict(Re=Re, Cf=Cf, tau_w=tau, u_tau=u_tau, y_center=y_c, first_cell_height=2 * y_c)


def yplus_from_wall_shear(tau_w: float, y_center: float, rho: float, mu: float) -> float:
    """Exact definition y+ = rho * u_tau * y / mu, u_tau = sqrt(tau_w/rho)."""
    return rho * math.sqrt(abs(tau_w) / rho) * y_center / mu
