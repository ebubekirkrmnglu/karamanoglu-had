"""Turbulence quantities on inflow boundaries, specified the way ANSYS Fluent does it.

Fluent "Turbulence Specification Method" (velocity inlet, pressure outlet backflow, farfield):
  * "intensity_viscosity_ratio"  - Turbulent Intensity I [%] and Turbulent Viscosity Ratio mu_t/mu  (Fluent default: 5 %, 10)
  * "intensity_length_scale"     - Turbulent Intensity I [%] and Turbulent Length Scale l [m]
  * "viscosity_ratio"            - (Spalart-Allmaras) Turbulent Viscosity Ratio mu_t/mu
  * "modified_turbulent_viscosity" - (Spalart-Allmaras) nuTilde [m2/s] directly
Conversions (Fluent theory guide, "Determining Turbulence Parameters"):
  k = 3/2 (U I)^2
  eps = rho C_mu k^2 / mu_t          (viscosity ratio)   or   eps = C_mu^(3/4) k^(3/2) / l       (length scale)
  omega = rho k / mu_t               (viscosity ratio)   or   omega = k^(1/2) / (C_mu^(1/4) l)   (length scale)
  SA: mu_t/mu = chi fv1(chi), chi = nuTilde/nu  (solved for chi)   or   nuTilde = sqrt(3/2) U I l   (length scale)
C_mu = 0.09. U = velocity magnitude of the boundary (reference velocity for outlet backflow).
"""
from __future__ import annotations

import math

CMU = 0.09
CV1 = 7.1
METHODS = ("intensity_viscosity_ratio", "intensity_length_scale", "viscosity_ratio", "modified_turbulent_viscosity")
METHOD_LABELS = {
    "intensity_viscosity_ratio": "Intensity and Viscosity Ratio (yoğunluk + viskozite oranı)",
    "intensity_length_scale": "Intensity and Length Scale (yoğunluk + uzunluk ölçeği)",
    "viscosity_ratio": "Turbulent Viscosity Ratio (yalnız SA)",
    "modified_turbulent_viscosity": "Modified Turbulent Viscosity ν̃ (yalnız SA)",
}
DEFAULTS = {"turb_method": "intensity_viscosity_ratio", "turb_intensity": 0.05, "turb_viscosity_ratio": 10.0, "turb_length_scale": 0.01}


def chi_from_viscosity_ratio(r: float) -> float:
    """Solve chi * fv1(chi) = r, fv1 = chi^3/(chi^3 + cv1^3) (Newton; monotone, unique for r >= 0)."""
    if r <= 0:
        return 0.0
    x = max(r, (r * CV1**3) ** 0.25)
    for _ in range(100):
        c3 = x**3
        f = x * c3 / (c3 + CV1**3) - r
        df = (4 * x**3 * (c3 + CV1**3) - x * c3 * 3 * x**2) / (c3 + CV1**3) ** 2
        dx = f / df
        x = max(x - dx, 1e-12)
        if abs(dx) < 1e-14 * max(1.0, x):
            break
    return x


def inflow_values(params: dict, U: float, rho: float, mu: float) -> dict:
    """{nt, k, eps, omega, mut_ratio} for a boundary with the given Fluent-style turbulence parameters.
    Legacy key 'nutilda_ratio' (v0.5) is honoured for SA when no method is given."""
    nu = mu / rho
    p = dict(DEFAULTS)
    legacy = "nutilda_ratio" in params and "turb_method" not in params
    p.update({k: v for k, v in params.items() if k in DEFAULTS})
    method = p["turb_method"]
    if method not in METHODS:
        raise ValueError(f"unknown turbulence specification method '{method}'")
    I = float(p["turb_intensity"])
    U = max(float(U), 1e-12)
    k = 1.5 * (U * I) ** 2
    if method in ("intensity_viscosity_ratio", "viscosity_ratio"):
        r = float(p["turb_viscosity_ratio"])
        mut = max(r, 1e-12) * mu
        eps = rho * CMU * k * k / mut
        omega = rho * k / mut
        nt = chi_from_viscosity_ratio(r) * nu
    elif method == "intensity_length_scale":
        lsc = float(p["turb_length_scale"])
        if lsc <= 0:
            raise ValueError("turbulent length scale must be > 0")
        eps = CMU**0.75 * k**1.5 / lsc
        omega = math.sqrt(k) / (CMU**0.25 * lsc)
        nt = math.sqrt(1.5) * U * I * lsc
        r = rho * CMU * k * k / eps / mu
    else:                                                     # modified turbulent viscosity (SA)
        nt = float(params.get("nutilda", 3.0 * nu))
        chi = nt / nu
        r = chi * chi**3 / (chi**3 + CV1**3)
        mut = max(r, 1e-12) * mu
        eps = rho * CMU * k * k / mut
        omega = rho * k / mut
    if legacy:
        nt = float(params["nutilda_ratio"]) * nu
    return {"nt": nt, "k": k, "eps": eps, "omega": omega, "mut_ratio": r}
