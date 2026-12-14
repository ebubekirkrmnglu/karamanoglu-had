"""Capability matrix of THIS platform's own solver.

Honesty rule: a feature is "implemented" only when the solver code solves it AND a
validation test exists.
The GUI reads this table; selections are never silently changed.
"""
from __future__ import annotations

from ..core.case import Issue

TURBULENCE = {
    "laminar":            dict(dims=(2, 3), regimes=("incompressible", "compressible"), status="partial", stage=2),
    "spalart_allmaras":   dict(dims=(2, 3), regimes=("incompressible", "compressible"), status="partial", stage=3),
    "sst_k_omega":        dict(dims=(2, 3), regimes=("incompressible", "compressible"), status="partial", stage=5),
    "k_epsilon":          dict(dims=(2, 3), regimes=("incompressible", "compressible"), status="partial", stage=5),
    "rng_k_epsilon":      dict(dims=(2, 3), regimes=("incompressible", "compressible"), status="partial", stage=6),
    "realizable_k_epsilon": dict(dims=(2, 3), regimes=("incompressible", "compressible"), status="partial", stage=6),
    "k_omega":            dict(dims=(2, 3), regimes=("incompressible", "compressible"), status="partial", stage=6),
    "transition_sst":     dict(dims=(2, 3), regimes=("incompressible", "compressible"), status="planned", stage=8),
    "rsm":                dict(dims=(3,), regimes=("incompressible", "compressible"), status="planned", stage=8),
    "les":                dict(dims=(3,), regimes=("incompressible", "compressible"), status="planned", stage=8, transient_only=True),
    "des_iddes":          dict(dims=(3,), regimes=("incompressible", "compressible"), status="planned", stage=8, transient_only=True),
}

# (turbulence model, dim, regime, time) combinations that the solver really solves AND that have validation tests
#   laminar 2-D: Ghia cavity, Poiseuille, Couette; Spalart-Allmaras 2-D: NASA TMR flat plate (Cf, CD vs CFL3D/FUN3D), NACA 0012
#   k-epsilon (standard / RNG / realizable, Enhanced Wall Treatment), Wilcox k-omega, SST k-omega 2-D: TMR flat plate for every
#   model (Cf(x=0.97), CD within +-5 % of CFL3D), NACA 0012 Re 6e6 (CL, CD vs TMR)
RANS_2EQ = ("k_epsilon", "rng_k_epsilon", "realizable_k_epsilon", "k_omega", "sst_k_omega")
IMPLEMENTED = {("laminar", 2, "incompressible", "steady"), ("spalart_allmaras", 2, "incompressible", "steady")} | \
    {(m, 2, "incompressible", "steady") for m in RANS_2EQ}
# runs (C++ engine) but only consistency-tested, NOT validated against reference data
EXPERIMENTAL = {("laminar", 3, "incompressible", "steady"), ("spalart_allmaras", 3, "incompressible", "steady")} | \
    {(m, 3, "incompressible", "steady") for m in RANS_2EQ}
# engine restrictions (the NumPy reference engine is laminar only)
CPP_ONLY = {"spalart_allmaras", *RANS_2EQ}

PRESSURE_COUPLING = {
    "simple": dict(regimes=("incompressible",), status="implemented"),
    "simplec": dict(regimes=("incompressible",), status="implemented"),
    "piso": dict(regimes=("incompressible",), status="planned"),
    "density_based_implicit": dict(regimes=("compressible",), status="planned"),
}


def check_selection(dim: int, regime: str, time: str, turbulence: str) -> list[Issue]:
    """Validate a model selection against the matrix; reports, never alters."""
    out: list[Issue] = []
    t = TURBULENCE.get(turbulence)
    if t is None:
        return [Issue("error", f"Unknown turbulence model '{turbulence}'.")]
    if dim not in t["dims"]:
        out.append(Issue("error", f"'{turbulence}' is not available for {dim}-D in this platform."))
    if regime not in t["regimes"]:
        out.append(Issue("error", f"'{turbulence}' is not available for {regime} flow."))
    if t.get("transient_only") and time != "transient":
        out.append(Issue("error", f"'{turbulence}' requires a transient simulation."))
    if (turbulence, dim, regime, time) in EXPERIMENTAL:
        out.append(Issue("info", f"'{turbulence}' ({dim}-D, {regime}, {time}) is experimental: it runs (C++ engine only) but is not validated yet."))
    elif (turbulence, dim, regime, time) not in IMPLEMENTED:
        out.append(Issue("warning", f"'{turbulence}' ({dim}-D, {regime}, {time}) is planned (target stage {t['stage']}); the solver cannot run it yet."))
    return out


def residual_variables(dim: int, regime: str, energy: bool, turbulence: str) -> list[str]:
    """Names of the equations whose residuals the solver monitor shows for a given setup."""
    names = ["continuity", "x-velocity", "y-velocity"]
    if dim == 3:
        names.append("z-velocity")
    if energy or regime == "compressible":
        names.append("energy")
    names += {
        "laminar": [], "les": [],
        "spalart_allmaras": ["nuTilde"],
        "k_epsilon": ["k", "epsilon"], "rng_k_epsilon": ["k", "epsilon"], "realizable_k_epsilon": ["k", "epsilon"],
        "k_omega": ["k", "omega"], "sst_k_omega": ["k", "omega"],
        "transition_sst": ["k", "omega", "intermittency", "Re_theta"],
        "rsm": ["uu", "vv", "ww", "uv", "uw", "vw", "epsilon"],
        "des_iddes": ["k", "omega"],
    }.get(turbulence, [])
    return names


# Standard published model constants (NASA Turbulence Modeling Resource, Launder & Spalding 1974,
# Yakhot et al. 1992 (RNG), Shih et al. 1995 (realizable), Wilcox 1988, Menter 1994 (SST)).
MODEL_CONSTANTS = {
    "laminar": {},
    # version implemented: standard SA without the ft2 term ("SA-noft2", NASA TMR), S-tilde limiter cv2/cv3 (TMR note 1c)
    "spalart_allmaras": {"cb1": 0.1355, "cb2": 0.622, "sigma": 2 / 3, "kappa": 0.41, "cw1": 0.1355 / 0.41**2 + 1.622 / (2 / 3), "cw2": 0.3,
                         "cw3": 2.0, "cv1": 7.1, "cv2": 0.7, "cv3": 0.9, "note": "ft2 = 0 (fully turbulent); no wall functions (y+ ~ 1)"},
    "k_epsilon": {"Cmu": 0.09, "C1e": 1.44, "C2e": 1.92, "sigma_k": 1.0, "sigma_e": 1.3,
                  "note": "Enhanced Wall Treatment (two-layer, Wolfshtein 1969 / Chen & Patel 1988: Re_y* = 200, A_mu = 70, A_eps = 2 Cl*)"},
    "rng_k_epsilon": {"Cmu": 0.0845, "C1e": 1.42, "C2e": 1.68, "sigma_k": 0.7194, "sigma_e": 0.7194, "eta0": 4.38, "beta": 0.012},
    "realizable_k_epsilon": {"C2": 1.9, "sigma_k": 1.0, "sigma_e": 1.2, "A0": 4.04,
                             "note": "C1 = max(0.43, eta/(eta+5)), Cmu = 1/(A0 + As U* k/eps) (Shih et al. 1995); Enhanced Wall Treatment"},
    "k_omega": {"beta_star": 0.09, "beta": 0.075, "alpha": 5 / 9, "sigma_k": 0.5, "sigma_w": 0.5,
                "note": "Wilcox (1988); production limiter Pk <= 10 beta* rho k omega; omega_wall = 60 nu/(beta d1^2)"},
    "sst_k_omega": {"beta_star": 0.09, "a1": 0.31, "sigma_k1": 0.85, "sigma_w1": 0.5, "beta1": 0.075, "gamma1": 5 / 9,
                    "sigma_k2": 1.0, "sigma_w2": 0.856, "beta2": 0.0828, "gamma2": 0.44,
                    "note": "SST-2003 (Menter, Kuntz & Langtry 2003; NASA TMR): strain-based mu_t limiter, Pk <= 10 beta* rho k omega"},
}
MODEL_CONSTANTS["transition_sst"] = dict(MODEL_CONSTANTS["sst_k_omega"], note="plus transition correlation constants (planned)")
MODEL_CONSTANTS["des_iddes"] = dict(MODEL_CONSTANTS["sst_k_omega"], note="plus DES length-scale constants (planned)")
MODEL_CONSTANTS["rsm"] = {"note": "RSM constants will be defined when the model is implemented"}
MODEL_CONSTANTS["les"] = {"note": "Smagorinsky/WALE constants will be defined when the model is implemented"}
