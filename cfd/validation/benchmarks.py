"""Benchmark problems for the incompressible 2-D solver: each returns metrics + pass/fail against an
acceptance criterion that is fixed *before* looking at the result (documented in docs/VALIDATION.md)."""
from __future__ import annotations

import numpy as np

from ..mesh.generate.structured import perturb_interior_nodes, quads_to_triangles, rect_hgrid
from ..post.sampling import FieldSampler
from ..solver.incompressible import IncompressibleSettings, IncompressibleSolver
from .errors import error_measures, observed_order
from .ghia import GHIA_U, GHIA_V100, GHIA_V100_X, GHIA_Y

NOSLIP = {"type": "wall_noslip", "params": {}}


def make_variant(mesh, kind: str):
    """Mesh variants used to test non-orthogonal / skewed cells: cartesian | triangles | perturbed | perturbed_tri."""
    if kind == "cartesian":
        return mesh
    if kind == "triangles":
        return quads_to_triangles(mesh)
    if kind == "perturbed":
        return perturb_interior_nodes(mesh, 0.4)
    if kind == "perturbed_tri":
        return perturb_interior_nodes(quads_to_triangles(mesh), 0.2)
    raise ValueError(f"unknown mesh variant '{kind}'")


class _CppResult:
    """Adapter giving the C++ engine's result the same interface as the NumPy solver (fields, boundary_data, iteration)."""

    def __init__(self, mesh, bcs, res, threads):
        from ..solver import cpp_backend
        self.fields_ = res["fields"]
        self._bd = cpp_backend.boundary_values(mesh, res["topo"], res["geo"], bcs, res["fields"])
        recs = res["records"]
        self.iteration = res["done"]["iterations"]
        self.last = dict(recs[-1]) if recs else {}
        self.last["converged"] = res["done"]["status"] == "converged"
        self.done = res["done"]

    def fields(self):
        return self.fields_

    def boundary_data(self):
        return self._bd


def _solve(mesh, bcs, rho, mu, settings, engine: str = "python", **kw):
    if engine == "cpp":
        import tempfile
        from ..solver import cpp_backend
        res = cpp_backend.solve(mesh, bcs, rho, mu, settings, tempfile.mkdtemp(), threads=kw.get("threads", 0), p_operating=0.0)
        r = _CppResult(mesh, bcs, res, kw.get("threads", 0))
        return r, r.last
    s = IncompressibleSolver(mesh, bcs, rho, mu, settings, p_operating=0.0, **kw)
    last = s.run()
    return s, last


def lid_driven_cavity(Re: int = 100, n: int = 64, convection: str = "linear_upwind", coupling: str = "simple",
                      max_iterations: int = 3000, tol: float = 1e-7, mesh: str = "cartesian", engine: str = "python") -> dict:
    """Unit square cavity, lid speed 1, rho=1, mu=1/Re. Compares u(y) on x=0.5 with Ghia et al. (1982)."""
    m = make_variant(rect_hgrid(n, n, patch_names=("wall_bottom", "wall_right", "lid", "wall_left")), mesh)
    bcs = {"wall_bottom": NOSLIP, "wall_right": NOSLIP, "wall_left": NOSLIP,
           "lid": {"type": "wall_moving", "params": {"wall_velocity_x": 1.0, "wall_velocity_y": 0.0}}}
    au, ap = (0.7, 0.3) if coupling == "simple" else (0.9, 0.9)
    st = IncompressibleSettings(coupling=coupling, convection=convection, alpha_u=au, alpha_p=ap, max_iterations=max_iterations,
                                residual_targets={"continuity": tol, "x-velocity": tol, "y-velocity": tol})
    s, last = _solve(m, bcs, 1.0, 1.0 / Re, st, engine)
    f, b = s.fields(), s.boundary_data()
    smp = FieldSampler(f["cell_centers"], f, b)
    u = smp.at("u", np.column_stack([np.full_like(GHIA_Y, 0.5), GHIA_Y]))
    err = error_measures(u, GHIA_U[Re])
    out = {"case": f"cavity Re={Re} {n}x{n} {mesh} {convection}/{coupling} [{engine}]", "iterations": s.iteration, "converged": bool(last.get("converged")),
           "u_error": err, "mass_imbalance": last.get("mass_imbalance")}
    if Re == 100:
        v = smp.at("v", np.column_stack([GHIA_V100_X, np.full_like(GHIA_V100_X, 0.5)]))
        out["v_error"] = error_measures(v, GHIA_V100)
    return out


def poiseuille(n_x: int = 80, n_y: int = 24, Re: float = 10.0, H: float = 1.0, L: float = 10.0, mesh: str = "cartesian", engine: str = "python") -> dict:
    """Planar channel, uniform inlet (mean speed 1), pressure outlet. Developed profile at x=0.8L must match
    u = 6 Ubar (y/H)(1-y/H) and the pressure gradient dp/dx = -12 mu Ubar/H^2."""
    mu = 1.0 * H / Re
    m = make_variant(rect_hgrid(n_x, n_y, L, H, patch_names=("wall_bottom", "outlet", "wall_top", "inlet")), mesh)
    bcs = {"wall_bottom": NOSLIP, "wall_top": NOSLIP, "inlet": {"type": "velocity_inlet", "params": {"velocity_magnitude": 1.0}},
           "outlet": {"type": "pressure_outlet", "params": {"static_pressure_abs": 0.0}}}
    st = IncompressibleSettings(convection="linear_upwind", max_iterations=3000,
                                residual_targets={"continuity": 1e-8, "x-velocity": 1e-8, "y-velocity": 1e-8})
    s, last = _solve(m, bcs, 1.0, mu, st, engine)
    f, b = s.fields(), s.boundary_data()
    smp = FieldSampler(f["cell_centers"], f, b)
    ys = np.linspace(0.0, H, 41)
    u = smp.at("u", np.column_stack([np.full_like(ys, 0.8 * L), ys]))
    ue = 6.0 * (ys / H) * (1 - ys / H)
    err = error_measures(u, ue)
    px = lambda x: float(np.nanmean(smp.at("p", np.column_stack([np.full(21, x), np.linspace(0.1 * H, 0.9 * H, 21)]))))
    dpdx = (px(0.85 * L) - px(0.6 * L)) / (0.25 * L)
    return {"case": f"poiseuille Re={Re} {n_x}x{n_y} {mesh} [{engine}]", "iterations": s.iteration, "converged": bool(last.get("converged")),
            "u_error": err, "dpdx": dpdx, "dpdx_exact": -12.0 * mu / H**2, "dpdx_rel_error": abs(dpdx / (-12.0 * mu / H**2) - 1.0)}


def couette(n_x: int = 20, n_y: int = 20, U: float = 1.0, H: float = 1.0, mu: float = 0.1) -> dict:
    """Planar Couette flow: bottom wall fixed, top wall moving with U, both ends pressure outlets (p=0).
    Exact solution u = U y/H, v = 0, p = 0."""
    m = rect_hgrid(n_x, n_y, 2.0 * H, H, patch_names=("wall_bottom", "outlet_r", "wall_top", "outlet_l"))
    bcs = {"wall_bottom": NOSLIP, "wall_top": {"type": "wall_moving", "params": {"wall_velocity_x": U, "wall_velocity_y": 0.0}},
           "outlet_l": {"type": "pressure_outlet", "params": {"static_pressure_abs": 0.0}},
           "outlet_r": {"type": "pressure_outlet", "params": {"static_pressure_abs": 0.0}}}
    st = IncompressibleSettings(convection="upwind", max_iterations=2000,
                                residual_targets={"continuity": 1e-9, "x-velocity": 1e-9, "y-velocity": 1e-9})
    s, last = _solve(m, bcs, 1.0, mu, st)
    f = s.fields()
    yc = f["cell_centers"][:, 1]
    err = error_measures(f["u"], U * yc / H)
    return {"case": f"couette {n_x}x{n_y}", "iterations": s.iteration, "converged": bool(last.get("converged")),
            "u_error": err, "max_abs_v": float(np.abs(f["v"]).max()), "max_abs_p": float(np.abs(f["p"]).max())}


def cavity_grid_study(Re: int = 100, grids=(16, 32, 64), convection: str = "linear_upwind") -> dict:
    """Run the cavity on successive grids; report errors and observed order of accuracy."""
    res = [lid_driven_cavity(Re, n, convection) for n in grids]
    errs = [r["u_error"]["rmse"] for r in res]
    orders = [observed_order(errs[i], errs[i + 1]) for i in range(len(errs) - 1)]
    return {"grids": list(grids), "rmse": errs, "observed_order": orders, "runs": res}


# ---------------------------------------------------------------------------------------------- Spalart-Allmaras (C++ engine)
# NASA TMR 2-D zero-pressure-gradient flat plate, SA: CFL3D on the finest 545x385 grid (as tabulated on the Luminary V&V page,
# https://luminary.ai/verification-and-validation/turbulent_flat_plate/). Compressible M = 0.2; the incompressible solution is
# expected slightly higher in Cf (reference-temperature estimate ~ +0.4 %).
TMR_FLATPLATE_SA = {"Cf_x097": 0.0027056, "CD": 0.0028599, "source": "NASA TMR, CFL3D 545x385 (M=0.2, Re=5e6/m)"}
# NASA TMR NACA 0012 numerical analysis, SA, M = 0.15, Re = 6e6, alpha = 10 deg, farfield 500 c, finest grids: CL 1.0909-1.0911,
# CD 0.012270-0.012275 (as quoted in Glasby, HOW5 workshop CR1 presentation). Incompressible equivalent of CL via Prandtl-Glauert:
# CL_inc = CL / 1.0114 (approximation, documented as such).
TMR_NACA0012_SA = {10.0: {"CL": 1.0910, "CD": 0.012272}, "source": "NASA TMR NACA 0012 numerical analysis (M=0.15, Re=6e6), finest grids"}


# NASA TMR NACA 0012 verification with SST (the TMR runs use the vorticity-production variant SST-V; this platform solves the
# strain-production SST-2003, so a small model difference remains), CFL3D/FUN3D finest grids, M = 0.15, Re = 6e6:
# alpha 10: CL 1.0773-1.0805, CD 0.0123-0.01257; alpha 0: CD 0.00805-0.00828 (turbmodels.larc.nasa.gov, NACA 0012 verification case)
TMR_NACA0012_SST = {10.0: {"CL": (1.0773, 1.0805), "CD": (0.0123, 0.01257)}, 0.0: {"CD": (0.00805, 0.00828)},
                    "source": "NASA TMR NACA 0012 SST-V verification (M=0.15, Re=6e6), finest grids"}
MODELS = ("spalart_allmaras", "k_epsilon", "rng_k_epsilon", "realizable_k_epsilon", "k_omega", "sst_k_omega")


def _turb_params(model: str, intensity: float, ratio: float) -> dict:
    """Freestream turbulence: SA keeps the TMR value nu~ = 3 nu; two-equation models use Fluent's Intensity + Viscosity Ratio."""
    if model == "spalart_allmaras":
        return {"nutilda_ratio": 3.0}
    return {"turb_method": "intensity_viscosity_ratio", "turb_intensity": intensity, "turb_viscosity_ratio": ratio}


def flat_plate_sa(n_up: int = 16, n_plate: int = 64, ny: int = 60, first_height: float = 2e-6, max_iterations: int = 4000, threads: int = 0,
                  model: str = "spalart_allmaras") -> dict:
    """TMR flat plate (rho = U = 1, mu = 2e-7 -> Re = 5e6 per unit length, plate length 2). Name kept from v0.5; any RANS model."""
    import tempfile
    from ..mesh.generate.structured import flat_plate_grid
    from ..physics.reference import directions
    from ..post.surface import integrate
    from ..solver import cpp_backend
    m = flat_plate_grid(n_up, n_plate, ny, first_height=first_height)
    tp = _turb_params(model, 0.01, 1.0)
    bcs = {"inlet": {"type": "velocity_inlet", "params": {"velocity_magnitude": 1.0, "direction_x": 1.0, "direction_y": 0.0, **tp}},
           "symmetry": {"type": "symmetry"}, "plate": {"type": "wall_noslip"},
           "outlet": {"type": "pressure_outlet", "params": {"static_pressure_abs": 0.0, **tp}},
           "top": {"type": "farfield", "params": {"velocity_magnitude": 1.0, "aoa": 0.0, **tp}}}
    st = IncompressibleSettings(coupling="simplec", convection="linear_upwind", alpha_u=0.8, alpha_p=0.8, max_iterations=max_iterations,
                                residual_targets={"continuity": 1e-6, "x-velocity": 1e-9, "y-velocity": 1e-9, "nuTilde": 1e-9, "k": 1e-9,
                                                  "epsilon": 1e-9, "omega": 1e-9})
    ref = dict(rho=1.0, U=1.0, L=2.0, A=2.0, moment_point=(0, 0, 0))
    r = cpp_backend.solve(m, bcs, 1.0, 2e-7, st, tempfile.mkdtemp(), threads=threads, initial={"velocity": (1.0, 0.0)},
                          extra=dict(turbulence=model, ref=ref, force_every=50, **directions(0.0)))
    s = r["surface"]
    x = s.x[:, 0]
    o = np.argsort(x)
    cf = float(np.interp(0.97, x[o], (s.tau[:, 0] / 0.5)[o]))
    f = integrate(s, ref, directions(0.0))
    return {"model": model, "case": f"flat plate {model} {m.n_cells} cells (first height {first_height:g})", "cells": m.n_cells, "iterations": r["done"]["iterations"],
            "status": r["done"]["status"], "Cf_x097": cf, "CD": f["CD"], "yplus_max": float(s.yplus.max()),
            "Cf_err": cf / TMR_FLATPLATE_SA["Cf_x097"] - 1, "CD_err": f["CD"] / TMR_FLATPLATE_SA["CD"] - 1}


def naca0012_sa(alpha: float = 10.0, n_surface: int = 129, n_wake: int = 48, n_normal: int = 96, first_height: float = 2e-6,
                radius: float = 100.0, max_iterations: int = 3500, threads: int = 0, model: str = "spalart_allmaras") -> dict:
    """NACA 0012, Re = 6e6 (rho = U = c = 1), farfield on a C-grid; SIMPLE 0.7/0.3 + limited linear upwind. Freestream turbulence
    for the two-equation models: I = 0.1 %, mu_t/mu = 1 (decays to ~0.02 % at the airfoil, close to TMR's 0.052 %)."""
    import tempfile
    from ..mesh.generate.structured import naca4_cgrid
    from ..physics.reference import directions
    from ..post.surface import integrate, yplus_summary
    from ..solver import cpp_backend
    m = naca4_cgrid("0012", n_surface, n_wake, n_normal, first_height, radius, radius)
    a = np.radians(alpha)
    ff = {"type": "farfield", "params": {"velocity_magnitude": 1.0, "aoa": a, **_turb_params(model, 0.001, 1.0)}}
    bcs = {"airfoil": {"type": "wall_noslip"}, "farfield": ff, "outlet": ff}
    st = IncompressibleSettings(coupling="simple", convection="limited_linear_upwind", alpha_u=0.7, alpha_p=0.3, max_iterations=max_iterations,
                                residual_targets={"continuity": 1e-7, "x-velocity": 1e-9, "y-velocity": 1e-9, "nuTilde": 1e-9, "k": 1e-9,
                                                  "epsilon": 1e-9, "omega": 1e-9})
    ref = dict(rho=1.0, U=1.0, L=1.0, A=1.0, moment_point=(0.25, 0.0, 0.0))
    d = directions(alpha)
    r = cpp_backend.solve(m, bcs, 1.0, 1.0 / 6e6, st, tempfile.mkdtemp(), threads=threads, initial={"velocity": (np.cos(a), np.sin(a))},
                          extra=dict(turbulence=model, ref=ref, force_every=50, **d))
    f = integrate(r["surface"], ref, d)
    hist = [rec["coefficients"]["CL"] for rec in r["records"] if rec.get("coefficients")]
    drift = abs(hist[-1] - hist[-11]) if len(hist) > 11 else float("nan")       # CL change over the last 10 samples (500 iterations)
    return {"model": model, "case": f"NACA 0012 {model} alpha={alpha:g} {m.n_cells} cells", "cells": m.n_cells, "iterations": r["done"]["iterations"],
            "CL": f["CL"], "CD": f["CD"], "CD_p": f["CD_p"], "CD_v": f["CD_v"], "CM": f["CM"], "CL_drift_last500": drift,
            "yplus": yplus_summary(r["surface"])}
