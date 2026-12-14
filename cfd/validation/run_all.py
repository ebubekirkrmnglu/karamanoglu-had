"""Run all validation benchmarks and write docs/VALIDATION_RESULTS.md:   python -m cfd.validation.run_all"""
from __future__ import annotations

import os
import sys
import time

import numpy as np

from ..mesh.generate.structured import rect_hgrid
from ..post.sampling import FieldSampler
from ..solver.incompressible import IncompressibleSettings, IncompressibleSolver
from .benchmarks import couette, lid_driven_cavity, poiseuille
from .errors import observed_order, richardson_gci


def _engine() -> str:
    from ..solver import cpp_backend
    return "cpp" if cpp_backend.find_executable() else "python"


def _umin(n: int) -> float:
    from .benchmarks import _solve
    N = {"type": "wall_noslip"}
    m = rect_hgrid(n, n, patch_names=("a", "b", "lid", "d"))
    s, _ = _solve(m, {"a": N, "b": N, "d": N, "lid": {"type": "wall_moving", "params": {"wall_velocity_x": 1.0}}}, 1.0, 0.01,
                  IncompressibleSettings(coupling="simplec", convection="linear_upwind", alpha_u=0.9, alpha_p=0.9, max_iterations=4000,
                                         residual_targets={"continuity": 1e-8, "x-velocity": 1e-8, "y-velocity": 1e-8}), _engine())
    f = s.fields()
    sm = FieldSampler(f["cell_centers"], f, s.boundary_data())
    ys = np.linspace(0, 0.6, 601)
    return float(np.nanmin(sm.at("u", np.column_stack([np.full_like(ys, 0.5), ys]))))


def main(out_path: str | None = None) -> str:
    L = ["# Validation results (auto-generated)", "", f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')} by `python -m cfd.validation.run_all`",
         f"Engine used for the runs below: **{_engine()}** (the C++ and NumPy engines agree to ~1e-9, see tests/test_cpp_engine.py).", ""]
    L += ["## Lid-driven cavity vs Ghia et al. (1982)", "", "| case | iterations | rel. L2 error (u) | RMSE (u) | max abs (u) |", "|---|---|---|---|---|"]
    E = _engine()
    runs = [lid_driven_cavity(100, n, "linear_upwind", "simplec", tol=1e-7, engine=E) for n in (16, 32, 64)]
    runs.append(lid_driven_cavity(100, 32, "upwind", "simplec", tol=1e-7, engine=E))
    runs.append(lid_driven_cavity(100, 32, "linear_upwind", "simple", tol=1e-7, engine=E))
    runs.append(lid_driven_cavity(1000, 64, "linear_upwind", "simplec", tol=1e-6, max_iterations=4000, engine=E))
    for r in runs:
        e = r["u_error"]
        L.append(f"| {r['case']} | {r['iterations']} | {e['relative_l2']:.4f} | {e['rmse']:.5f} | {e['max_abs']:.5f} |")
    L += ["", "## Non-orthogonal / skewed meshes (cavity Re=100, SIMPLEC + linear upwind)", "",
          "| mesh | iterations | rel. L2 error (u) | max abs (u) | mass imbalance |", "|---|---|---|---|---|"]
    for kind, n in (("triangles", 16), ("triangles", 32), ("triangles", 64), ("perturbed", 32), ("perturbed_tri", 32)):
        r = lid_driven_cavity(100, n, "linear_upwind", "simplec", tol=1e-7, max_iterations=4000, mesh=kind, engine=E)
        L.append(f"| {kind} {n}x{n} | {r['iterations']} | {r['u_error']['relative_l2']:.4f} | {r['u_error']['max_abs']:.5f} | {r['mass_imbalance']:.1e} |")
    L += ["", "Note: Ghia's own tabulated values carry discretisation error (129x129 grid), so errors below ~0.3 % mostly measure that, not this solver.", ""]
    v = runs[1].get("v_error")
    L += [f"v-velocity (Re=100, 32x32, 8 cross-checked points): rel. L2 = {v['relative_l2']:.4f}, RMSE = {v['rmse']:.5f}", ""]
    L += ["## Grid convergence (u_min on x=0.5, Re=100, SIMPLEC + linear upwind)", "", "| grid | u_min |", "|---|---|"]
    vals = [_umin(n) for n in (16, 32, 64)]
    for n, u in zip((16, 32, 64), vals):
        L.append(f"| {n}x{n} | {u:.6f} |")
    g = richardson_gci(vals[2], vals[1], vals[0])
    if g["valid"]:
        L += ["", f"Observed order p = {g['p']:.2f}; Richardson-extrapolated u_min = {g['f_extrapolated']:.5f}; GCI(fine) = {100 * g['gci_fine']:.2f} %", ""]
    L += ["## C++ engine (same algorithm; Ghia's own 129x129 grid, Re=100 and 1000, SIMPLEC + linear upwind)", "",
          "| case | iterations | rel. L2 error (u) | RMSE (u) | max abs (u) | solver time |", "|---|---|---|---|---|---|"]
    from ..solver import cpp_backend
    if cpp_backend.find_executable():
        for Re, n, tol in ((100, 128, 1e-7), (1000, 128, 1e-6)):
            t0 = time.time()
            r = lid_driven_cavity(Re, n, "linear_upwind", "simplec", tol=tol, max_iterations=6000, engine="cpp")
            e = r["u_error"]
            L.append(f"| {r['case']} | {r['iterations']} | {e['relative_l2']:.4f} | {e['rmse']:.5f} | {e['max_abs']:.5f} | {time.time() - t0:.0f} s (1 core) |")
    else:
        L.append("| (C++ executable not available) | | | | | |")
    L.append("")
    pz = poiseuille(engine=E)
    cu = couette()
    L += ["## Analytical cases", "", "| case | iterations | rel. L2 error (u) | max abs error | extra |", "|---|---|---|---|---|",
          f"| {pz['case']} (profile at x=0.8L) | {pz['iterations']} | {pz['u_error']['relative_l2']:.2e} | {pz['u_error']['max_abs']:.2e} | dp/dx rel. error {pz['dpdx_rel_error']:.2e} |",
          *[f"| {r['case']} (profile at x=0.8L) | {r['iterations']} | {r['u_error']['relative_l2']:.2e} | {r['u_error']['max_abs']:.2e} | dp/dx rel. error {r['dpdx_rel_error']:.2e} |"
            for r in (poiseuille(60, 16, mesh=k, engine=E) for k in ("triangles", "perturbed", "perturbed_tri"))],
          f"| {cu['case']} | {cu['iterations']} | {cu['u_error']['relative_l2']:.2e} | {cu['u_error']['max_abs']:.2e} | max|v|={cu['max_abs_v']:.1e}, max|p|={cu['max_abs_p']:.1e} |", ""]
    text = "\n".join(L)
    if out_path:
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(text)
    return text


def main_sa(out_path: str | None = None, fine: bool = False) -> str:
    """Spalart-Allmaras validation (C++ engine): NASA TMR flat plate (3 grids) and NACA 0012 Re = 6e6 (alpha 0 and 10 deg)."""
    from ..solver import cpp_backend
    from .benchmarks import TMR_FLATPLATE_SA, TMR_NACA0012_SA, flat_plate_sa, naca0012_sa
    L = ["# Spalart-Allmaras validation results (auto-generated)", "",
         f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')} by `python -m cfd.validation.run_all --sa`", ""]
    if not cpp_backend.find_executable():
        L.append("C++ executable not available: Spalart-Allmaras runs only in the C++ engine.")
        text = "\n".join(L)
        if out_path:
            open(out_path, "w", encoding="utf-8").write(text)
        return text
    L += ["## NASA TMR zero-pressure-gradient flat plate (Re = 5e6 per unit length, plate length 2)", "",
          f"Reference: {TMR_FLATPLATE_SA['source']}: Cf(x=0.97) = {TMR_FLATPLATE_SA['Cf_x097']}, CD = {TMR_FLATPLATE_SA['CD']} (L_ref = 2).",
          "Acceptance (fixed before the runs): error decreases with refinement; < 2 % on the 80x60 grid.", "",
          "| grid | cells | iterations | Cf(0.97) | error | CD | error | y+ max |", "|---|---|---|---|---|---|---|---|"]
    for g in ((8, 32, 30, 4e-6), (16, 64, 60, 2e-6), (32, 128, 120, 1e-6)):
        r = flat_plate_sa(*g, max_iterations=8000)
        L.append(f"| {g[0] + g[1]}x{g[2]} | {r['cells']} | {r['iterations']} | {r['Cf_x097']:.6f} | {100 * r['Cf_err']:+.2f} % | {r['CD']:.6f} | "
                 f"{100 * r['CD_err']:+.2f} % | {r['yplus_max']:.2f} |")
    ref10 = TMR_NACA0012_SA[10.0]
    L += ["", "## NACA 0012, Re = 6e6, C-grid (farfield 100 c), SIMPLE 0.7/0.3 + limited linear upwind", "",
          f"Reference ({TMR_NACA0012_SA['source']}): alpha = 10 deg CL = {ref10['CL']}, CD = {ref10['CD']} (compressible, M = 0.15; "
          f"Prandtl-Glauert incompressible estimate CL = {ref10['CL'] / 1.0114:.4f}). alpha = 0: CD reference not quoted here (see docs/VALIDATION.md).", "",
          "| case | iterations | CL | CD | CD_p | CD_v | CM(c/4) | CL drift (last 500 it.) | y+ max |", "|---|---|---|---|---|---|---|---|---|"]
    sizes = [(129, 48, 96)] + ([(257, 64, 128)] if fine else [])
    for ns, nw, nn in sizes:
        for a in (0.0, 10.0):
            r = naca0012_sa(a, ns, nw, nn, max_iterations=4500 if ns > 200 else 3500)
            L.append(f"| {r['case']} | {r['iterations']} | {r['CL']:.4f} | {r['CD']:.5f} | {r['CD_p']:.5f} | {r['CD_v']:.5f} | {r['CM']:.4f} | "
                     f"{r['CL_drift_last500']:.1e} | {r['yplus']['max']:.2f} |")
    text = "\n".join(L) + "\n"
    if out_path:
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(text)
    return text


def main_rans(out_path: str | None = None) -> str:
    """Two-equation models (v0.6, C++ engine): TMR flat plate (80x60 grid) for every model and NACA 0012 Re = 6e6 (129x48x96 C-grid)."""
    from ..solver import cpp_backend
    from .benchmarks import MODELS, TMR_FLATPLATE_SA, TMR_NACA0012_SA, TMR_NACA0012_SST, flat_plate_sa, naca0012_sa
    L = ["# RANS model validation results (auto-generated)", "",
         f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')} by `python -m cfd.validation.run_all --rans`", ""]
    if not cpp_backend.find_executable():
        L.append("C++ executable not available.")
        text = "\n".join(L)
        if out_path:
            open(out_path, "w", encoding="utf-8").write(text)
        return text
    L += ["## NASA TMR flat plate, 80x60 grid (first cell 2e-6, y+ < 1)", "",
          f"Reference: {TMR_FLATPLATE_SA['source']} (SA): Cf(0.97) = {TMR_FLATPLATE_SA['Cf_x097']}, CD = {TMR_FLATPLATE_SA['CD']}. "
          "Acceptance: +-5 % for every model (model-to-model spread on this case is a few per cent).", "",
          "| model | status | iterations | Cf(0.97) | error | CD | error | y+ max |", "|---|---|---|---|---|---|---|---|"]
    for mod in MODELS:
        r = flat_plate_sa(16, 64, 60, 2e-6, max_iterations=8000, model=mod)
        L.append(f"| {mod} | {r['status']} | {r['iterations']} | {r['Cf_x097']:.6f} | {100 * r['Cf_err']:+.2f} % | {r['CD']:.6f} | "
                 f"{100 * r['CD_err']:+.2f} % | {r['yplus_max']:.2f} |")
    s10, sa10 = TMR_NACA0012_SST[10.0], TMR_NACA0012_SA[10.0]
    L += ["", "## NACA 0012, Re = 6e6, 129x48x96 C-grid (medium; farfield 100 c)", "",
          f"TMR (finest grids, M = 0.15): SA alpha 10: CL {sa10['CL']}, CD {sa10['CD']}; SST alpha 10: CL {s10['CL'][0]}-{s10['CL'][1]}, "
          f"CD {s10['CD'][0]}-{s10['CD'][1]}; SST alpha 0: CD {TMR_NACA0012_SST[0.0]['CD'][0]}-{TMR_NACA0012_SST[0.0]['CD'][1]}. "
          "On this medium grid SA gives CD ~10 % above its fine-grid value (grid error, see VALIDATION_RESULTS_SA.md).", "",
          "| model | alpha | iterations | CL | CD | CD_p | CD_v | CM(c/4) | y+ max |", "|---|---|---|---|---|---|---|---|---|"]
    for mod in MODELS:
        for a in (0.0, 10.0):
            r = naca0012_sa(a, 129, 48, 96, max_iterations=4000, model=mod)
            L.append(f"| {mod} | {a:g} | {r['iterations']} | {r['CL']:.4f} | {r['CD']:.5f} | {r['CD_p']:.5f} | {r['CD_v']:.5f} | {r['CM']:.4f} | "
                     f"{r['yplus']['max']:.2f} |")
    text = "\n".join(L) + "\n"
    if out_path:
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(text)
    return text


if __name__ == "__main__":
    here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if "--rans" in sys.argv:
        print(main_rans(os.path.join(here, "docs", "VALIDATION_RESULTS_RANS.md")))
    elif "--sa" in sys.argv:
        print(main_sa(os.path.join(here, "docs", "VALIDATION_RESULTS_SA.md"), fine="--fine" in sys.argv))
    else:
        print(main(os.path.join(here, "docs", "VALIDATION_RESULTS.md")))
