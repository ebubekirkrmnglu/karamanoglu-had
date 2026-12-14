"""Stand-alone solver process:  python -m cfd.solver.run --case CASE.json --out DIR [--restart FILE] [--engine auto|cpp|python]

The GUI starts this as a separate process so that a solver crash can never take the GUI down.
Two engines share one protocol: the C++ core (bin/cfdsolve[.exe], fast, OpenMP, 2-D/3-D) and the NumPy reference solver
(2-D only). ``auto`` uses the C++ core when it is installed.
Protocol on stdout (one JSON document per line, prefixed):
    @INFO <text>      @ITER <json>      @DONE <json>      @ERROR <text>
Control: the file given by --control (run | pause | stop), polled between iterations. stdin is not used.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import threading
import time

import numpy as np

_state = {"pause": False, "stop": False}
_child: list = []          # running cfdsolve process (C++ engine), if any
_control_path: list = []   # control file (run | pause | stop), written by the GUI


def _emit(tag: str, payload) -> None:
    sys.stdout.write(f"@{tag} " + (payload if isinstance(payload, str) else json.dumps(payload)) + "\n")
    sys.stdout.flush()


def _read_control() -> str:
    if not _control_path:
        return "run"
    try:
        with open(_control_path[0], "r", encoding="ascii", errors="ignore") as f:
            return f.readline().strip().lower() or "run"
    except OSError:
        return "run"


def poll_control() -> None:
    """Update pause/stop flags from the control file (called between iterations; no stdin, no extra thread)."""
    cmd = _read_control()
    _state["stop"] = _state["stop"] or cmd == "stop"
    _state["pause"] = cmd == "pause" and not _state["stop"]


def _parent_watchdog(pid: int) -> None:
    """Stop the solver when the GUI process disappears (no orphan solvers)."""
    import psutil
    while True:
        time.sleep(1.0)
        if not psutil.pid_exists(pid):
            _state["stop"] = True
            _state["pause"] = False
            if _child:
                try:
                    _child[0].terminate()
                except OSError:
                    pass
            return


def load_problem(case_path: str, defer_mesh: bool = False) -> dict:
    _emit("INFO", "numpy/scipy ve çözücü modülleri yükleniyor")
    from ..core.case import Case
    from ..mesh.io import read_mesh
    from ..physics.materials import Material
    from .incompressible import IncompressibleSettings, SolverSetupError

    _emit("INFO", "modüller yüklendi; case okunuyor")
    case = Case.load(case_path)
    mp = case.mesh.path
    if not os.path.isabs(mp):
        mp = os.path.join(os.path.dirname(os.path.abspath(case_path)), mp)
    mesh = None
    scale = float(getattr(case.mesh, "scale", 1.0) or 1.0)
    if not defer_mesh:
        _emit("INFO", f"mesh okunuyor: {os.path.basename(mp)}")
        mesh = read_mesh(mp)
        if scale != 1.0:
            mesh.points = mesh.points * scale
        _emit("INFO", f"mesh okundu ({mesh.n_cells} hücre)")
    ph = case.physics
    from .cpp_backend import TURBULENCE_CPP
    if (ph.time, ph.regime) != ("steady", "incompressible") or ph.turbulence not in TURBULENCE_CPP:
        raise SolverSetupError("Only steady incompressible flow is implemented, with turbulence models "
                               f"{', '.join(TURBULENCE_CPP)} (case requests {ph.time}/{ph.regime}/{ph.turbulence}).")
    if not case.material:
        raise SolverSetupError("No material selected.")
    mat = Material.from_dict(case.material)
    sd = case.solver.get("incompressible", {})
    T0 = case.solver.get("reference_temperature", 288.15)
    pop = case.reference.operating_pressure
    rho = float(mat.rho(pop, T0)) if mat.eos != "user" else mat.density
    mu = float(mat.mu(T0))
    sd = dict(sd)
    if "convection" in sd:
        sd["convection"] = SCHEME_ALIASES.get(sd["convection"], sd["convection"])
    st = IncompressibleSettings(**{k: v for k, v in sd.items() if k in IncompressibleSettings.__dataclass_fields__})
    prob = dict(case=case, mesh=mesh, mesh_path=mp, dim=(mesh.dim if mesh is not None else case.mesh.dim), rho=rho, mu=mu, settings=st, pop=pop,
                init=case.solver.get("initialization", {}),
                engine=case.solver.get("engine", "auto"), threads=int(case.resources.get("cores", 0)),
                cpp_opts=case.solver.get("cpp", {}), scale=scale)
    prob["extra"] = solver_extra(case, rho, mu, prob["dim"])
    return prob


# Fluent scheme names -> internal names
SCHEME_ALIASES = {"first_order_upwind": "upwind", "second_order_upwind": "limited_linear_upwind"}


def solver_extra(case, rho: float, mu: float, dim: int) -> dict:
    """Turbulence model, mesh scale and reference values for the C++ core (see cpp_backend.write_case_file)."""
    from ..physics.reference import directions, freestream
    ref = case.reference
    ang = ref.flow_angle_deg
    if ang is None:
        _, ang, _ = freestream(case.boundary_conditions, dim)
    ang = 0.0 if ang is None else ang
    tsd = case.solver.get("turbulence", {})
    ex = {"turbulence": case.physics.turbulence, "scale": float(getattr(case.mesh, "scale", 1.0) or 1.0),
          "ref": {"rho": ref.density, "U": ref.velocity, "L": ref.length, "A": ref.area, "moment_point": tuple(ref.moment_point)},
          "force_patches": list(ref.force_patches), "force_every": int(case.solver.get("force_every", 1))}
    fc = case.solver.get("force_convergence", {})
    if fc.get("enabled"):
        ex["force_conv_tol"] = float(fc.get("tol", 1e-4))
        ex["force_conv_window"] = int(fc.get("window", 200))
    ex.update(directions(ang, dim))
    for k in ("alpha_nt", "alpha_k", "alpha_e", "alpha_mut", "nt_init_ratio"):
        if k in tsd:
            ex[k] = float(tsd[k])
    sch = tsd.get("scheme", "upwind")
    ex["convection_turb"] = SCHEME_ALIASES.get(sch, sch)
    init = case.solver.get("initialization", {})
    if init.get("compute_from"):                   # Fluent "Standard Initialization - Compute from <zone>"
        ex["init_turb"] = init["compute_from"]
    ex["flow_angle_deg"] = ang
    return ex


def choose_engine(requested: str, prob: dict) -> str:
    from . import cpp_backend
    requested = os.environ.get("CFD_ENGINE", requested or "auto")
    have_cpp = cpp_backend.find_executable() is not None
    if requested == "python":
        engine = "python"
    elif requested == "cpp":
        if not have_cpp:
            raise RuntimeError("C++ engine requested but bin/cfdsolve[.exe] was not found (see cpp/README.md to build it).")
        engine = "cpp"
    else:
        engine = "cpp" if have_cpp else "python"
    dim = prob.get("dim") or prob["mesh"].dim
    if dim == 3 and engine == "python":
        raise RuntimeError("3-D cases need the C++ engine (bin/cfdsolve[.exe]).")
    case = prob.get("case")
    if case is not None and case.physics.turbulence != "laminar" and engine == "python":
        raise RuntimeError("Spalart-Allmaras needs the C++ engine (bin/cfdsolve[.exe]); the NumPy reference engine is laminar only.")
    return engine


def ensure_mesh(prob: dict) -> None:
    """Read the mesh in Python (needed by the NumPy engine and by the C++ engine for mesh files other than .su2)."""
    if prob["mesh"] is None:
        from ..mesh.io import read_mesh
        _emit("INFO", f"mesh okunuyor (Python): {os.path.basename(prob['mesh_path'])}")
        prob["mesh"] = read_mesh(prob["mesh_path"])
        if prob.get("scale", 1.0) != 1.0:
            prob["mesh"].points = prob["mesh"].points * prob["scale"]
        prob["dim"] = prob["mesh"].dim
        _emit("INFO", f"mesh okundu ({prob['mesh'].n_cells} hücre)")


def write_outputs(out: str, mesh, fields: dict, hist: list) -> None:
    np.savez(os.path.join(out, "result.npz"), **{k: v for k, v in fields.items()})
    names = list(hist[0]["residuals"]) if hist else []
    with open(os.path.join(out, "history.csv"), "w", encoding="utf-8") as fh:
        fh.write("iteration," + ",".join(names) + ",elapsed_s,mass_imbalance\n")
        for r in hist:
            fh.write(f"{r['iteration']}," + ",".join(f"{r['residuals'][n]:.8e}" for n in names) + f",{r['elapsed']:.4f},{r['mass_imbalance']:.8e}\n")
    if mesh is None:                                  # direct C++ mode: result.vtu was written by the solver itself
        return
    try:
        nd = mesh.dim
        comps = [fields["u"], fields["v"]] + ([fields["w"]] if nd == 3 else [np.zeros_like(fields["u"])])
        vf = {"U": np.column_stack(comps), "p": fields["p"], "speed": fields["speed"]}
        for k in ("nuTilde", "mu_t", "wall_distance"):
            if k in fields:
                vf[k] = fields[k]
        write_mesh_with_fields(mesh, os.path.join(out, "result.vtu"), vf)
    except Exception as exc:          # VTU export must never lose the solution
        _emit("INFO", f"VTU export failed: {exc}")


def run_python(a, prob) -> int:
    from .incompressible import IncompressibleSolver, load_restart, save_restart
    mesh, case = prob["mesh"], prob["case"]
    if case.physics.turbulence != "laminar":
        raise RuntimeError(f"The Python (NumPy) reference engine solves laminar flow only; '{case.physics.turbulence}' needs the C++ engine "
                           "(Solver sekmesi > Çözücü motoru: auto veya cpp).")
    solver = IncompressibleSolver(mesh, case.boundary_conditions, prob["rho"], prob["mu"], prob["settings"], p_operating=prob["pop"], initial=prob["init"])
    if a.restart:
        if not a.restart.endswith(".npz"):
            raise RuntimeError("The Python engine needs a .npz restart file (the C++ engine writes cpp_restart.bin).")
        load_restart(solver, a.restart)
        _emit("INFO", f"restarted from {a.restart} at iteration {solver.iteration}")
    _emit("INFO", f"engine: python (NumPy reference) | rho={prob['rho']:.6g} kg/m3 | mu={prob['mu']:.6g} Pa.s | "
                  f"{solver.s.coupling.upper()} / {solver.s.convection} | alpha_u={solver.s.alpha_u} alpha_p={solver.s.alpha_p}")
    hist, t0, paused_total, last, status = [], time.time(), 0.0, None, "max_iterations"
    for rec in solver.iterate():
        rec["elapsed"] -= paused_total
        _emit("ITER", rec)
        hist.append(rec)
        last = rec
        if rec["converged"]:
            status = "converged"
            break
        poll_control()
        if _state["pause"]:
            tp = time.time()
            _emit("INFO", "paused")
            while _state["pause"] and not _state["stop"]:
                time.sleep(0.05)
                poll_control()
            paused_total += time.time() - tp
            _emit("INFO", "resumed")
        if _state["stop"]:
            status = "stopped"
            break
    f = solver.fields()
    save_restart(solver, os.path.join(a.out, "restart.npz"))
    write_outputs(a.out, mesh, f, hist)
    _emit("DONE", {"status": status, "iterations": solver.iteration, "elapsed": time.time() - t0 - paused_total,
                   "final_residuals": last["residuals"] if last else {}, "out": a.out, "engine": "python"})
    return 0


def run_cpp(a, prob) -> int:
    from . import cpp_backend
    mesh, case = prob["mesh"], prob["case"]
    data_dir = os.path.join(a.out, "cppdata")
    _emit("INFO", "C++ motoru için mesh geometrisi hazırlanıyor")
    opts = prob["cpp_opts"]
    topo, geo = cpp_backend.export_problem(mesh, case.boundary_conditions, prob["rho"], prob["mu"], prob["settings"], data_dir, prob["pop"],
                                           prob["init"], prob["threads"], tol_mom=opts.get("tol_mom", 1e-3), tol_p=opts.get("tol_p", 0.02),
                                           extra=prob["extra"])
    cell_centers = geo.cell_centers.copy()
    del topo, geo
    gc.collect()                                                    # free pre-processing memory before the solver starts
    restart = a.restart
    if restart and restart.endswith(".npz"):
        raise RuntimeError("The C++ engine needs a cpp_restart.bin restart file (the Python engine writes restart.npz).")
    hist: list = []

    def on_line(tag, payload):
        if tag == "ITER":
            hist.append(cpp_backend.parse_iter(payload))
        if tag in ("INFO", "ITER"):
            _emit(tag, payload)
    _emit("INFO", f"engine: C++ core ({cpp_backend.find_executable()}) | rho={prob['rho']:.6g} kg/m3 | mu={prob['mu']:.6g} Pa.s")
    done = cpp_backend.run_executable(data_dir, a.out, prob["threads"], restart, on_line=on_line, child_holder=_child,
                                      control=_control_path[0] if _control_path else None, parent_pid=os.getpid())
    fields = cpp_backend.read_fields(os.path.join(a.out, "fields.bin"), type("G", (), {"cell_centers": cell_centers}))
    write_outputs(a.out, mesh, fields, hist)
    done["engine"] = "cpp"
    done["out"] = a.out
    done.update(postprocess(a.out, prob))
    _emit("DONE", done)
    return 0


def run_cpp_direct(a, prob) -> int:
    """C++ engine reads the .su2 mesh file, builds topology and geometry and writes result.vtu itself; Python never loads the mesh."""
    from . import cpp_backend
    case = prob["case"]
    data_dir = os.path.join(a.out, "cppdata")
    os.makedirs(data_dir, exist_ok=True)
    case_txt = os.path.join(data_dir, "case.txt")
    opts = prob["cpp_opts"]
    cpp_backend.write_case_file(case_txt, case.mesh.dim, case.mesh.patches, case.boundary_conditions, prob["rho"], prob["mu"], prob["settings"],
                                prob["pop"], prob["init"], prob["threads"], opts.get("tol_mom", 1e-3), opts.get("tol_p", 0.02), prob["extra"])
    restart = a.restart
    if restart and restart.endswith(".npz"):
        raise RuntimeError("The C++ engine needs a cpp_restart.bin restart file (the Python engine writes restart.npz).")
    hist: list = []

    def on_line(tag, payload):
        if tag == "ITER":
            hist.append(cpp_backend.parse_iter(payload))
        if tag in ("INFO", "ITER"):
            _emit(tag, payload)
    _emit("INFO", f"engine: C++ core ({cpp_backend.find_executable()}) | mesh dosyası (.su2) çekirdek tarafından doğrudan okunuyor | rho={prob['rho']:.6g} kg/m3 | mu={prob['mu']:.6g} Pa.s")
    done = cpp_backend.run_executable(None, a.out, prob["threads"], restart, on_line=on_line, child_holder=_child,
                                      control=_control_path[0] if _control_path else None, parent_pid=os.getpid(),
                                      su2=prob["mesh_path"], case_file=case_txt)
    cc = cpp_backend.read_cell_centers(os.path.join(a.out, "cell_centers.bin"))
    fields = cpp_backend.read_fields(os.path.join(a.out, "fields.bin"), type("G", (), {"cell_centers": cc}))
    write_outputs(a.out, None, fields, hist)
    done["engine"] = "cpp"
    done["out"] = a.out
    done["direct_su2"] = True
    done.update(postprocess(a.out, prob))
    _emit("DONE", done)
    return 0


def postprocess(out: str, prob: dict) -> dict:
    """Surface distributions (Cp, Cf, y+), forces.json and a y+ check from surface.csv. Never fails the run."""
    try:
        from ..physics.reference import farthest_pair
        from ..post.surface import distributions, integrate, read_surface, write_surface_csv, yplus_advice, yplus_summary
        sp = os.path.join(out, "surface.csv")
        if not os.path.exists(sp):
            return {}
        case, ex = prob["case"], prob["extra"]
        surf = read_surface(sp, list(case.mesh.patches))
        if not len(surf):
            return {}
        mask = surf.force
        ref = ex["ref"]
        dirs = {k: ex[k] for k in ("lift_dir", "drag_dir", "moment_axis")}
        coef = integrate(surf, ref, dirs, mask)
        le, te, L = farthest_pair(surf.x[mask]) if mask.any() else (None, None, 0.0)
        if le is not None and le[0] > te[0]:
            le, te = te, le
        chord_dir = (te - le) if L > 0 else None
        p_inf = 0.0
        for bc in case.boundary_conditions.values():
            if bc.get("type") in ("farfield", "pressure_outlet"):
                p_inf = bc.get("params", {}).get("static_pressure_abs", prob["pop"]) - prob["pop"]
                if bc.get("type") == "farfield":
                    break
        dist = distributions(surf, ref, dirs, leading_edge=le, chord_dir=chord_dir, p_inf_gauge=p_inf, mask=mask)
        write_surface_csv(os.path.join(out, "surface_distribution.csv"), dist)
        ys = yplus_summary(surf, mask)
        adv = yplus_advice(ys, case.physics.turbulence)
        Re = prob["rho"] * ref["U"] * ref["L"] / prob["mu"]
        rep = {"coefficients_python": coef, "yplus": ys, "reynolds": Re, "reference": ref, "directions": dirs, "flow_angle_deg": ex.get("flow_angle_deg"),
               "p_inf_gauge": p_inf, "turbulence": case.physics.turbulence, "force_patches": ex.get("force_patches") or "all no-slip walls",
               "definitions": {"q": "0.5 rho_ref U_ref^2", "Cp": "(p - p_inf)/q", "Cf": "tau_w . e_drag / q",
                               "CL": "F . e_lift / (q A)", "CD": "F . e_drag / (q A)", "CM": "M . e_axis / (q A L), e_axis = -z (nose-up positive)",
                               "pressure_part": "sum p S", "viscous_part": "sum tau |S| (mu (u_P - u_w)_t / d_n)"}}
        with open(os.path.join(out, "forces.json"), "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=2)
        if adv:
            _emit("INFO", adv)
        return {"yplus": ys, "reynolds": Re, "yplus_warning": adv or ""}
    except Exception as exc:                     # post-processing must never lose the solution
        _emit("INFO", f"post-processing failed: {type(exc).__name__}: {exc}")
        return {}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--restart")
    ap.add_argument("--engine", choices=["auto", "cpp", "python"], help="overrides case.solver['engine']")
    ap.add_argument("--control", help="control file polled between iterations: run | pause | stop")
    ap.add_argument("--parent-pid", type=int, help="stop when this process (the GUI) no longer exists")
    a = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):          # the GUI decodes UTF-8; the Windows console code page would garble Turkish text
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    os.makedirs(a.out, exist_ok=True)
    if a.control:
        _control_path.append(a.control)
    if a.parent_pid:
        threading.Thread(target=_parent_watchdog, args=(a.parent_pid,), daemon=True).start()
    _emit("INFO", "çözücü süreci başladı; kütüphaneler yükleniyor")
    try:
        prob = load_problem(a.case, defer_mesh=True)
        engine = choose_engine(a.engine or prob["engine"], prob)
        case = prob["case"]
        if engine == "cpp" and prob["mesh_path"].lower().endswith(".su2") and case.mesh.patches and case.mesh.dim in (2, 3):
            return run_cpp_direct(a, prob)
        ensure_mesh(prob)
        return run_cpp(a, prob) if engine == "cpp" else run_python(a, prob)
    except Exception as exc:
        _emit("ERROR", f"{type(exc).__name__}: {exc}")
        return 1


def write_mesh_with_fields(mesh, path, fields: dict) -> None:
    import meshio
    cells = [(b.type, b.conn) for b in mesh.blocks]
    sizes = [len(b) for b in mesh.blocks]
    off = np.cumsum([0] + sizes[:-1])
    cd = {k: [np.asarray(v)[o:o + n] for o, n in zip(off, sizes)] for k, v in fields.items()}
    meshio.Mesh(mesh.points, cells, cell_data=cd).write(path)


if __name__ == "__main__":
    sys.exit(main())


def build_solver(case_path: str):
    """Compatibility helper (Python engine): returns (solver, mesh, case, rho, mu)."""
    from .incompressible import IncompressibleSolver
    prob = load_problem(case_path)
    solver = IncompressibleSolver(prob["mesh"], prob["case"].boundary_conditions, prob["rho"], prob["mu"], prob["settings"],
                                  p_operating=prob["pop"], initial=prob["init"])
    return solver, prob["mesh"], prob["case"], prob["rho"], prob["mu"]
