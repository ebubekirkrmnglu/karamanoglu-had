"""Bridge to the C++ solver core (cpp/ -> bin/cfdsolve[.exe]).

Python prepares the problem (mesh geometry + case) in simple files, the executable solves, Python reads the fields back.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from ..core.errors import CFDError
from ..mesh.geometry import compute_geometry
from ..mesh.model import Mesh
from ..mesh.topology import assign_face_patches, build_topology
from .incompressible import SUPPORTED_BC, IncompressibleSettings, SolverSetupError, farfield_velocity

ROOT = Path(__file__).resolve().parents[2]
_KIND = SUPPORTED_BC  # wall 0, inlet 1, outlet 2, symmetry 3 - identical numbering in the C++ core


def find_executable() -> str | None:
    """Locate the solver executable: env CFD_SOLVER_EXE, <project>/bin, next to a frozen EXE, PyInstaller bundle."""
    env = os.environ.get("CFD_SOLVER_EXE")
    if env and os.path.isfile(env):
        return env
    dirs = [ROOT / "bin"]
    if getattr(sys, "frozen", False):
        dirs += [Path(sys.executable).parent / "bin", Path(getattr(sys, "_MEIPASS", sys.executable)) / "bin"]
    names = ["cfdsolve.exe"] if os.name == "nt" else ["cfdsolve"]       # never pick the other platform's binary
    for d in dirs:
        for n in names:
            if (d / n).is_file():
                return str(d / n)
    return None


TURBULENCE_CPP = ("laminar", "spalart_allmaras", "k_epsilon", "rng_k_epsilon", "realizable_k_epsilon", "k_omega", "sst_k_omega")


def _num(x) -> str:
    """Exact text form of a number for the C++ parser. Always via float/int: with NumPy 2, repr(np.float64(1.0)) is
    'np.float64(1.0)', which the parser cannot read (v0.4 silently produced garbage initial values from NumPy inputs)."""
    if isinstance(x, (bool, np.bool_)):
        return str(int(x))
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    return repr(float(x))


def write_case_file(path: str, nd: int, patch_names: list, bcs: dict, rho: float, mu: float, settings: IncompressibleSettings,
                    p_operating: float = 0.0, initial: dict | None = None, threads: int = 0, tol_mom: float = 1e-3, tol_p: float = 0.02,
                    extra: dict | None = None) -> None:
    """Write the plain-text case file read by cfdsolve. Patch ids follow ``patch_names`` (= marker order of the mesh).

    ``extra`` (all optional): turbulence (one of TURBULENCE_CPP), convection_turb ('upwind' = first order | 'limited_linear_upwind' =
    second order upwind), alpha_nt / alpha_k / alpha_e (epsilon or omega) / alpha_mut, init_turb = dict(nt, k, eps, omega) or a patch
    name to take the inflow values from, scale (mesh coordinate factor), ref = dict(rho, U, L, A, moment_point), lift_dir, drag_dir,
    moment_axis, force_every, force_patches (list of names).
    Inflow turbulence of every patch is computed from its Fluent-style parameters (cfd.physics.turbulence_bc)."""
    settings.validate()
    ex = extra or {}
    turb = ex.get("turbulence", "laminar")
    if turb not in TURBULENCE_CPP:
        raise SolverSetupError(f"Turbulence model '{turb}' is not implemented in the C++ core (available: {', '.join(TURBULENCE_CPP)}).")
    init = initial or {}
    vel = list(init.get("velocity", (0.0, 0.0)))
    vel += [0.0] * (3 - len(vel))
    L = [f"nd {nd}", f"rho {_num(rho)}", f"mu {_num(mu)}", f"coupling {settings.coupling}", f"convection {settings.convection}",
         f"alpha_u {_num(settings.alpha_u)}", f"alpha_p {_num(settings.alpha_p)}", f"max_iter {int(settings.max_iterations)}",
         f"tol_mom {_num(tol_mom)}", f"tol_p {_num(tol_p)}", f"threads {int(threads)}",
         f"init_u {_num(vel[0])} {_num(vel[1])} {_num(vel[2])}", f"init_p {_num(float(init.get('pressure', 0.0)))}"]
    for name, t in settings.residual_targets.items():
        L.append(f"target {name} {_num(float(t))}")
    L.append(f"turbulence {turb}")
    for key in ("alpha_nt", "alpha_k", "alpha_e", "alpha_mut", "tol_nt", "nt_init_ratio", "scale", "force_every", "force_conv_tol",
                "force_conv_window"):
        if key in ex:
            L.append(f"{key} {_num(ex[key])}")
    if "convection_turb" in ex:
        L.append(f"convection_turb {ex['convection_turb']}")
    from ..physics.turbulence_bc import inflow_values
    u_ref = float((ex.get("ref") or {}).get("U", 0.0)) or max(
        [float(bcs[n].get("params", {}).get("velocity_magnitude", 0.0)) for n in patch_names if n in bcs] + [1.0])
    turb_vals = {}
    for pname in patch_names:
        par = bcs.get(pname, {}).get("params", {})
        Ub = float(par.get("velocity_magnitude", u_ref) or u_ref)
        turb_vals[pname] = inflow_values(par, Ub, rho, mu)
    it = ex.get("init_turb")
    if isinstance(it, str):
        it = turb_vals.get(it)
    if isinstance(it, dict):
        L.append(f"init_turb {_num(it.get('nt', -1))} {_num(it.get('k', -1))} {_num(it.get('eps', -1))} {_num(it.get('omega', -1))}")
    ref = ex.get("ref")
    if ref:
        mp = list(ref.get("moment_point", (0.0, 0.0, 0.0))) + [0.0] * 3
        L.append(f"ref {_num(float(ref['rho']))} {_num(float(ref['U']))} {_num(float(ref['L']))} {_num(float(ref['A']))} {_num(float(mp[0]))} {_num(float(mp[1]))} {_num(float(mp[2]))}")
    for key in ("lift_dir", "drag_dir", "moment_axis"):
        if key in ex:
            v = list(ex[key]) + [0.0] * 3
            L.append(f"{key} {_num(float(v[0]))} {_num(float(v[1]))} {_num(float(v[2]))}")
    force_patches = set(ex.get("force_patches") or [])
    for pid, pname in enumerate(patch_names):
        bc = bcs.get(pname)
        if bc is None:
            raise SolverSetupError(f"Patch '{pname}' has no boundary condition.")
        t, par = bc["type"], bc.get("params", {})
        if t not in SUPPORTED_BC:
            raise SolverSetupError(f"Patch '{pname}': BC '{t}' is not supported by the incompressible solver (supported: {sorted(SUPPORTED_BC)}).")
        kind, mode, a, pg = _KIND[t], 0, [0.0, 0.0, 0.0], 0.0
        if t == "wall_moving":
            a = [par.get("wall_velocity_x", 0.0), par.get("wall_velocity_y", 0.0), par.get("wall_velocity_z", 0.0)]
        elif t == "velocity_inlet":
            mag = par.get("velocity_magnitude")
            if mag is None:
                raise SolverSetupError(f"Patch '{pname}': velocity_magnitude missing.")
            if any(k in par for k in ("direction_x", "direction_y", "direction_z")):
                dv = np.array([par.get("direction_x", 0.0), par.get("direction_y", 0.0), par.get("direction_z", 0.0)], float)
                if np.linalg.norm(dv) == 0:
                    raise SolverSetupError(f"Patch '{pname}': zero inlet direction.")
                a = list(mag * dv / np.linalg.norm(dv))
            else:
                mode, a = 1, [float(mag), 0.0, 0.0]
        elif t == "pressure_outlet":
            pg = par.get("static_pressure_abs", p_operating) - p_operating
        elif t == "farfield":
            a = list(farfield_velocity(par, 3))
            pg = par.get("static_pressure_abs", p_operating) - p_operating
        L.append(f"patch {pid} {kind} {mode} {_num(float(a[0]))} {_num(float(a[1]))} {_num(float(a[2]))} {_num(float(pg))}")
        L.append(f"patchname {pid} {pname}")
        tv = turb_vals[pname]
        L.append(f"patchturbv {pid} {_num(tv['nt'])} {_num(tv['k'])} {_num(tv['eps'])} {_num(tv['omega'])} {1 if pname in force_patches else 0}")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")

def export_problem(mesh: Mesh, bcs: dict, rho: float, mu: float, settings: IncompressibleSettings, out_dir: str,
                   p_operating: float = 0.0, initial: dict | None = None, threads: int = 0, tol_mom: float = 1e-3, tol_p: float = 0.02,
                   extra: dict | None = None):
    """Write mesh.bin + case.txt into ``out_dir``; returns (topology, geometry) for post-processing."""
    settings.validate()
    os.makedirs(out_dir, exist_ok=True)
    topo = build_topology(mesh)
    geo = compute_geometry(mesh, topo)
    fp = assign_face_patches(mesh, topo)
    if (fp[topo.boundary_faces] < 0).any():
        raise SolverSetupError(f"{int((fp[topo.boundary_faces] < 0).sum())} boundary faces belong to no patch.")
    nd = mesh.dim
    with open(os.path.join(out_dir, "mesh.bin"), "wb") as f:
        f.write(b"CFDM")
        np.array([1, nd, topo.n_cells, topo.n_faces, len(mesh.patches)], dtype=np.int32).tofile(f)
        topo.owner.astype(np.int32).tofile(f)
        topo.neighbour.astype(np.int32).tofile(f)
        fp.astype(np.int32).tofile(f)
        np.ascontiguousarray(geo.face_centers, dtype=np.float64).tofile(f)
        np.ascontiguousarray(geo.face_sf, dtype=np.float64).tofile(f)
        np.ascontiguousarray(geo.cell_centers, dtype=np.float64).tofile(f)
        np.ascontiguousarray(geo.cell_volumes, dtype=np.float64).tofile(f)
    ex = dict(extra or {})
    ex.pop("scale", None)               # mesh.bin is written from the (already scaled) Python mesh: never scale twice
    write_case_file(os.path.join(out_dir, "case.txt"), nd, [p.name for p in mesh.patches], bcs, rho, mu, settings, p_operating, initial, threads,
                    tol_mom, tol_p, ex)
    return topo, geo


def parse_iter(payload: str) -> dict:
    """Parse an @ITER line; a malformed line is reported as a clear solver error (never a bare JSONDecodeError)."""
    try:
        return json.loads(payload)
    except json.JSONDecodeError as exc:
        raise CFDError("The solver produced an unreadable iteration record (most likely a diverged, non-finite value): "
                       f"{payload[:160]}") from exc


def read_cell_centers(path: str) -> np.ndarray:
    return np.fromfile(path, dtype=np.float64).reshape(-1, 3)


def read_fields(path: str, geo) -> dict:
    """fields.bin: int32 C, nd; nd velocity components and p (C doubles each); optional block: int32 count, then per field a
    32-byte name and C doubles (turbulence fields: nuTilde, mu_t, wall_distance)."""
    extra = {}
    with open(path, "rb") as f:
        C, nd = np.fromfile(f, dtype=np.int32, count=2)
        arrs = [np.fromfile(f, dtype=np.float64, count=C) for _ in range(nd + 1)]
        ne = np.fromfile(f, dtype=np.int32, count=1)
        for _ in range(int(ne[0]) if len(ne) else 0):
            name = f.read(32).split(b"\0", 1)[0].decode("ascii", "replace")
            extra[name] = np.fromfile(f, dtype=np.float64, count=C)
    u = arrs[:nd]
    speed = np.sqrt(sum(a**2 for a in u))
    out = {"u": u[0], "v": u[1], "p": arrs[nd], "speed": speed, "cell_centers": geo.cell_centers.copy()}
    if nd == 3:
        out["w"] = u[2]
    out.update(extra)
    return out


def write_control(path: str, word: str) -> None:
    """Atomically write a control word (run | pause | stop) that the solver polls between iterations.
    (A file replaces the former stdin channel: a thread blocked on stdin could stall the Windows solver process at start-up.)"""
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="ascii") as f:
        f.write(word + "\n")
    os.replace(tmp, path)


def run_executable(data_dir: str | None, out_dir: str, threads: int = 0, restart: str | None = None, on_line=None, child_holder: list | None = None,
                   control: str | None = None, parent_pid: int | None = None, su2: str | None = None, case_file: str | None = None) -> dict:
    """Run cfdsolve; ``on_line(tag, payload)`` is called for every protocol line. Returns the @DONE dict."""
    exe = find_executable()
    if exe is None:
        raise CFDError("C++ solver executable not found (bin/cfdsolve[.exe]). Build it with cpp/Makefile or use engine='python'.")
    if su2:                       # direct mode: the C++ core reads the SU2 mesh itself (no Python pre-processing)
        cmd = [exe, "--su2", su2, "--case", case_file, "--out", out_dir, "--threads", str(int(threads))]
    else:
        cmd = [exe, "--data", data_dir, "--out", out_dir, "--threads", str(int(threads))]
    if restart:
        cmd += ["--restart", restart]
    if control:
        cmd += ["--control", control]
    if parent_pid:
        cmd += ["--parent-pid", str(int(parent_pid))]
    p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8",
                         errors="replace", bufsize=1)
    if child_holder is not None:
        child_holder.append(p)
    done, err = None, None
    for line in p.stdout:
        line = line.strip()
        if not line.startswith("@"):
            continue
        tag, _, payload = line[1:].partition(" ")
        if tag == "DONE":
            try:
                done = json.loads(payload)
            except json.JSONDecodeError as exc:
                raise CFDError(f"C++ core returned an unreadable result line: {payload[:120]}") from exc
        elif tag == "ERROR":
            err = payload
        if on_line:
            on_line(tag, payload)
    rc = p.wait()
    stderr = p.stderr.read()
    if child_holder is not None:
        child_holder.clear()
    if err:
        raise CFDError(err)
    if rc != 0 or done is None:
        raise CFDError(f"cfdsolve exited with code {rc} without a result. {stderr[-400:]}")
    return done


def solve(mesh: Mesh, bcs: dict, rho: float, mu: float, settings: IncompressibleSettings, workdir: str, threads: int = 0,
          p_operating: float = 0.0, initial: dict | None = None, on_iter=None, **kw) -> dict:
    """Convenience: export, run, read back. Returns {fields, records, done, topo, geo, surface}.
    Keyword ``extra`` is passed to :func:`write_case_file` (turbulence model, reference values ...)."""
    topo, geo = export_problem(mesh, bcs, rho, mu, settings, os.path.join(workdir, "cppdata"), p_operating, initial, threads, **kw)
    recs = []

    def cb(tag, payload):
        if tag == "ITER":
            r = parse_iter(payload)
            recs.append(r)
            if on_iter:
                on_iter(r)
    done = run_executable(os.path.join(workdir, "cppdata"), workdir, threads, on_line=cb)
    fields = read_fields(os.path.join(workdir, "fields.bin"), geo)
    from ..post.surface import read_surface
    sp = os.path.join(workdir, "surface.csv")
    surf = read_surface(sp, [p.name for p in mesh.patches]) if os.path.exists(sp) else None
    return {"fields": fields, "records": recs, "done": done, "topo": topo, "geo": geo, "surface": surf}


def boundary_values(mesh: Mesh, topo, geo, bcs: dict, fields: dict, p_operating: float = 0.0) -> dict:
    """Boundary-face velocities of a finished run (for line sampling up to the wall): fixed for wall/inlet, owner-cell value
    for outlets, tangential part for symmetry planes. Returns {'points', 'u', 'v'[, 'w']}."""
    fp = assign_face_patches(mesh, topo)
    bi = topo.boundary_faces
    own = topo.owner[bi]
    uc = np.column_stack([fields["u"], fields["v"], fields.get("w", np.zeros_like(fields["u"]))])
    ub = uc[own].copy()
    S = geo.face_sf[bi]
    nrm = S / np.linalg.norm(S, axis=1, keepdims=True)
    for pid, patch in enumerate(mesh.patches):
        sel = fp[bi] == pid
        t, par = bcs[patch.name]["type"], bcs[patch.name].get("params", {})
        if t in ("wall_noslip",):
            ub[sel] = 0.0
        elif t == "wall_moving":
            ub[sel] = [par.get("wall_velocity_x", 0.0), par.get("wall_velocity_y", 0.0), par.get("wall_velocity_z", 0.0)]
        elif t == "velocity_inlet":
            if any(k in par for k in ("direction_x", "direction_y", "direction_z")):
                dv = np.array([par.get("direction_x", 0.0), par.get("direction_y", 0.0), par.get("direction_z", 0.0)], float)
                ub[sel] = par["velocity_magnitude"] * dv / np.linalg.norm(dv)
            else:
                ub[sel] = -par["velocity_magnitude"] * nrm[sel]
        elif t == "farfield":
            uinf = farfield_velocity(par, 3)
            inflow = (S[sel] @ uinf) < 0
            idx = np.nonzero(sel)[0]
            ub[idx[inflow]] = uinf
        elif t in ("symmetry", "wall_slip"):
            un = np.einsum("ij,ij->i", uc[own][sel], nrm[sel])
            ub[sel] = uc[own][sel] - un[:, None] * nrm[sel]
    out = {"points": geo.face_centers[bi], "u": ub[:, 0], "v": ub[:, 1]}
    if mesh.dim == 3:
        out["w"] = ub[:, 2]
    return out
