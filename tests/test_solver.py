"""Solver unit/integration tests (fast). Heavier benchmarks: tests/test_validation_benchmarks.py"""
import json
import os
import subprocess
import sys
import time

import numpy as np
import pytest

from cfd.mesh.generate.structured import rect_hgrid
from cfd.mesh.model import CellBlock, Mesh, Patch
from cfd.solver.incompressible import IncompressibleSettings, IncompressibleSolver, SolverSetupError

NOSLIP = {"type": "wall_noslip", "params": {}}
ROOT = os.path.dirname(os.path.dirname(__file__))


def cavity_bcs():
    return {"a": NOSLIP, "b": NOSLIP, "d": NOSLIP, "lid": {"type": "wall_moving", "params": {"wall_velocity_x": 1.0}}}


def test_mass_conservation_and_residual_decay():
    m = rect_hgrid(16, 16, patch_names=("a", "b", "lid", "d"))
    s = IncompressibleSolver(m, cavity_bcs(), 1.0, 0.01, IncompressibleSettings(coupling="simplec", alpha_u=0.9, alpha_p=0.9,
                             convection="upwind", max_iterations=500))
    recs = list(s.iterate())
    assert recs[-1]["converged"]
    assert recs[-1]["mass_imbalance"] < 1e-6                       # discrete continuity satisfied
    assert recs[0]["residuals"]["continuity"] == pytest.approx(1.0)  # scaled by first iterations
    f = s.fields()
    assert abs((f["p"] * s.V).sum()) < 1e-9                        # zero-mean pressure without outlet
    assert f["u"].max() < 1.0 and f["u"].min() < 0.0               # primary vortex with return flow


def test_couette_exact_solution():
    from cfd.validation.benchmarks import couette
    r = couette(12, 12)
    assert r["converged"] and r["u_error"]["max_abs"] < 1e-5 and r["max_abs_v"] < 1e-6 and r["max_abs_p"] < 1e-6


def test_poiseuille_profile_and_pressure_drop():
    from cfd.validation.benchmarks import poiseuille
    r = poiseuille(60, 16)
    assert r["converged"]
    assert r["u_error"]["relative_l2"] < 0.01
    assert r["dpdx_rel_error"] < 0.02


def test_relaxation_factor_independence_rhie_chow():
    """Majumdar's Rhie-Chow variant: converged solution must not depend on alpha_u."""
    m = rect_hgrid(12, 12, patch_names=("a", "b", "lid", "d"))
    out = []
    for au, ap in ((0.5, 0.2), (0.8, 0.3)):
        s = IncompressibleSolver(m, cavity_bcs(), 1.0, 0.02, IncompressibleSettings(alpha_u=au, alpha_p=ap, convection="upwind",
                                 max_iterations=3000, residual_targets={"continuity": 1e-10, "x-velocity": 1e-10, "y-velocity": 1e-10}))
        s.run()
        out.append(s.fields()["u"])
    assert np.abs(out[0] - out[1]).max() < 1e-5


def test_setup_errors_are_explicit():
    m = rect_hgrid(4, 4, patch_names=("a", "b", "lid", "d"))
    bcs = cavity_bcs()
    with pytest.raises(SolverSetupError, match="no boundary condition"):
        IncompressibleSolver(m, {k: v for k, v in bcs.items() if k != "d"}, 1.0, 0.01)
    bad = dict(bcs, a={"type": "periodic", "params": {}})
    with pytest.raises(SolverSetupError, match="not supported"):
        IncompressibleSolver(m, bad, 1.0, 0.01)
    with pytest.raises(SolverSetupError, match="drives"):
        IncompressibleSolver(m, {k: NOSLIP for k in "abd"} | {"lid": NOSLIP}, 1.0, 0.01)
    m.patches = m.patches[:3]
    with pytest.raises(SolverSetupError, match="no patch"):
        IncompressibleSolver(m, bcs, 1.0, 0.01)
    pts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0]])
    m3 = Mesh(pts, [CellBlock("tetra", np.array([[0, 1, 2, 3]]))], dim=3)
    with pytest.raises(SolverSetupError, match="2-D"):
        IncompressibleSolver(m3, {}, 1.0, 0.01)
    with pytest.raises(SolverSetupError):
        IncompressibleSettings(coupling="piso").validate()


def test_divergence_is_reported_not_silent():
    """An unstable setup (central differencing, Re ~ 1e6, no relaxation) must raise, never return NaN results."""
    from cfd.core.errors import CFDError
    m = rect_hgrid(10, 10, patch_names=("a", "b", "lid", "d"))
    s = IncompressibleSolver(m, cavity_bcs(), 1.0, 1e-6, IncompressibleSettings(convection="central", alpha_u=1.0, alpha_p=1.0,
                             coupling="simplec", max_iterations=300))
    with np.errstate(all="ignore"), pytest.raises(CFDError, match="Divergence"):
        s.run()


def _run_process(case_file, out, extra=(), control=None):
    cmd = [sys.executable, "-u", "-m", "cfd.solver.run", "--case", case_file, "--out", out, "--engine", "python", *extra]
    if control:
        cmd += ["--control", control]
    return subprocess.Popen(cmd, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8")


def test_solver_process_protocol_pause_stop_restart(tmp_path):
    import shutil
    from cfd.core.case import Case
    from cfd.solver.cpp_backend import write_control
    ex = os.path.join(ROOT, "examples")
    shutil.copy(os.path.join(ex, "cavity_re100.su2"), tmp_path / "cavity_re100.su2")
    case = Case.load(os.path.join(ex, "cavity_re100.cfdcase.json"))
    case.solver["incompressible"]["max_iterations"] = 5000
    cf = str(tmp_path / "c.cfdcase.json")
    case.save(cf)
    out = str(tmp_path / "out")
    ctl = str(tmp_path / "control.txt")
    write_control(ctl, "run")
    p = _run_process(cf, out, control=ctl)
    seen = 0
    t0 = time.time()
    while seen < 5 and time.time() - t0 < 60:
        line = p.stdout.readline()
        seen += line.startswith("@ITER ")
    assert seen >= 5
    write_control(ctl, "stop")
    rest, err = p.communicate(timeout=60)
    done = [l for l in rest.splitlines() if l.startswith("@DONE ")][-1]
    info = json.loads(done[6:])
    assert info["status"] == "stopped" and p.returncode == 0
    for f in ("result.npz", "restart.npz", "history.csv", "result.vtu"):
        assert os.path.exists(os.path.join(out, f))
    # restart continues the iteration counter
    case.solver["incompressible"]["max_iterations"] = info["iterations"] + 5
    case.save(cf)
    p2 = _run_process(cf, str(tmp_path / "out2"), ("--restart", os.path.join(out, "restart.npz")))
    o2, _ = p2.communicate(timeout=120)
    its = [json.loads(l[6:])["iteration"] for l in o2.splitlines() if l.startswith("@ITER ")]
    assert its and its[0] == info["iterations"] + 1


def test_solver_process_reports_unsupported_case(tmp_path):
    import shutil
    from cfd.core.case import Case
    ex = os.path.join(ROOT, "examples")
    shutil.copy(os.path.join(ex, "naca0012_sa_re1e6.su2"), tmp_path / "naca0012_sa_re1e6.su2")
    case = Case.load(os.path.join(ex, "naca0012_sa_re1e6.cfdcase.json"))
    case.physics.regime = "compressible"                 # density-based solver: planned, not implemented
    cf = str(tmp_path / "n.cfdcase.json")
    case.save(cf)
    p = _run_process(cf, str(tmp_path / "o"))
    o, _ = p.communicate(timeout=60)
    assert p.returncode == 1 and "@ERROR" in o and "implemented" in o
