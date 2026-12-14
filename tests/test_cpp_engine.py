"""Tests of the C++ solver core (skipped when bin/cfdsolve[.exe] is not available)."""
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np
import pytest

from cfd.mesh.generate.structured import extrude_quads, perturb_interior_nodes, quads_to_triangles, rect_hgrid
from cfd.solver import cpp_backend as cb
from cfd.solver.incompressible import IncompressibleSettings, IncompressibleSolver, SolverSetupError

pytestmark = pytest.mark.skipif(cb.find_executable() is None, reason="C++ solver executable (bin/cfdsolve) not built")
ROOT = os.path.dirname(os.path.dirname(__file__))
N = {"type": "wall_noslip"}
LID = {"type": "wall_moving", "params": {"wall_velocity_x": 1.0}}
BCS = {"a": N, "b": N, "d": N, "lid": LID}


def tight(tol=1e-9, **kw):
    return IncompressibleSettings(coupling="simplec", convection="linear_upwind", alpha_u=0.9, alpha_p=0.9, max_iterations=4000,
                                  residual_targets={k: tol for k in ("continuity", "x-velocity", "y-velocity", "z-velocity")}, **kw)


@pytest.mark.parametrize("kind", ["cartesian", "triangles", "perturbed"])
def test_cpp_matches_python_reference(kind):
    from cfd.validation.benchmarks import make_variant
    m = make_variant(rect_hgrid(16, 16, patch_names=("a", "b", "lid", "d")), kind)
    py = IncompressibleSolver(m, BCS, 1.0, 0.01, tight())
    py.run()
    r = cb.solve(m, BCS, 1.0, 0.01, tight(), tempfile.mkdtemp(), threads=1)
    f, g = py.fields(), r["fields"]
    assert r["done"]["status"] == "converged"
    assert abs(r["done"]["iterations"] - py.iteration) <= 3
    assert np.abs(f["u"] - g["u"]).max() < 1e-6 and np.abs(f["v"] - g["v"]).max() < 1e-6 and np.abs(f["p"] - g["p"]).max() < 1e-6


def test_cpp_thread_count_does_not_change_the_answer():
    m = quads_to_triangles(rect_hgrid(20, 20, patch_names=("a", "b", "lid", "d")))
    r1 = cb.solve(m, BCS, 1.0, 0.01, tight(1e-10), tempfile.mkdtemp(), threads=1)
    r3 = cb.solve(m, BCS, 1.0, 0.01, tight(1e-10), tempfile.mkdtemp(), threads=3)
    assert r3["done"]["threads"] == 3 and r1["done"]["iterations"] == r3["done"]["iterations"]
    assert np.abs(r1["fields"]["u"] - r3["fields"]["u"]).max() < 1e-12


def test_cpp_cavity_re100_vs_ghia_finer_grid():
    from cfd.validation.benchmarks import lid_driven_cavity
    r = lid_driven_cavity(100, 64, "linear_upwind", "simplec", tol=1e-7, engine="cpp")
    assert r["converged"]
    assert r["u_error"]["relative_l2"] < 0.01          # criterion fixed beforehand: < 1 % on Ghia's 17 points (64x64)
    assert r["mass_imbalance"] < 1e-8


@pytest.mark.parametrize("mesh", ["cartesian", "triangles", "perturbed_tri"])
def test_cpp_poiseuille(mesh):
    from cfd.validation.benchmarks import poiseuille
    r = poiseuille(60, 16, mesh=mesh, engine="cpp")
    assert r["converged"] and r["u_error"]["relative_l2"] < 0.02 and r["dpdx_rel_error"] < 0.03


def test_cpp_3d_extruded_cavity_consistent_with_2d_under_refinement():
    """3-D path is only consistency-tested: the volume-weighted RMS difference to the 2-D solution is small and decreases."""
    SYM = {"type": "symmetry", "params": {}}
    bcs3 = dict(BCS, front=SYM, back=SYM)
    diffs = []
    for n in (8, 16):
        m2 = rect_hgrid(n, n, patch_names=("a", "b", "lid", "d"))
        m3 = extrude_quads(m2, nz=n // 2, depth=1.0)
        r2 = cb.solve(m2, BCS, 1.0, 0.01, tight(1e-10), tempfile.mkdtemp(), threads=1)
        r3 = cb.solve(m3, bcs3, 1.0, 0.01, tight(1e-10), tempfile.mkdtemp(), threads=1)
        nq, mid = m2.n_cells, n // 4
        d = r3["fields"]["u"][mid * nq:(mid + 1) * nq] - r2["fields"]["u"]
        V = r2["geo"].cell_volumes
        diffs.append(float(np.sqrt((d**2 * V).sum() / V.sum())))
        assert np.abs(r3["fields"]["w"]).max() < 2e-3          # symmetric problem: out-of-plane velocity stays tiny
    assert diffs[1] < 1e-3 and diffs[1] < 0.8 * diffs[0]


def test_export_rejects_unsupported_or_missing_bcs(tmp_path):
    m = rect_hgrid(4, 4, patch_names=("a", "b", "lid", "d"))
    with pytest.raises(SolverSetupError, match="not supported"):
        cb.export_problem(m, dict(BCS, a={"type": "periodic", "params": {}}), 1.0, 0.01, tight(), str(tmp_path))
    with pytest.raises(SolverSetupError, match="no boundary condition"):
        cb.export_problem(m, {k: v for k, v in BCS.items() if k != "d"}, 1.0, 0.01, tight(), str(tmp_path))
    with pytest.raises(SolverSetupError, match="velocity_magnitude"):
        cb.export_problem(m, dict(BCS, a={"type": "velocity_inlet", "params": {}}), 1.0, 0.01, tight(), str(tmp_path))


def test_cpp_reports_errors_clearly(tmp_path):
    m = rect_hgrid(4, 4, patch_names=("a", "b", "lid", "d"))
    cb.export_problem(m, {k: N for k in "abd"} | {"lid": N}, 1.0, 0.01, tight(), str(tmp_path / "d"))
    from cfd.core.errors import CFDError
    with pytest.raises(CFDError, match="nothing drives"):
        cb.run_executable(str(tmp_path / "d"), str(tmp_path), 1)
    with pytest.raises(CFDError):
        cb.run_executable(str(tmp_path / "missing"), str(tmp_path), 1)


def _wrapper(case_file, out, *extra, control=None):
    cmd = [sys.executable, "-u", "-m", "cfd.solver.run", "--case", case_file, "--out", out, "--engine", "cpp", *extra]
    if control:
        cmd += ["--control", control, "--parent-pid", str(os.getpid())]
    return subprocess.Popen(cmd, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def test_wrapper_pause_resume_stop_restart_with_cpp_engine(tmp_path):
    import select
    import shutil
    from cfd.core.case import Case
    ex = os.path.join(ROOT, "examples")
    shutil.copy(os.path.join(ex, "channel_re10.su2"), tmp_path / "channel_re10.su2")
    case = Case.load(os.path.join(ex, "channel_re10.cfdcase.json"))
    case.solver["incompressible"].update(max_iterations=10_000_000, residual_targets={"continuity": 1e-30, "x-velocity": 1e-30, "y-velocity": 1e-30})
    cf = str(tmp_path / "c.cfdcase.json")
    case.save(cf)
    ctl = str(tmp_path / "control.txt")
    cb.write_control(ctl, "run")
    p = _wrapper(cf, str(tmp_path / "o1"), control=ctl)
    n = 0
    t0 = time.time()
    while n < 20 and time.time() - t0 < 60:
        n += p.stdout.readline().startswith(b"@ITER ")
    assert n >= 20
    cb.write_control(ctl, "pause")
    time.sleep(1.0)
    while select.select([p.stdout], [], [], 0.3)[0]:            # drain what was already in flight
        if not p.stdout.readline():
            break
    assert not select.select([p.stdout], [], [], 1.0)[0], "solver kept iterating while paused"
    cb.write_control(ctl, "run")
    t0 = time.time()
    while time.time() - t0 < 30 and not select.select([p.stdout], [], [], 0.2)[0]:
        pass
    assert p.stdout.readline().startswith((b"@ITER ", b"@INFO "))
    cb.write_control(ctl, "stop")
    rest, err = p.communicate(timeout=120)
    done = json.loads([l for l in rest.decode("utf-8").splitlines() if l.startswith("@DONE ")][-1][6:])
    assert done["status"] == "stopped" and done["engine"] == "cpp" and p.returncode == 0
    for f in ("result.npz", "result.vtu", "history.csv", "cpp_restart.bin", "fields.bin"):
        assert os.path.exists(os.path.join(tmp_path, "o1", f)), f
    case.solver["incompressible"]["max_iterations"] = done["iterations"] + 5
    case.save(cf)
    p2 = _wrapper(cf, str(tmp_path / "o2"), "--restart", str(tmp_path / "o1" / "cpp_restart.bin"))
    o2, _ = p2.communicate(timeout=120)
    its = [json.loads(l[6:])["iteration"] for l in o2.decode("utf-8").splitlines() if l.startswith("@ITER ")]
    assert its and its[0] == done["iterations"] + 1 and its[-1] == done["iterations"] + 5


def test_solver_output_is_utf8_even_with_a_legacy_console_encoding(tmp_path):
    """Regression: on Windows the child wrote cp125x and the GUI showed '��z�c�'. The wrapper must always emit UTF-8."""
    import shutil
    from cfd.core.case import Case
    ex = os.path.join(ROOT, "examples")
    shutil.copy(os.path.join(ex, "cavity_re100.su2"), tmp_path / "cavity_re100.su2")
    case = Case.load(os.path.join(ex, "cavity_re100.cfdcase.json"))
    case.solver["incompressible"]["max_iterations"] = 3
    cf = str(tmp_path / "c.cfdcase.json")
    case.save(cf)
    env = dict(os.environ, PYTHONIOENCODING="cp1254", PYTHONUTF8="0")
    r = subprocess.run([sys.executable, "-m", "cfd.solver.run", "--case", cf, "--out", str(tmp_path / "o"), "--engine", "cpp"], cwd=ROOT, env=env,
                       stdin=subprocess.DEVNULL, capture_output=True, timeout=120)
    text = r.stdout.decode("utf-8")                       # must not raise and must contain the intact Turkish text
    assert "çözücü süreci başladı" in text and "�" not in text


def test_divergence_is_reported_as_a_clear_error_not_a_json_failure(tmp_path):
    from cfd.core.errors import CFDError
    m = rect_hgrid(12, 12, patch_names=("a", "b", "lid", "d"))
    st = IncompressibleSettings(convection="central", alpha_u=1.0, alpha_p=1.0, coupling="simplec", max_iterations=500)
    with pytest.raises(CFDError, match="Divergence|diverged"):
        cb.solve(m, BCS, 1.0, 1e-7, st, str(tmp_path), threads=1)


def test_parent_death_stops_the_solver(tmp_path):
    """The solver must not outlive the process that launched it."""
    import shutil
    from cfd.core.case import Case
    ex = os.path.join(ROOT, "examples")
    shutil.copy(os.path.join(ex, "channel_re10.su2"), tmp_path / "channel_re10.su2")
    case = Case.load(os.path.join(ex, "channel_re10.cfdcase.json"))
    case.solver["incompressible"].update(max_iterations=10_000_000, residual_targets={"continuity": 1e-30, "x-velocity": 1e-30, "y-velocity": 1e-30})
    cf = str(tmp_path / "c.cfdcase.json")
    case.save(cf)
    topo = cb.export_problem(__import__("cfd.mesh.io", fromlist=["read_mesh"]).read_mesh(str(tmp_path / "channel_re10.su2")), case.boundary_conditions,
                             998.2, 1e-3, IncompressibleSettings(max_iterations=10_000_000), str(tmp_path / "d"), 101325.0, None, 1)
    launcher = subprocess.Popen([sys.executable, "-c",
                                 "import subprocess,sys,os,time;"
                                 f"p=subprocess.Popen([{cb.find_executable()!r},'--data',{str(tmp_path / 'd')!r},'--out',{str(tmp_path)!r},'--threads','1','--parent-pid',str(os.getpid())],stdout=subprocess.DEVNULL);"
                                 "print(p.pid,flush=True);time.sleep(2)"], stdout=subprocess.PIPE, text=True)
    child_pid = int(launcher.stdout.readline())
    launcher.wait(timeout=30)                              # launcher exits -> child must notice within ~1-2 s and stop
    import psutil
    t0 = time.time()
    while psutil.pid_exists(child_pid) and time.time() - t0 < 15:
        time.sleep(0.2)
    assert not psutil.pid_exists(child_pid)


def test_engine_selection_rules(monkeypatch):
    from cfd.solver import run as runmod
    m3 = extrude_quads(rect_hgrid(2, 2, patch_names=("a", "b", "lid", "d")), nz=2)
    prob = {"mesh": m3}
    monkeypatch.delenv("CFD_ENGINE", raising=False)
    assert runmod.choose_engine("auto", prob) == "cpp"
    with pytest.raises(RuntimeError, match="3-D"):
        runmod.choose_engine("python", prob)
    monkeypatch.setenv("CFD_ENGINE", "python")
    with pytest.raises(RuntimeError, match="3-D"):
        runmod.choose_engine("auto", prob)
