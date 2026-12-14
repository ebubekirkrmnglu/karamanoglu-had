"""C++ mesh pre-processing (direct SU2 mode): topology/geometry must agree with the Python implementation."""
import os
import tempfile

import numpy as np
import pytest

from cfd.core.errors import CFDError
from cfd.mesh.generate.structured import extrude_mesh, hexes_to_tets, perturb_interior_nodes, quads_to_triangles, rect_hgrid
from cfd.mesh.io import write_mesh
from cfd.solver import cpp_backend as cb
from cfd.solver.incompressible import IncompressibleSettings

pytestmark = pytest.mark.skipif(cb.find_executable() is None, reason="C++ solver executable (bin/cfdsolve) not built")
N = {"type": "wall_noslip"}
SYM = {"type": "symmetry", "params": {}}
LID = {"type": "wall_moving", "params": {"wall_velocity_x": 1.0}}


def settings(tol=1e-10):
    return IncompressibleSettings(coupling="simplec", convection="linear_upwind", alpha_u=0.9, alpha_p=0.9, max_iterations=4000,
                                  residual_targets={k: tol for k in ("continuity", "x-velocity", "y-velocity", "z-velocity")})


def both_paths(mesh, bcs, rho=1.0, mu=0.01):
    """Solve once through the Python export path and once through the direct C++ SU2 reader."""
    st = settings()
    wa = tempfile.mkdtemp()
    ra = cb.solve(mesh, bcs, rho, mu, st, wa, threads=1)
    wb = tempfile.mkdtemp()
    su2 = os.path.join(wb, "m.su2")
    write_mesh(mesh, su2)
    case_txt = os.path.join(wb, "case.txt")
    cb.write_case_file(case_txt, mesh.dim, [p.name for p in mesh.patches], bcs, rho, mu, st, 0.0, None, 1)
    done = cb.run_executable(None, wb, 1, su2=su2, case_file=case_txt)
    cc = cb.read_cell_centers(os.path.join(wb, "cell_centers.bin"))
    fb = cb.read_fields(os.path.join(wb, "fields.bin"), type("G", (), {"cell_centers": cc}))
    return ra, fb, cc, done, wb


MESHES = {}


def _meshes():
    if not MESHES:
        base = rect_hgrid(10, 10, patch_names=("a", "b", "lid", "d"))
        MESHES["quads"] = (base, {"a": N, "b": N, "d": N, "lid": LID})
        MESHES["triangles"] = (quads_to_triangles(base), {"a": N, "b": N, "d": N, "lid": LID})
        MESHES["perturbed"] = (perturb_interior_nodes(base, 0.35), {"a": N, "b": N, "d": N, "lid": LID})
        b3 = {"a": N, "b": N, "d": N, "lid": LID, "front": SYM, "back": SYM}
        small = rect_hgrid(5, 5, patch_names=("a", "b", "lid", "d"))
        MESHES["hex"] = (extrude_mesh(small, nz=3, depth=0.6), b3)
        MESHES["wedge"] = (extrude_mesh(quads_to_triangles(small), nz=2, depth=0.5), b3)
        MESHES["tets"] = (hexes_to_tets(extrude_mesh(small, nz=2, depth=0.5)), b3)
    return MESHES


@pytest.mark.parametrize("kind", ["quads", "triangles", "perturbed", "hex", "wedge", "tets"])
def test_direct_su2_mode_matches_python_preprocessing(kind):
    mesh, bcs = _meshes()[kind]
    ra, fb, cc, done, _ = both_paths(mesh, bcs)
    fa = ra["fields"]
    assert done["status"] == "converged" and ra["done"]["status"] == "converged"
    assert np.abs(cc - fa["cell_centers"]).max() < 1e-12            # geometry (cell centres) agrees
    for k in ("u", "v", "p"):
        assert np.abs(fa[k] - fb[k]).max() < 1e-8, k                 # identical problem -> identical solution
    assert abs(done["iterations"] - ra["done"]["iterations"]) <= 2


def test_result_vtu_written_by_cpp_is_valid(tmp_path):
    import meshio
    mesh, bcs = _meshes()["wedge"]
    ra, fb, cc, done, wb = both_paths(mesh, bcs)
    m = meshio.read(os.path.join(wb, "result.vtu"))
    assert [b.type for b in m.cells][0] == "wedge" and sum(len(b.data) for b in m.cells) == mesh.n_cells
    assert np.allclose(m.points, mesh.points)
    U = np.concatenate(m.cell_data["U"])
    assert np.abs(U[:, 0] - fb["u"]).max() < 1e-12 and np.abs(np.concatenate(m.cell_data["p"]).ravel() - fb["p"]).max() < 1e-12
    assert np.abs(np.concatenate(m.cell_data["speed"]).ravel() - fb["speed"]).max() < 1e-12


def _write(tmp_path, text, name="bad.su2"):
    p = tmp_path / name
    p.write_text(text)
    return str(p)


def _run_direct(su2, tmp_path, patches=("wall",)):
    st = settings()
    bcs = {n: LID for n in patches}
    case_txt = str(tmp_path / "case.txt")
    cb.write_case_file(case_txt, 2, list(patches), bcs, 1.0, 0.01, st, 0.0, None, 1)
    return cb.run_executable(None, str(tmp_path), 1, su2=su2, case_file=case_txt)


SQUARE = """NDIME= 2
NELEM= 1
9 0 1 2 3 0
NPOIN= 4
0 0 0
1 0 1
1 1 2
0 1 3
NMARK= {nm}
{markers}"""


def test_direct_mode_reports_unassigned_boundary_faces(tmp_path):
    f = _write(tmp_path, SQUARE.format(nm=1, markers="MARKER_TAG= wall\nMARKER_ELEMS= 3\n3 0 1\n3 1 2\n3 2 3\n"))
    with pytest.raises(CFDError, match="no marker"):
        _run_direct(f, tmp_path)


def test_direct_mode_reports_wrong_marker_facets(tmp_path):
    f = _write(tmp_path, SQUARE.format(nm=1, markers="MARKER_TAG= wall\nMARKER_ELEMS= 4\n3 0 1\n3 1 2\n3 2 3\n3 0 2\n"))
    with pytest.raises(CFDError, match="does not match any mesh face|facet"):
        _run_direct(f, tmp_path)


def test_direct_mode_rejects_unsupported_and_malformed_files(tmp_path):
    with pytest.raises(CFDError, match="periodic"):
        _run_direct(_write(tmp_path, "NDIME= 2\nNPERIODIC= 1\n"), tmp_path)
    with pytest.raises(CFDError, match="unknown keyword"):
        _run_direct(_write(tmp_path, "NDIME= 2\nFOO= 1\n"), tmp_path)
    with pytest.raises(CFDError, match="outside"):
        _run_direct(_write(tmp_path, SQUARE.replace("9 0 1 2 3 0", "9 0 1 2 9 0").format(nm=0, markers="")), tmp_path)
    with pytest.raises(CFDError, match="cannot open"):
        _run_direct(str(tmp_path / "missing.su2"), tmp_path)
    with pytest.raises(CFDError, match="multi-zone"):
        _run_direct(_write(tmp_path, "NZONE= 2\n"), tmp_path)


def test_direct_mode_detects_case_mesh_mismatch(tmp_path):
    base = rect_hgrid(4, 4, patch_names=("a", "b", "lid", "d"))
    su2 = str(tmp_path / "m.su2")
    write_mesh(base, su2)
    st = settings()
    case_txt = str(tmp_path / "case.txt")
    cb.write_case_file(case_txt, 2, ["a", "b", "OTHER", "d"], {"a": N, "b": N, "d": N, "OTHER": LID}, 1.0, 0.01, st, 0.0, None, 1)
    with pytest.raises(CFDError, match="mismatch"):
        cb.run_executable(None, str(tmp_path), 1, su2=su2, case_file=case_txt)


def test_wrapper_uses_direct_mode_for_su2_and_never_loads_the_mesh_in_python(tmp_path):
    import json
    import shutil
    import subprocess
    import sys
    from cfd.core.case import Case
    root = os.path.dirname(os.path.dirname(__file__))
    ex = os.path.join(root, "examples")
    shutil.copy(os.path.join(ex, "channel_re10.su2"), tmp_path / "channel_re10.su2")
    case = Case.load(os.path.join(ex, "channel_re10.cfdcase.json"))
    cf = str(tmp_path / "c.cfdcase.json")
    case.save(cf)
    r = subprocess.run([sys.executable, "-m", "cfd.solver.run", "--case", cf, "--out", str(tmp_path / "o"), "--engine", "cpp"], cwd=root,
                       stdin=subprocess.DEVNULL, capture_output=True, timeout=120)
    out = r.stdout.decode("utf-8")
    assert r.returncode == 0 and "doğrudan okunuyor" in out and "mesh okunuyor (Python)" not in out
    done = json.loads([l for l in out.splitlines() if l.startswith("@DONE ")][-1][6:])
    assert done["direct_su2"] and done["status"] == "converged"
    for f in ("result.npz", "result.vtu", "history.csv", "cell_centers.bin", "cpp_restart.bin"):
        assert os.path.exists(tmp_path / "o" / f), f
    res = np.load(tmp_path / "o" / "result.npz")
    assert len(res["u"]) == 2000 and res["cell_centers"].shape == (2000, 3)
