"""Spalart-Allmaras, wall distance, farfield BC, reference values and mesh scaling (v0.5)."""
import os
import tempfile

import numpy as np
import pytest

from cfd.mesh.generate.structured import flat_plate_grid, naca4_ogrid, rect_hgrid
from cfd.physics.reference import directions, farthest_pair, guess_reference
from cfd.solver import cpp_backend as cb
from cfd.solver.incompressible import IncompressibleSettings, IncompressibleSolver

HAVE_CPP = cb.find_executable() is not None
needs_cpp = pytest.mark.skipif(not HAVE_CPP, reason="C++ solver executable (bin/cfdsolve) not built")

# NASA TMR 2-D zero-pressure-gradient flat plate, SA, CFL3D on the finest 545x385 grid (TMR data as quoted by the
# Luminary V&V page, https://luminary.ai/verification-and-validation/turbulent_flat_plate/): Cf(x=0.97) and CD (L_ref = 2).
TMR_CF097 = 0.0027056
TMR_CD = 0.0028599


def plate_case(U=1.0, mu=2e-7):
    sa = {"nutilda_ratio": 3.0}        # TMR freestream nu~ = 3 nu (v0.6 default is Fluent's I = 5 %, mu_t/mu = 10)
    bcs = {"inlet": {"type": "velocity_inlet", "params": {"velocity_magnitude": U, "direction_x": 1.0, "direction_y": 0.0, **sa}},
           "symmetry": {"type": "symmetry"}, "plate": {"type": "wall_noslip"},
           "outlet": {"type": "pressure_outlet", "params": {"static_pressure_abs": 0.0, **sa}},
           "top": {"type": "farfield", "params": {"velocity_magnitude": U, "aoa": 0.0, **sa}}}
    st = IncompressibleSettings(coupling="simplec", convection="linear_upwind", alpha_u=0.8, alpha_p=0.8, max_iterations=4000,
                                residual_targets={"continuity": 1e-6, "x-velocity": 1e-9, "y-velocity": 1e-9, "nuTilde": 1e-9})
    ref = dict(rho=1.0, U=U, L=2.0, A=2.0, moment_point=(0, 0, 0))
    ex = dict(turbulence="spalart_allmaras", ref=ref, force_every=20, **directions(0.0))
    return bcs, st, ex, ref


# ------------------------------------------------------------------------------------------------ wall distance
@needs_cpp
def test_wall_distance_is_exact_on_a_circle(tmp_path):
    """Cell-centre distance to a circular wall (polygonal O-grid) must equal the exact point-to-polygon distance."""
    m = naca4_ogrid("0012", 65, 30, 1e-3, 10.0)
    bcs = {"airfoil": {"type": "wall_noslip"}, "farfield": {"type": "farfield", "params": {"velocity_magnitude": 1.0, "aoa": 0.0}}}
    st = IncompressibleSettings(max_iterations=1)
    r = cb.solve(m, bcs, 1.0, 1e-3, st, str(tmp_path), threads=1, initial={"velocity": (1.0, 0.0)},
                 extra=dict(turbulence="spalart_allmaras", ref=dict(rho=1, U=1, L=1, A=1)))
    d = r["fields"]["wall_distance"]
    cc = r["geo"].cell_centers[:, :2]
    wall = m.patch("airfoil").blocks[0].conn
    a, b = m.points[wall[:, 0], :2], m.points[wall[:, 1], :2]
    ab = b - a
    t = np.clip(np.einsum("cij,ij->ci", cc[:, None, :] - a[None], ab) / (ab ** 2).sum(1), 0, 1)
    proj = a[None] + t[..., None] * ab[None]
    exact = np.sqrt(((cc[:, None, :] - proj) ** 2).sum(-1)).min(1)
    assert np.abs(d - exact).max() < 1e-12 * max(1.0, exact.max())


# ------------------------------------------------------------------------------------------------ farfield BC
def test_farfield_classifies_faces_and_python_cpp_agree(tmp_path):
    """Laminar channel-like box: farfield on all four sides, flow at 20 deg. Uniform flow is the exact solution."""
    m = rect_hgrid(12, 8, 2.0, 1.0, patch_names=("a", "b", "c", "d"))
    ff = {"type": "farfield", "params": {"velocity_magnitude": 2.0, "aoa": np.radians(20.0)}}
    bcs = {n: ff for n in "abcd"}
    st = IncompressibleSettings(coupling="simplec", alpha_u=0.9, alpha_p=0.9, max_iterations=50)
    uinf = 2.0 * np.array([np.cos(np.radians(20)), np.sin(np.radians(20))])
    s = IncompressibleSolver(m, bcs, 1.0, 1e-3, st, p_operating=0.0, initial={"velocity": tuple(uinf)})
    s.run()
    assert np.abs(s.u - uinf).max() < 1e-6
    assert set(np.unique(s.kind)) == {1, 2}                  # inlet and outlet faces, never 'farfield' left over
    if HAVE_CPP:
        r = cb.solve(m, bcs, 1.0, 1e-3, st, str(tmp_path), threads=1, initial={"velocity": tuple(uinf)})
        assert np.abs(r["fields"]["u"] - uinf[0]).max() < 1e-6 and np.abs(r["fields"]["v"] - uinf[1]).max() < 1e-6


def test_initial_outlet_flux_keeps_uniform_flow_exact():
    """Regression (v0.4 bug): outlet faces started with zero mass flux, so even an exact uniform flow blew up at high Re."""
    m = rect_hgrid(4, 3, 2.0, 1.0, patch_names=("bottom", "right", "top", "left"))
    bcs = {"left": {"type": "velocity_inlet", "params": {"velocity_magnitude": 1.0, "direction_x": 1.0, "direction_y": 0.0}},
           "right": {"type": "pressure_outlet", "params": {"static_pressure_abs": 0.0}}, "top": {"type": "symmetry"}, "bottom": {"type": "symmetry"}}
    s = IncompressibleSolver(m, bcs, 1.0, 1e-7, IncompressibleSettings(max_iterations=5), p_operating=0.0, initial={"velocity": (1.0, 0.0)})
    s.run()
    assert np.abs(s.u[:, 0] - 1.0).max() < 1e-12 and np.abs(s.u[:, 1]).max() < 1e-12


# ------------------------------------------------------------------------------------------------ reference values (the "28 m" bug)
def test_reference_length_uses_only_noslip_bodies():
    """A slip wall / symmetry on the outer boundary must not enter the reference length (v0.4 returned the domain size)."""
    m = naca4_ogrid("0012", 65, 30, 1e-3, 14.0)
    bcs = {"airfoil": {"type": "wall_noslip"}, "farfield": {"type": "wall_slip"}}
    g = guess_reference(m, bcs, 1.225, 1.8e-5)
    assert abs(g.length - 1.0) < 1e-3                       # chord, not 28 (= farfield diameter)
    assert g.ignored_patches == ["farfield"]
    assert abs(g.leading_edge[0]) < 1e-3 and abs(g.trailing_edge[0] - 1.0) < 1e-3
    assert abs(g.moment_point[0] - 0.25) < 1e-3              # quarter chord
    assert g.area == pytest.approx(g.length)                 # 2-D: L x 1 m


def test_reference_flow_angle_and_reynolds():
    m = naca4_ogrid("0012", 33, 10, 1e-3, 10.0)
    bcs = {"airfoil": {"type": "wall_noslip"}, "farfield": {"type": "farfield", "params": {"velocity_magnitude": 30.0, "aoa": np.radians(4.0)}}}
    g = guess_reference(m, bcs, 1.225, 1.7894e-5)
    assert g.flow_angle_deg == pytest.approx(4.0) and g.velocity == 30.0
    assert g.reynolds == pytest.approx(1.225 * 30.0 * g.length / 1.7894e-5)
    d = directions(4.0)
    assert np.dot(d["lift_dir"], d["drag_dir"]) == pytest.approx(0.0, abs=1e-15)


def test_farthest_pair_exact():
    rng = np.random.default_rng(3)
    p = np.column_stack([rng.normal(size=(400, 2)), np.zeros(400)])
    a, b, L = farthest_pair(p)
    d = np.sqrt(((p[:, None] - p[None]) ** 2).sum(-1)).max()
    assert L == pytest.approx(d, rel=1e-14)


# ------------------------------------------------------------------------------------------------ mesh scale
@needs_cpp
def test_mesh_scale_direct_su2_equals_prescaled_mesh(tmp_path):
    """The C++ direct-SU2 reader applies 'scale' exactly like the Python path that scales the points before export."""
    from cfd.mesh.io import write_mesh
    m = rect_hgrid(10, 10, 1.0, 1.0, patch_names=("a", "b", "lid", "d"))
    su2 = str(tmp_path / "m.su2")
    write_mesh(m, su2)
    bcs = {"a": {"type": "wall_noslip"}, "b": {"type": "wall_noslip"}, "d": {"type": "wall_noslip"},
           "lid": {"type": "wall_moving", "params": {"wall_velocity_x": 1.0}}}
    st = IncompressibleSettings(coupling="simplec", alpha_u=0.9, alpha_p=0.9, max_iterations=3000,
                                residual_targets={k: 1e-10 for k in ("continuity", "x-velocity", "y-velocity")})
    case_txt = str(tmp_path / "case.txt")
    cb.write_case_file(case_txt, 2, ["a", "b", "lid", "d"], bcs, 1.0, 1e-4, st, 0.0, None, 1, extra={"scale": 0.1})
    out = tmp_path / "direct"
    out.mkdir()
    cb.run_executable(None, str(out), 1, su2=su2, case_file=case_txt)
    m2 = rect_hgrid(10, 10, 0.1, 0.1, patch_names=("a", "b", "lid", "d"))
    r = cb.solve(m2, bcs, 1.0, 1e-4, st, str(tmp_path / "py"), threads=1)
    cc = cb.read_cell_centers(str(out / "cell_centers.bin"))
    f = cb.read_fields(str(out / "fields.bin"), type("G", (), {"cell_centers": cc}))
    assert np.abs(cc - r["geo"].cell_centers).max() < 1e-14
    assert np.abs(f["u"] - r["fields"]["u"]).max() < 1e-9


# ------------------------------------------------------------------------------------------------ SA: TMR flat plate
@needs_cpp
def test_sa_flat_plate_against_nasa_tmr(tmp_path):
    """Acceptance (fixed before the run): on the 80x60 grid, Cf(x=0.97) and CD within 2 % of CFL3D 545x385;
    pressure drag ~ 0; Python surface integration equals the C++ force integration; y+ < 1 everywhere."""
    from cfd.post.surface import integrate
    m = flat_plate_grid(16, 64, 60, first_height=2e-6)
    bcs, st, ex, ref = plate_case()
    r = cb.solve(m, bcs, 1.0, 2e-7, st, str(tmp_path), threads=2, initial={"velocity": (1.0, 0.0)}, extra=ex)
    assert r["done"]["status"] == "converged"
    s = r["surface"]
    x = s.x[:, 0]
    o = np.argsort(x)
    cf097 = np.interp(0.97, x[o], (s.tau[:, 0] / 0.5)[o])
    f = integrate(s, ref, directions(0.0))
    assert abs(cf097 / TMR_CF097 - 1) < 0.02
    assert abs(f["CD"] / TMR_CD - 1) < 0.02
    assert abs(f["CD_p"]) < 1e-12
    assert f["CD"] == pytest.approx(r["done"]["coefficients"]["CD"], rel=1e-9)
    assert s.yplus.max() < 1.0
    fl = r["fields"]
    assert fl["nuTilde"].min() >= 0 and (fl["mu_t"] / 2e-7).max() > 100        # turbulent boundary layer developed
    assert r["records"][-1]["residuals"]["nuTilde"] < 1e-8


@needs_cpp
def test_sa_restart_continues_exactly(tmp_path):
    """Run 60 iterations, or 30 + restart + 30: identical fields (nuTilde is part of the restart file)."""
    m = flat_plate_grid(6, 20, 20, first_height=1e-5)
    bcs, st, ex, ref = plate_case()
    st.max_iterations = 60
    a = cb.solve(m, bcs, 1.0, 2e-7, st, str(tmp_path / "a"), threads=1, initial={"velocity": (1.0, 0.0)}, extra=ex)
    st.max_iterations = 30
    cb.solve(m, bcs, 1.0, 2e-7, st, str(tmp_path / "b"), threads=1, initial={"velocity": (1.0, 0.0)}, extra=ex)
    st.max_iterations = 60
    cb.export_problem(m, bcs, 1.0, 2e-7, st, str(tmp_path / "c" / "cppdata"), 0.0, {"velocity": (1.0, 0.0)}, 1, extra=ex)
    import json
    rec = []
    cb.run_executable(str(tmp_path / "c" / "cppdata"), str(tmp_path / "c"), 1, restart=str(tmp_path / "b" / "cpp_restart.bin"),
                      on_line=lambda t, p: rec.append(json.loads(p)) if t == "ITER" else None)
    # the scaled continuity residual continues (same normalisation as the uninterrupted run), it does not jump back to 1
    assert abs(rec[0]["residuals"]["continuity"] / a["records"][30]["residuals"]["continuity"] - 1) < 1e-6
    g = a["geo"]
    fc = cb.read_fields(str(tmp_path / "c" / "fields.bin"), g)
    assert np.abs(fc["nuTilde"] - a["fields"]["nuTilde"]).max() < 1e-14 and np.abs(fc["u"] - a["fields"]["u"]).max() < 1e-12


@needs_cpp
def test_sa_thread_count_does_not_change_the_answer(tmp_path):
    m = flat_plate_grid(6, 20, 20, first_height=1e-5)
    bcs, st, ex, ref = plate_case()
    st.max_iterations = 40
    r1 = cb.solve(m, bcs, 1.0, 2e-7, st, str(tmp_path / "1"), threads=1, initial={"velocity": (1.0, 0.0)}, extra=ex)
    r2 = cb.solve(m, bcs, 1.0, 2e-7, st, str(tmp_path / "2"), threads=2, initial={"velocity": (1.0, 0.0)}, extra=ex)
    assert np.abs(r1["fields"]["nuTilde"] - r2["fields"]["nuTilde"]).max() < 1e-13


def test_python_engine_refuses_sa_with_clear_message(tmp_path):
    from cfd.core.case import Case
    from cfd.mesh.io import write_mesh
    from cfd.solver.run import main
    m = flat_plate_grid(4, 8, 6, first_height=1e-3)
    write_mesh(m, str(tmp_path / "m.su2"))
    c = Case(name="x")
    c.mesh.path, c.mesh.dim, c.mesh.patches = str(tmp_path / "m.su2"), 2, [p.name for p in m.patches]
    c.physics.turbulence = "spalart_allmaras"
    from cfd.physics.materials import builtin_materials
    c.material = builtin_materials()["air"].to_dict()
    c.boundary_conditions = plate_case()[0]
    c.solver = {"engine": "python"}
    c.save(str(tmp_path / "c.json"))
    import io
    import contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = main(["--case", str(tmp_path / "c.json"), "--out", str(tmp_path / "o")])
    assert rc == 1 and "C++ engine" in buf.getvalue()


# ------------------------------------------------------------------------------------------------ outputs
@needs_cpp
def test_vtu_with_turbulence_fields_is_readable(tmp_path):
    import meshio
    from cfd.mesh.io import write_mesh
    m = flat_plate_grid(4, 10, 8, first_height=1e-4)
    su2 = str(tmp_path / "m.su2")
    write_mesh(m, su2)
    bcs, st, ex, ref = plate_case()
    st.max_iterations = 5
    case_txt = str(tmp_path / "case.txt")
    cb.write_case_file(case_txt, 2, [p.name for p in m.patches], bcs, 1.0, 2e-7, st, 0.0, {"velocity": (1.0, 0.0)}, 1, extra=ex)
    cb.run_executable(None, str(tmp_path), 1, su2=su2, case_file=case_txt)
    v = meshio.read(str(tmp_path / "result.vtu"))
    assert sum(len(b.data) for b in v.cells) == m.n_cells
    for k in ("U", "p", "nuTilde", "mu_t", "mu_t_over_mu", "wall_distance"):
        assert k in v.cell_data
    assert os.path.exists(tmp_path / "surface.csv")
