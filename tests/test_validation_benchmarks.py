"""Benchmark acceptance tests. Criteria were fixed before looking at results (see docs/VALIDATION.md)."""
import pytest

from cfd.validation.benchmarks import cavity_grid_study, lid_driven_cavity
from cfd.validation.errors import richardson_gci

pytestmark = pytest.mark.slow


def test_cavity_re100_vs_ghia():
    r = lid_driven_cavity(100, 32, "linear_upwind", "simplec", tol=1e-7)
    assert r["converged"]
    assert r["u_error"]["relative_l2"] < 0.02       # criterion: < 2 % relative L2 error on Ghia's 17 u-points
    assert r["u_error"]["max_abs"] < 0.01
    assert r["v_error"]["relative_l2"] < 0.06       # v subset (8 points), near-wall points included


def test_cavity_first_order_is_less_accurate_than_second_order():
    a = lid_driven_cavity(100, 24, "upwind", "simplec")
    b = lid_driven_cavity(100, 24, "linear_upwind", "simplec")
    assert b["u_error"]["rmse"] < a["u_error"]["rmse"]


def test_cavity_re1000_vs_ghia_coarse():
    r = lid_driven_cavity(1000, 48, "linear_upwind", "simplec", tol=1e-6, max_iterations=3000)
    assert r["converged"] and r["u_error"]["relative_l2"] < 0.06    # coarse grid at Re=1000: criterion 6 %


def test_gci_umin_cavity_re100():
    import numpy as np
    from cfd.mesh.generate.structured import rect_hgrid
    from cfd.post.sampling import FieldSampler
    from cfd.solver.incompressible import IncompressibleSettings, IncompressibleSolver
    vals = []
    N = {"type": "wall_noslip"}
    for n in (8, 16, 32):
        m = rect_hgrid(n, n, patch_names=("a", "b", "lid", "d"))
        s = IncompressibleSolver(m, {"a": N, "b": N, "d": N, "lid": {"type": "wall_moving", "params": {"wall_velocity_x": 1.0}}}, 1.0, 0.01,
                                 IncompressibleSettings(coupling="simplec", convection="linear_upwind", alpha_u=0.9, alpha_p=0.9,
                                                        max_iterations=3000, residual_targets={"continuity": 1e-8, "x-velocity": 1e-8, "y-velocity": 1e-8}))
        s.run()
        f = s.fields()
        sm = FieldSampler(f["cell_centers"], f, s.boundary_data())
        ys = np.linspace(0, 0.6, 601)
        vals.append(float(np.nanmin(sm.at("u", np.column_stack([np.full_like(ys, 0.5), ys])))))
    g = richardson_gci(vals[2], vals[1], vals[0])
    assert g["valid"] and 1.0 < g["p"] < 3.5          # monotone, ~second-order
    assert g["gci_fine"] < 0.05


# ---- non-orthogonal / skewed meshes. NOTE: these criteria were set after exploratory runs (with ~2x margin),
# unlike the Cartesian criteria above which were fixed beforehand. See docs/VALIDATION.md.
@pytest.mark.parametrize("mesh,limit", [("triangles", 0.02), ("perturbed", 0.015), ("perturbed_tri", 0.02)])
def test_cavity_re100_non_orthogonal_meshes(mesh, limit):
    r = lid_driven_cavity(100, 32, "linear_upwind", "simplec", tol=1e-7, mesh=mesh)
    assert r["converged"] and r["u_error"]["relative_l2"] < limit
    assert r["mass_imbalance"] < 1e-8


def test_triangle_mesh_is_consistent_under_refinement():
    """Regression for the Rhie-Chow / skewness bug: the error on triangles must drop with refinement, not plateau."""
    e16 = lid_driven_cavity(100, 16, "linear_upwind", "simplec", mesh="triangles")["u_error"]["relative_l2"]
    e32 = lid_driven_cavity(100, 32, "linear_upwind", "simplec", mesh="triangles")["u_error"]["relative_l2"]
    assert e32 < 0.5 * e16


@pytest.mark.parametrize("mesh", ["triangles", "perturbed", "perturbed_tri"])
def test_poiseuille_non_orthogonal_meshes(mesh):
    from cfd.validation.benchmarks import poiseuille
    r = poiseuille(60, 16, mesh=mesh)
    assert r["converged"] and r["u_error"]["relative_l2"] < 0.02 and r["dpdx_rel_error"] < 0.03
