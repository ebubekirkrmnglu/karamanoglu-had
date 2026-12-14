"""Two-equation RANS models (v0.6): standard / RNG / realizable k-epsilon with Enhanced Wall Treatment, Wilcox k-omega, SST k-omega.

Reference: NASA TMR 2-D zero-pressure-gradient flat plate (CFL3D SA, 545x385 grid: Cf(x=0.97) = 0.0027056, CD = 0.0028599).
The two-equation models are not expected to reproduce the SA numbers exactly; the published model-to-model spread on this case is a
few per cent, so the acceptance band is +-5 % (measured on the 80x60 test grid: see docs/VALIDATION.md).
"""
import numpy as np
import pytest

from cfd.mesh.generate.structured import flat_plate_grid, naca4_cgrid
from cfd.physics.reference import directions
from cfd.physics.turbulence_bc import inflow_values
from cfd.solver import cpp_backend as cb
from cfd.solver.incompressible import IncompressibleSettings

HAVE_CPP = cb.find_executable() is not None
needs_cpp = pytest.mark.skipif(not HAVE_CPP, reason="C++ solver executable (bin/cfdsolve) not built")
TMR_CF097, TMR_CD = 0.0027056, 0.0028599
TARGETS = {k: 1e-9 for k in ("x-velocity", "y-velocity", "nuTilde", "k", "epsilon", "omega")}


def _plate(model, tmp_path, it=8000):
    m = flat_plate_grid(16, 64, 60, first_height=2e-6)
    tp = {"turb_method": "intensity_viscosity_ratio", "turb_intensity": 0.01, "turb_viscosity_ratio": 1.0}
    bcs = {"inlet": {"type": "velocity_inlet", "params": dict(velocity_magnitude=1.0, direction_x=1.0, direction_y=0.0, **tp)},
           "symmetry": {"type": "symmetry"}, "plate": {"type": "wall_noslip"},
           "outlet": {"type": "pressure_outlet", "params": dict(static_pressure_abs=0.0, **tp)},
           "top": {"type": "farfield", "params": dict(velocity_magnitude=1.0, aoa=0.0, **tp)}}
    st = IncompressibleSettings(coupling="simplec", convection="linear_upwind", alpha_u=0.8, alpha_p=0.8, max_iterations=it,
                                residual_targets=dict(TARGETS, continuity=1e-6))
    ref = dict(rho=1.0, U=1.0, L=2.0, A=2.0, moment_point=(0, 0, 0))
    r = cb.solve(m, bcs, 1.0, 2e-7, st, str(tmp_path), threads=2, initial={"velocity": (1.0, 0.0)},
                 extra=dict(turbulence=model, ref=ref, force_every=50, alpha_mut=0.6, **directions(0.0)))
    from cfd.post.surface import integrate
    s = r["surface"]
    x = s.x[:, 0]
    o = np.argsort(x)
    cf = float(np.interp(0.97, x[o], (s.tau[:, 0] / 0.5)[o]))
    return r, cf, integrate(s, ref, directions(0.0))["CD"]


@needs_cpp
@pytest.mark.slow
@pytest.mark.parametrize("model", ["k_epsilon", "rng_k_epsilon", "realizable_k_epsilon", "k_omega", "sst_k_omega"])
def test_flat_plate_two_equation_models(model, tmp_path):
    r, cf, cd = _plate(model, tmp_path)
    assert abs(cf / TMR_CF097 - 1) < 0.05, (model, cf)
    assert abs(cd / TMR_CD - 1) < 0.05, (model, cd)
    assert r["surface"].yplus.max() < 1.0
    f = r["fields"]
    assert np.all(f["k"] > 0) and np.all(np.isfinite(f["mu_t"]))


def _naca0(model, tmp_path, it):
    m = naca4_cgrid("0012", 65, 24, 64, 2e-6, 100, 100)
    tp = {"turb_method": "intensity_viscosity_ratio", "turb_intensity": 0.001, "turb_viscosity_ratio": 1.0}
    ff = {"type": "farfield", "params": dict(velocity_magnitude=1.0, aoa=0.0, **tp)}
    bcs = {"airfoil": {"type": "wall_noslip"}, "farfield": ff, "outlet": ff}
    st = IncompressibleSettings(coupling="simple", convection="limited_linear_upwind", alpha_u=0.7, alpha_p=0.3, max_iterations=it,
                                residual_targets=dict(TARGETS, continuity=1e-7))
    ref = dict(rho=1.0, U=1.0, L=1.0, A=1.0, moment_point=(0.25, 0, 0))
    return cb.solve(m, bcs, 1.0, 1 / 6e6, st, str(tmp_path), threads=2, initial={"velocity": (1.0, 0.0)},
                    extra=dict(turbulence=model, ref=ref, force_every=1, **directions(0.0))), ref


@needs_cpp
def test_omega_stays_positive_at_the_trailing_edge(tmp_path):
    """Regression (v0.6): on the C-grid trailing edge the unlimited non-orthogonal diffusion correction of the omega equation
    (omega jumps by ~1e8 across the first cells) drove omega to the floor after ONE iteration and mu_t to 1e10 (Wilcox diverged at
    iteration 2, SST gave CD twice too large and an asymmetric solution at alpha = 0)."""
    r, _ = _naca0("k_omega", tmp_path, 1)
    f = r["fields"]
    assert f["omega"].min() > 1e-3 and f["mu_t"].max() < 1e3 * (1 / 6e6)


@needs_cpp
@pytest.mark.slow
@pytest.mark.parametrize("model", ["sst_k_omega", "k_omega"])
def test_naca0012_zero_lift_symmetric(model, tmp_path):
    """NACA 0012, Re 6e6, alpha 0, coarse 65x24x64 C-grid: CL = 0 by symmetry, CD close to SA on the same grid (0.0095; TMR fine-grid
    SST 0.0081)."""
    from cfd.post.surface import integrate
    r, ref = _naca0(model, tmp_path, 2500)
    f = integrate(r["surface"], ref, directions(0.0))
    assert abs(f["CL"]) < 2e-3
    assert 0.0080 < f["CD"] < 0.0105


def test_fluent_inflow_values():
    """Fluent 'Intensity and Viscosity Ratio': k = 1.5 (U I)^2, eps = rho Cmu k^2 / mu_t, omega = rho k / mu_t."""
    v = inflow_values({"turb_method": "intensity_viscosity_ratio", "turb_intensity": 0.05, "turb_viscosity_ratio": 10.0}, 20.0, 1.2, 1.8e-5)
    k = 1.5 * (20 * 0.05) ** 2
    assert np.isclose(v["k"], k) and np.isclose(v["eps"], 1.2 * 0.09 * k * k / 1.8e-4) and np.isclose(v["omega"], 1.2 * k / 1.8e-4)
    v = inflow_values({"turb_method": "intensity_length_scale", "turb_intensity": 0.01, "turb_length_scale": 0.1}, 10.0, 1.0, 1e-5)
    k = 1.5 * 0.01
    assert np.isclose(v["eps"], 0.09 ** 0.75 * k ** 1.5 / 0.1) and np.isclose(v["omega"], k ** 0.5 / (0.09 ** 0.25 * 0.1))


@needs_cpp
def test_force_convergence_criterion(tmp_path):
    """v0.6.1: with force_conv_tol the run does not stop on residuals alone; CL and CD must be steady over the window."""
    m = naca4_cgrid("4412", 65, 24, 64, 2e-6, 100, 100)
    a = np.radians(4.0)
    ff = {"type": "farfield", "params": dict(velocity_magnitude=1.0, aoa=a, nutilda_ratio=3.0)}
    bcs = {"airfoil": {"type": "wall_noslip"}, "farfield": ff, "outlet": ff}
    ref = dict(rho=1.0, U=1.0, L=1.0, A=1.0, moment_point=(0.25, 0, 0))
    out = {}
    for tol in (0.0, 2e-3):
        st = IncompressibleSettings(coupling="simple", convection="limited_linear_upwind", alpha_u=0.7, alpha_p=0.3, max_iterations=3000,
                                    residual_targets={"continuity": 1e-3, "x-velocity": 1e-3, "y-velocity": 1e-3, "nuTilde": 1e-3})
        r = cb.solve(m, bcs, 1.0, 1 / 3e6, st, str(tmp_path / f"t{tol}"), threads=2, initial={"velocity": (np.cos(a), np.sin(a))},
                     extra=dict(turbulence="spalart_allmaras", ref=ref, force_every=1, force_conv_tol=tol, force_conv_window=100,
                                **directions(4.0)))
        out[tol] = r
    n0, n1 = len(out[0.0]["records"]), len(out[2e-3]["records"])
    assert out[0.0]["done"]["status"] == "converged" and out[2e-3]["done"]["status"] == "converged"
    assert n1 > n0                                         # loose residual targets alone stop too early
    cl = np.array([rec["coefficients"]["CL"] for rec in out[2e-3]["records"][-100:]])
    assert np.ptp(cl) <= 2e-3 * max(abs(cl[-1]), 0.1) * 1.0001
