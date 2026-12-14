# Validation results (auto-generated)

Generated: 2026-10-31 13:02:44 by `python -m cfd.validation.run_all`
Engine used for the runs below: **cpp** (the C++ and NumPy engines agree to ~1e-9, see tests/test_cpp_engine.py).

## Lid-driven cavity vs Ghia et al. (1982)

| case | iterations | rel. L2 error (u) | RMSE (u) | max abs (u) |
|---|---|---|---|---|
| cavity Re=100 16x16 cartesian linear_upwind/simplec [cpp] | 149 | 0.0215 | 0.00984 | 0.02289 |
| cavity Re=100 32x32 cartesian linear_upwind/simplec [cpp] | 173 | 0.0034 | 0.00156 | 0.00375 |
| cavity Re=100 64x64 cartesian linear_upwind/simplec [cpp] | 505 | 0.0037 | 0.00170 | 0.00406 |
| cavity Re=100 32x32 cartesian upwind/simplec [cpp] | 157 | 0.0291 | 0.01330 | 0.02311 |
| cavity Re=100 32x32 cartesian linear_upwind/simple [cpp] | 526 | 0.0034 | 0.00156 | 0.00375 |
| cavity Re=1000 64x64 cartesian linear_upwind/simplec [cpp] | 630 | 0.0209 | 0.00854 | 0.01680 |

## Non-orthogonal / skewed meshes (cavity Re=100, SIMPLEC + linear upwind)

| mesh | iterations | rel. L2 error (u) | max abs (u) | mass imbalance |
|---|---|---|---|---|
| triangles 16x16 | 200 | 0.0220 | 0.01903 | 1.2e-10 |
| triangles 32x32 | 446 | 0.0027 | 0.00214 | 1.5e-10 |
| triangles 64x64 | 1415 | 0.0039 | 0.00388 | 1.0e-10 |
| perturbed 32x32 | 208 | 0.0039 | 0.00512 | 2.0e-10 |
| perturbed_tri 32x32 | 446 | 0.0031 | 0.00260 | 1.0e-10 |

Note: Ghia's own tabulated values carry discretisation error (129x129 grid), so errors below ~0.3 % mostly measure that, not this solver.

v-velocity (Re=100, 32x32, 8 cross-checked points): rel. L2 = 0.0276, RMSE = 0.00349

## Grid convergence (u_min on x=0.5, Re=100, SIMPLEC + linear upwind)

| grid | u_min |
|---|---|
| 16x16 | -0.201187 |
| 32x32 | -0.210738 |
| 64x64 | -0.213238 |

Observed order p = 1.93; Richardson-extrapolated u_min = -0.21413; GCI(fine) = 0.52 %

## C++ engine (same algorithm; Ghia's own 129x129 grid, Re=100 and 1000, SIMPLEC + linear upwind)

| case | iterations | rel. L2 error (u) | RMSE (u) | max abs (u) | solver time |
|---|---|---|---|---|---|
| cavity Re=100 128x128 cartesian linear_upwind/simplec [cpp] | 1610 | 0.0049 | 0.00224 | 0.00496 | 30 s (1 core) |
| cavity Re=1000 128x128 cartesian linear_upwind/simplec [cpp] | 1496 | 0.0078 | 0.00319 | 0.00594 | 33 s (1 core) |

## Analytical cases

| case | iterations | rel. L2 error (u) | max abs error | extra |
|---|---|---|---|---|
| poiseuille Re=10.0 80x24 cartesian [cpp] (profile at x=0.8L) | 109 | 2.86e-03 | 5.19e-03 | dp/dx rel. error 3.46e-03 |
| poiseuille Re=10.0 60x16 triangles [cpp] (profile at x=0.8L) | 143 | 5.83e-03 | 9.81e-03 | dp/dx rel. error 3.95e-03 |
| poiseuille Re=10.0 60x16 perturbed [cpp] (profile at x=0.8L) | 99 | 7.60e-03 | 1.43e-02 | dp/dx rel. error 8.93e-03 |
| poiseuille Re=10.0 60x16 perturbed_tri [cpp] (profile at x=0.8L) | 204 | 5.94e-03 | 1.07e-02 | dp/dx rel. error 4.29e-03 |
| couette 20x20 | 757 | 5.54e-08 | 4.51e-08 | max|v|=1.4e-10, max|p|=3.8e-10 |
