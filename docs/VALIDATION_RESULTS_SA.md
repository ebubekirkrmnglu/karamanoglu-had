# Spalart-Allmaras validation results (auto-generated)

Generated: 2026-11-29 05:20:52 by `python -m cfd.validation.run_all --sa`

## NASA TMR zero-pressure-gradient flat plate (Re = 5e6 per unit length, plate length 2)

Reference: NASA TMR, CFL3D 545x385 (M=0.2, Re=5e6/m): Cf(x=0.97) = 0.0027056, CD = 0.0028599 (L_ref = 2).
Acceptance (fixed before the runs): error decreases with refinement; < 2 % on the 80x60 grid.

| grid | cells | iterations | Cf(0.97) | error | CD | error | y+ max |
|---|---|---|---|---|---|---|---|
| 40x30 | 1200 | 8000 | 0.002768 | +2.30 % | 0.002919 | +2.06 % | 1.19 |
| 80x60 | 4800 | 1792 | 0.002730 | +0.91 % | 0.002884 | +0.84 % | 0.60 |
| 160x120 | 19200 | 4718 | 0.002728 | +0.82 % | 0.002882 | +0.79 % | 0.30 |

## NACA 0012, Re = 6e6, C-grid (farfield 100 c), SIMPLE 0.7/0.3 + limited linear upwind

Reference (NASA TMR NACA 0012 numerical analysis (M=0.15, Re=6e6), finest grids): alpha = 10 deg CL = 1.091, CD = 0.012272 (compressible, M = 0.15; Prandtl-Glauert incompressible estimate CL = 1.0787). alpha = 0: CD reference not quoted here (see docs/VALIDATION.md).

| case | iterations | CL | CD | CD_p | CD_v | CM(c/4) | CL drift (last 500 it.) | y+ max |
|---|---|---|---|---|---|---|---|---|
| NACA 0012 SA alpha=0 33792 cells | 3500 | -0.0000 | 0.00876 | 0.00189 | 0.00686 | 0.0000 | 2.0e-09 | 0.32 |
| NACA 0012 SA alpha=10 33792 cells | 3500 | 1.0787 | 0.01354 | 0.00746 | 0.00608 | 0.0034 | 4.5e-05 | 0.80 |
