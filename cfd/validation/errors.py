"""Error measures used by the benchmarks."""
from __future__ import annotations

import numpy as np


def error_measures(computed, reference) -> dict:
    c, r = np.asarray(computed, float), np.asarray(reference, float)
    d = c - r
    rng = float(r.max() - r.min()) or 1.0
    return {
        "rmse": float(np.sqrt(np.mean(d**2))),
        "max_abs": float(np.abs(d).max()),
        "relative_l2": float(np.linalg.norm(d) / max(np.linalg.norm(r), 1e-300)),
        "normalized_rmse": float(np.sqrt(np.mean(d**2)) / rng),
    }


def observed_order(e_coarse: float, e_fine: float, refinement_ratio: float = 2.0) -> float:
    """p = ln(e_c/e_f)/ln(r) from two grids."""
    return float(np.log(e_coarse / e_fine) / np.log(refinement_ratio))


def richardson_gci(f1: float, f2: float, f3: float, r: float = 2.0, fs: float = 1.25) -> dict:
    """Grid Convergence Index (Roache) for three grids: f1 finest, f2 medium, f3 coarsest, constant ratio r.

    Returns observed order p, extrapolated value, GCI_fine [fraction]. Valid only for monotone convergence.
    """
    e21, e32 = f2 - f1, f3 - f2
    if e21 == 0 or e32 == 0 or e32 / e21 <= 0:
        return {"valid": False, "reason": "non-monotone or zero differences"}
    p = float(np.log(abs(e32 / e21)) / np.log(r))
    f_ext = f1 + (f1 - f2) / (r**p - 1.0)
    gci = fs * abs((f2 - f1) / f1) / (r**p - 1.0) if f1 != 0 else float("nan")
    return {"valid": True, "p": p, "f_extrapolated": float(f_ext), "gci_fine": float(gci)}
