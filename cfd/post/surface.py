"""Wall-surface post-processing: Cp, Cf, y+, and force/moment integration (pressure and viscous parts separately).

Input: ``surface.csv`` written by the C++ core (one row per no-slip wall face):
    patch, force, x, y, z, Sx, Sy, Sz, p_gauge, tau_x, tau_y, tau_z, dn, yplus
    S      = face area vector pointing out of the fluid (into the body)  [m2]  (2-D: per 1 m depth)
    p_gauge= wall pressure (cell value + gradient extrapolation)          [Pa]
    tau    = wall shear stress acting on the body, mu (u_P - u_w)_t / dn  [Pa]
    dn     = wall-normal distance of the first cell centre                 [m]
    yplus  = rho u_tau dn / mu, u_tau = sqrt(|tau|/rho)  (from the SOLVED wall shear, not from a correlation)
Definitions (written into every report):
    q   = 0.5 rho_ref U_ref^2
    Cp  = (p - p_inf) / q
    Cf  = tau . e_drag / q     (signed: negative where the wall flow runs against the freestream, i.e. separation)
    F   = sum(p S) + sum(tau |S|);  CL = F.e_lift/(q A), CD = F.e_drag/(q A)
    CM  = sum((x - x_ref) x dF) . e_axis / (q A L)   (e_axis = -z: positive nose-up in 2-D)
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Surface:
    patch: np.ndarray        # patch index per face
    force: np.ndarray        # bool: used for coefficients
    x: np.ndarray            # (n,3) face centres
    S: np.ndarray            # (n,3) area vectors
    p: np.ndarray            # gauge pressure
    tau: np.ndarray          # (n,3)
    dn: np.ndarray
    yplus: np.ndarray
    patch_names: list = field(default_factory=list)

    def __len__(self):
        return len(self.p)

    def select(self, mask) -> "Surface":
        return Surface(self.patch[mask], self.force[mask], self.x[mask], self.S[mask], self.p[mask], self.tau[mask], self.dn[mask],
                       self.yplus[mask], self.patch_names)


def read_surface(path: str, patch_names: list | None = None) -> Surface:
    with open(path, "r", encoding="utf-8") as f:
        f.readline()
        body = f.read().strip()
    a = np.loadtxt(body.splitlines(), delimiter=",", ndmin=2) if body else np.zeros((0, 14))
    return Surface(a[:, 0].astype(int), a[:, 1] > 0.5, a[:, 2:5], a[:, 5:8], a[:, 8], a[:, 9:12], a[:, 12], a[:, 13], list(patch_names or []))


def integrate(surf: Surface, ref: dict, dirs: dict, mask=None) -> dict:
    """Force and moment coefficients. ref: rho, U, L, A, moment_point; dirs: lift_dir, drag_dir, moment_axis."""
    s = surf if mask is None else surf.select(mask)
    q = 0.5 * ref["rho"] * ref["U"] ** 2
    qa = q * ref["A"]
    area = np.linalg.norm(s.S, axis=1)
    Fp = (s.p[:, None] * s.S).sum(0) if len(s) else np.zeros(3)
    Fv = (s.tau * area[:, None]).sum(0) if len(s) else np.zeros(3)
    dF = s.p[:, None] * s.S + s.tau * area[:, None]
    r = s.x - np.asarray(list(ref.get("moment_point", (0, 0, 0))) + [0.0] * 3)[:3]
    Mo = float((np.cross(r, dF) @ np.asarray(dirs["moment_axis"], float)).sum()) if len(s) else 0.0
    el, ed = np.asarray(dirs["lift_dir"], float), np.asarray(dirs["drag_dir"], float)
    out = {"CL_p": Fp @ el / qa, "CL_v": Fv @ el / qa, "CD_p": Fp @ ed / qa, "CD_v": Fv @ ed / qa, "CM": Mo / (qa * ref["L"]),
           "F_pressure": Fp.tolist(), "F_viscous": Fv.tolist(), "q": q, "n_faces": int(len(s))}
    out["CL"], out["CD"] = out["CL_p"] + out["CL_v"], out["CD_p"] + out["CD_v"]
    out = {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in out.items()}
    return out


def distributions(surf: Surface, ref: dict, dirs: dict, leading_edge=None, chord_dir=None, p_inf_gauge: float = 0.0, mask=None) -> dict:
    """Cp, Cf, y+ along the surface. x/c is measured from ``leading_edge`` along ``chord_dir`` divided by L_ref
    (defaults: min-x point, freestream direction)."""
    s = surf if mask is None else surf.select(mask)
    q = 0.5 * ref["rho"] * ref["U"] ** 2
    ed = np.asarray(dirs["drag_dir"], float)
    cd = np.asarray(chord_dir if chord_dir is not None else (1.0, 0.0, 0.0), float)
    cd = cd / np.linalg.norm(cd)
    le = np.asarray(leading_edge if leading_edge is not None else (s.x[np.argmin(s.x[:, 0])] if len(s) else np.zeros(3)), float)
    xc = (s.x - le) @ cd / ref["L"]
    nrm = s.S / np.maximum(np.linalg.norm(s.S, axis=1, keepdims=True), 1e-300)
    # upper / lower side (2-D): outward fluid normal (-n) pointing to +lift side
    el = np.asarray(dirs["lift_dir"], float)
    upper = (-nrm) @ el > 0
    return {"x_c": xc, "Cp": (s.p - p_inf_gauge) / q, "Cf": s.tau @ ed / q, "yplus": s.yplus, "upper": upper, "patch": s.patch,
            "x": s.x}


def yplus_summary(surf: Surface, mask=None) -> dict:
    s = surf if mask is None else surf.select(mask)
    if not len(s):
        return {"min": float("nan"), "mean": float("nan"), "max": float("nan"), "frac_gt_1": float("nan"), "frac_gt_5": float("nan")}
    y = s.yplus
    w = np.linalg.norm(s.S, axis=1)
    return {"min": float(y.min()), "mean": float((y * w).sum() / w.sum()), "max": float(y.max()), "frac_gt_1": float((w * (y > 1)).sum() / w.sum()),
            "frac_gt_5": float((w * (y > 5)).sum() / w.sum())}


def yplus_advice(summary: dict, model: str) -> str | None:
    """Warning when the first-cell height does not suit the wall treatment. This platform's SA is a low-Re (wall-resolved)
    implementation: no wall functions, so y+ ~ 1 is required for accurate Cf / drag."""
    if model != "spalart_allmaras" or not np.isfinite(summary.get("max", np.nan)):
        return None
    if summary["max"] > 5 or summary["frac_gt_1"] > 0.25:
        return (f"y+ uyarısı: maks {summary['max']:.3g}, ortalama {summary['mean']:.3g}; yüzeyin %{100 * summary['frac_gt_1']:.0f}'inde y+ > 1. "
                "Bu platformdaki Spalart-Allmaras duvar fonksiyonu KULLANMAZ (low-Re, duvar çözünürlüklü): Cf ve sürtünme direnci için "
                "y+ ≈ 1 (en fazla birkaç) olmalıdır. İlk hücre yüksekliğini azaltın.")
    return None


def write_surface_csv(path: str, dist: dict) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["x", "y", "z", "x_c", "side", "Cp", "Cf", "yplus"])
        for i in range(len(dist["Cp"])):
            x = dist["x"][i]
            w.writerow([f"{x[0]:.10g}", f"{x[1]:.10g}", f"{x[2]:.10g}", f"{dist['x_c'][i]:.8g}", "upper" if dist["upper"][i] else "lower",
                        f"{dist['Cp'][i]:.8g}", f"{dist['Cf'][i]:.8g}", f"{dist['yplus'][i]:.6g}"])
