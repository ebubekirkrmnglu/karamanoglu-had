"""2-D incompressible laminar finite-volume solver (collocated, unstructured, SIMPLE / SIMPLEC).

Equations (steady, constant rho and mu, per unit depth):
    div(rho u) = 0
    div(rho u u) = -grad p + div(mu grad u)

Discretisation
    * cell-centred FVM on arbitrary 2-D polygons (triangles / quads), face-based assembly
    * convection: first-order upwind implicit, optional deferred-correction
      second-order ``linear_upwind`` or ``central`` (Green-Gauss gradients)
    * diffusion: over-relaxed orthogonal part implicit + explicit non-orthogonal correction
    * pressure-velocity coupling: SIMPLE (alpha_p ~ 0.3) or SIMPLEC (alpha_p ~ 0.9..1)
    * Rhie-Chow momentum interpolation with the Majumdar under-relaxation correction
      (steady solution independent of alpha_u); the pressure term is written as
      D*Gamma*((p_N - p_P) - d.grad(p)_f), which stays consistent on non-orthogonal meshes;
      D is always V/aP here (also for SIMPLEC, whose V/(aP - sum|anb|) is used only in the pressure correction),
      so the converged solution does not depend on the coupling variant or on alpha_u
Boundary types: wall (fixed/moving), velocity inlet, pressure outlet, symmetry/slip wall.

Residuals reported (unitless):
    x/y-velocity : sum|b - A u| / (sum|aP| * U_ref)       U_ref = max boundary speed
    continuity   : sum|cell mass imbalance| scaled by the max of the first 5 iterations (Fluent style)

References: Ferziger & Peric, *Computational Methods for Fluid Dynamics*, ch. 8; Moukalled, Mangani &
Darwish, *The Finite Volume Method in CFD*, ch. 15; Majumdar (1988) for the Rhie-Chow variant.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Iterator

import numpy as np
import scipy.sparse as sp

from ..core.errors import CFDError
from ..mesh.geometry import compute_geometry
from ..mesh.model import Mesh
from ..mesh.topology import assign_face_patches, build_topology
from .linsolve import LinearSolver

WALL, INLET, OUTLET, SYMMETRY, FARFIELD = 0, 1, 2, 3, 4
SUPPORTED_BC = {"wall_noslip": WALL, "wall_moving": WALL, "velocity_inlet": INLET, "pressure_outlet": OUTLET,
                "symmetry": SYMMETRY, "wall_slip": SYMMETRY, "farfield": FARFIELD}


def farfield_velocity(par: dict, dim: int = 2) -> np.ndarray:
    """u_inf of an incompressible farfield BC: magnitude 'velocity_magnitude', direction 'aoa' [rad] in the x-y plane."""
    if "velocity_magnitude" not in par:
        raise SolverSetupError("farfield: velocity_magnitude missing.")
    a = float(par.get("aoa", 0.0))
    v = float(par["velocity_magnitude"]) * np.array([np.cos(a), np.sin(a), 0.0])
    return v[:dim]


class SolverSetupError(CFDError):
    """The case cannot be run with this solver (unsupported BC, 3-D mesh, missing BC ...)."""


@dataclass
class IncompressibleSettings:
    coupling: str = "simple"            # simple | simplec
    convection: str = "upwind"          # upwind | linear_upwind | limited_linear_upwind | central
    alpha_u: float = 0.7
    alpha_p: float = 0.3
    max_iterations: int = 2000
    residual_targets: dict = field(default_factory=dict)   # name -> target (default 1e-6)
    linear_tol: float = 1e-8

    def validate(self) -> None:
        if self.coupling not in ("simple", "simplec"):
            raise SolverSetupError(f"Unknown pressure-velocity coupling '{self.coupling}'")
        if self.convection not in ("upwind", "linear_upwind", "limited_linear_upwind", "central"):
            raise SolverSetupError(f"Unknown convection scheme '{self.convection}'")
        if not (0 < self.alpha_u <= 1 and 0 < self.alpha_p <= 1):
            raise SolverSetupError("Relaxation factors must be in (0, 1]")


class IncompressibleSolver:
    """Steady laminar solver. Use :meth:`iterate` (generator) or :meth:`run`."""

    def __init__(self, mesh: Mesh, bcs: dict, rho: float, mu: float, settings: IncompressibleSettings | None = None,
                 p_operating: float = 101325.0, initial: dict | None = None):
        if mesh.dim != 2:
            raise SolverSetupError("This solver supports 2-D meshes only (3-D planned).")
        if rho <= 0 or mu <= 0:
            raise SolverSetupError("rho and mu must be positive")
        self.mesh, self.rho, self.mu = mesh, float(rho), float(mu)
        self.s = settings or IncompressibleSettings()
        self.s.validate()
        self.p_operating = p_operating
        self._setup_geometry()
        self._setup_bcs(bcs)
        C = self.C
        init = initial or {}
        self.u = np.tile(np.array(init.get("velocity", (0.0, 0.0)), float), (C, 1))
        self.p = np.full(C, float(init.get("pressure", 0.0)))
        self.F = np.zeros(self.nF)
        self._init_flux()
        self.iteration = 0
        self.history: list[dict] = []
        self._cont_scale: list[float] = []

    # ------------------------------------------------------------------ setup
    def _setup_geometry(self):
        m = self.mesh
        topo = build_topology(m)
        geo = compute_geometry(m, topo)
        self.topo, self.geo = topo, geo
        self.C, self.nF = topo.n_cells, topo.n_faces
        self.own, self.nei = topo.owner, topo.neighbour
        self.ii = np.nonzero(self.nei >= 0)[0]
        self.bi = np.nonzero(self.nei < 0)[0]
        self.o_i, self.n_i, self.o_b = self.own[self.ii], self.nei[self.ii], self.own[self.bi]
        cc, fc = geo.cell_centers[:, :2], geo.face_centers[:, :2]
        S = geo.face_sf[:, :2]
        self.cc, self.fc, self.S, self.V = cc, fc, S, geo.cell_volumes
        d = np.zeros_like(S)
        d[self.ii] = cc[self.n_i] - cc[self.o_i]
        d[self.bi] = fc[self.bi] - cc[self.o_b]
        sd = np.einsum("ij,ij->i", S, d)
        if (sd <= 0).any():
            raise SolverSetupError("Mesh has faces with Sf.d <= 0 (extremely non-orthogonal or inverted cells); run the mesh quality check.")
        self.d = d
        self.gam = np.einsum("ij,ij->i", S, S) / sd                  # |S|^2/(S.d)
        self.T = S - self.gam[:, None] * d                            # non-orthogonal part
        # interpolation point = intersection of the line (owner centre -> neighbour centre) with the face plane
        di = d[self.ii]
        t = np.einsum("ij,ij->i", S[self.ii], fc[self.ii] - cc[self.o_i]) / np.einsum("ij,ij->i", S[self.ii], di)
        self.w = np.clip(1.0 - t, 0.0, 1.0)                                    # weight of the owner cell
        self.sv = fc[self.ii] - (cc[self.o_i] + t[:, None] * di)              # face centre - interpolation point (skewness vector)
        self.Si, self.Sb = S[self.ii], S[self.bi]
        self.nb = len(self.bi)
        self.rb = fc[self.bi] - cc[self.o_b]                          # centre -> boundary-face vectors
        self.n_out = self.Sb / np.linalg.norm(self.Sb, axis=1, keepdims=True)

    def _setup_bcs(self, bcs: dict):
        m = self.mesh
        fp = assign_face_patches(m, self.topo)
        fpb = fp[self.bi]
        if (fpb < 0).any():
            raise SolverSetupError(f"{int((fpb < 0).sum())} boundary faces belong to no patch.")
        kind = np.zeros(self.nb, int)
        ub = np.zeros((self.nb, 2))
        pb = np.zeros(self.nb)
        self.patch_faces: dict[str, np.ndarray] = {}
        self.patch_kind: dict[str, int] = {}
        for pi, patch in enumerate(m.patches):
            sel = np.nonzero(fpb == pi)[0]
            if sel.size == 0:
                continue
            bc = bcs.get(patch.name)
            if bc is None:
                raise SolverSetupError(f"Patch '{patch.name}' has no boundary condition.")
            t, par = bc["type"], bc.get("params", {})
            if t not in SUPPORTED_BC:
                raise SolverSetupError(f"Patch '{patch.name}': BC '{t}' is not supported by the incompressible 2-D solver "
                                       f"(supported: {sorted(SUPPORTED_BC)}).")
            kind[sel] = SUPPORTED_BC[t]
            self.patch_faces[patch.name], self.patch_kind[patch.name] = sel, SUPPORTED_BC[t]
            if t == "farfield":            # fixed per-face classification by the sign of u_inf . n (same rule as the C++ core)
                uinf = farfield_velocity(par, 2)
                inflow = (self.Sb[sel] @ uinf) < 0
                kind[sel] = np.where(inflow, INLET, OUTLET)
                ub[sel[inflow]] = uinf
                pb[sel[~inflow]] = par.get("static_pressure_abs", self.p_operating) - self.p_operating
                continue
            if t == "wall_moving":
                ub[sel] = (par.get("wall_velocity_x", 0.0), par.get("wall_velocity_y", 0.0))
            elif t == "velocity_inlet":
                mag = par.get("velocity_magnitude")
                if mag is None:
                    raise SolverSetupError(f"Patch '{patch.name}': velocity_magnitude missing.")
                if "direction_x" in par or "direction_y" in par:
                    dv = np.array([par.get("direction_x", 0.0), par.get("direction_y", 0.0)], float)
                    if np.linalg.norm(dv) == 0:
                        raise SolverSetupError(f"Patch '{patch.name}': zero inlet direction.")
                    ub[sel] = mag * dv / np.linalg.norm(dv)
                else:
                    ub[sel] = -mag * self.n_out[sel]                  # normal to the boundary, into the domain
            elif t == "pressure_outlet":
                pabs = par.get("static_pressure_abs", self.p_operating)
                pb[sel] = pabs - self.p_operating                       # solver works with gauge pressure
        self.kind, self.ub, self.pb_fixed = kind, ub, pb
        self.has_outlet = bool((kind == OUTLET).any())
        self.u_ref = max(float(np.linalg.norm(ub, axis=1).max()) if self.nb else 0.0, 1e-30)
        if self.u_ref <= 1e-30:
            raise SolverSetupError("All boundary velocities are zero: nothing drives the flow.")
        self.ub_cur = ub.copy()                                          # current boundary velocities

    def _init_flux(self):
        # outlet faces carry the flux of the initial field (zero-gradient velocity); v0.4 started them at 0, which made
        # the first pressure correction inject a huge mass imbalance into the outlet cells (divergence at high Re)
        self.F[self.bi] = np.where(self.kind == INLET, self.rho * np.einsum("ij,ij->i", self.ub, self.Sb),
                                   np.where(self.kind == OUTLET, self.rho * np.einsum("ij,ij->i", self.u[self.o_b], self.Sb), 0.0))
        ui = self.w[:, None] * self.u[self.o_i] + (1 - self.w[:, None]) * self.u[self.n_i]
        self.F[self.ii] = self.rho * np.einsum("ij,ij->i", ui, self.Si)

    # --------------------------------------------------------------- operators
    def _grad_raw(self, phi, phib, g0=None):
        pf = self.w * phi[self.o_i] + (1 - self.w) * phi[self.n_i]
        if g0 is not None:                                                    # skewness correction with a previous gradient
            pf = pf + 0.5 * np.einsum("ij,ij->i", g0[self.o_i] + g0[self.n_i], self.sv)
        C = self.C
        g = np.empty((C, 2))
        for k in range(2):
            g[:, k] = (np.bincount(self.o_i, pf * self.Si[:, k], C) - np.bincount(self.n_i, pf * self.Si[:, k], C)
                       + np.bincount(self.o_b, phib * self.Sb[:, k], C))
        return g / self.V[:, None]

    def _venkat(self, phi: np.ndarray, phib: np.ndarray, g: np.ndarray, K: float = 0.05) -> np.ndarray:
        """Venkatakrishnan cell limiter (same definition as the C++ core, see venkat_limiter in incompressible.hpp)."""
        C = self.C
        pmin, pmax = phi.copy(), phi.copy()
        for a, b in ((self.o_i, phi[self.n_i]), (self.n_i, phi[self.o_i]), (self.o_b, phib)):
            np.minimum.at(pmin, a, b)
            np.maximum.at(pmax, a, b)
        rng = max(float(phi.max() - phi.min()), 1e-300)
        e2 = np.full(C, (K * rng) ** 2)
        psi = np.ones(C)
        cells = np.concatenate([self.o_i, self.n_i, self.o_b])
        faces = np.concatenate([self.ii, self.ii, self.bi])
        r = self.fc[faces] - self.cc[cells]
        dm = np.einsum("ij,ij->i", g[cells], r)
        dp = np.where(dm > 0, pmax[cells] - phi[cells], pmin[cells] - phi[cells])
        e = e2[cells]
        num = (dp * dp + e) * dm + 2 * dm * dm * dp
        den = dm * (dp * dp + 2 * dm * dm + dm * dp + e)
        ok = np.abs(dm) >= 1e-300
        val = np.where(ok & (den != 0), num / np.where(den != 0, den, 1.0), 1.0)
        np.minimum.at(psi, cells, val)
        return np.clip(psi, 0.0, 1.0)

    def _grad(self, phi: np.ndarray, phib: np.ndarray) -> np.ndarray:
        """Green-Gauss cell gradient of a scalar (two passes: the second applies the skewness correction)."""
        g = self._grad_raw(phi, phib)
        return self._grad_raw(phi, phib, g)

    def _grad_p(self) -> np.ndarray:
        p = self.p
        pb = np.where(self.kind == OUTLET, self.pb_fixed, p[self.o_b])
        g = self._grad(p, pb)
        pb = np.where(self.kind == OUTLET, self.pb_fixed, p[self.o_b] + np.einsum("ij,ij->i", g[self.o_b], self.rb))
        return self._grad(p, pb)

    def _update_ub(self):
        """Boundary velocity values that depend on the interior solution (outlet: zero gradient; symmetry: tangential)."""
        ub = self.ub.copy()
        uP = self.u[self.o_b]
        out = self.kind == OUTLET
        ub[out] = uP[out]
        sym = self.kind == SYMMETRY
        un = np.einsum("ij,ij->i", uP, self.n_out)
        ub[sym] = (uP - un[:, None] * self.n_out)[sym]
        self.ub_cur = ub

    # --------------------------------------------------------------- iteration
    def iterate(self) -> Iterator[dict]:
        """Generator: performs SIMPLE iterations, yields a dict per iteration."""
        s, C, rho, mu = self.s, self.C, self.rho, self.mu
        t0 = time.time()
        targets = {"continuity": 1e-6, "x-velocity": 1e-6, "y-velocity": 1e-6}
        targets.update(s.residual_targets)
        self._update_ub()
        while self.iteration < s.max_iterations:
            self.iteration += 1
            u_old = self.u.copy()
            gp = self._grad_p()
            # velocity gradients for deferred corrections
            gU = [self._grad(self.u[:, k], self.ub_cur[:, k]) for k in range(2)]

            # ------------------------------------------------ momentum assembly
            Fi, Fb = self.F[self.ii], self.F[self.bi]
            cpos, cneg = np.maximum(Fi, 0.0), np.maximum(-Fi, 0.0)
            Di = mu * self.gam[self.ii]
            diag = np.bincount(self.o_i, cpos + Di, C) + np.bincount(self.n_i, cneg + Di, C)
            rows = np.concatenate([self.o_i, self.n_i])
            cols = np.concatenate([self.n_i, self.o_i])
            vals = np.concatenate([-(cneg + Di), -(cpos + Di)])
            rhs = -gp * self.V[:, None]
            Ti = self.T[self.ii]
            for k in range(2):
                phi = self.u[:, k]
                gfk = self.w[:, None] * gU[k][self.o_i] + (1 - self.w[:, None]) * gU[k][self.n_i]
                # explicit non-orthogonal diffusion correction
                nonorth = mu * np.einsum("ij,ij->i", gfk, Ti)
                rhs[:, k] += np.bincount(self.o_i, nonorth, C) - np.bincount(self.n_i, nonorth, C)
                # deferred high-order convection correction
                if s.convection != "upwind":
                    up = Fi >= 0
                    U = np.where(up, self.o_i, self.n_i)
                    phi_ud = phi[U]
                    if s.convection in ("linear_upwind", "limited_linear_upwind"):
                        rv = self.fc[self.ii] - self.cc[U]
                        gU_up = np.where(up, gU[k][self.o_i][:, 0], gU[k][self.n_i][:, 0]) * rv[:, 0] + \
                                np.where(up, gU[k][self.o_i][:, 1], gU[k][self.n_i][:, 1]) * rv[:, 1]
                        corr = gU_up
                        if s.convection == "limited_linear_upwind":
                            corr = corr * self._venkat(phi, self.ub_cur[:, k], gU[k])[U]
                    else:   # central (linear interpolation to the face centre, skewness-corrected)
                        corr = (self.w * phi[self.o_i] + (1 - self.w) * phi[self.n_i]
                                + 0.5 * np.einsum("ij,ij->i", gU[k][self.o_i] + gU[k][self.n_i], self.sv) - phi_ud)
                    rhs[:, k] += -np.bincount(self.o_i, Fi * corr, C) + np.bincount(self.n_i, Fi * corr, C)
            # boundaries
            kb = self.kind
            dir_ = (kb == WALL) | (kb == INLET) | (kb == SYMMETRY)
            Db = mu * self.gam[self.bi]
            diag += np.bincount(self.o_b[dir_], Db[dir_], C)
            sym_b = kb == SYMMETRY
            asym = np.bincount(self.o_b[sym_b], Db[sym_b], C)           # implicit part cancels the explicit term: keep it out of D
            for k in range(2):
                rhs[:, k] += np.bincount(self.o_b[dir_], (Db * self.ub_cur[:, k])[dir_], C)
                rhs[:, k] -= np.bincount(self.o_b, Fb * np.where(kb == INLET, self.ub_cur[:, k], 0.0), C)
            out = kb == OUTLET
            if out.any():
                diag += np.bincount(self.o_b[out], np.maximum(Fb, 0.0)[out], C)
                for k in range(2):
                    rhs[:, k] -= np.bincount(self.o_b[out], (np.minimum(Fb, 0.0) * self.u[self.o_b, k])[out], C)
            # under-relaxation
            a0 = diag.copy()
            diag = a0 / s.alpha_u
            rhs += ((1 - s.alpha_u) / s.alpha_u) * a0[:, None] * self.u
            A = sp.coo_matrix((vals, (rows, cols)), shape=(C, C)).tocsr() + sp.diags(diag)
            # residuals (before solving)
            res_vec = rhs - np.column_stack([A @ self.u[:, 0], A @ self.u[:, 1]])
            denom = float(np.abs(diag).sum()) * self.u_ref
            R = {"x-velocity": float(np.abs(res_vec[:, 0]).sum() / denom), "y-velocity": float(np.abs(res_vec[:, 1]).sum() / denom)}
            if not np.isfinite(R["x-velocity"]):
                raise CFDError("Divergence detected (non-finite residual). Reduce relaxation factors or use first-order upwind.")
            # solve momentum
            ls = LinearSolver(A, tol=s.linear_tol)
            self.u = ls.solve(rhs, self.u)
            self._update_ub()

            # ------------------------------------------------ pressure correction
            if s.coupling == "simplec":
                rs = np.asarray(A.sum(axis=1)).ravel() - asym / s.alpha_u    # aP - sum|anb| (without the symmetry-face part)
                Dc = self.V / np.maximum(rs, 1e-300)
            else:
                Dc = self.V / (diag - asym / s.alpha_u)
            Dr = self.V / (diag - asym / s.alpha_u)                 # Rhie-Chow coefficient: always V/aP (independent of the coupling variant)
            Dbar_rc = self.w * Dr[self.o_i] + (1 - self.w) * Dr[self.n_i]
            Dbar = self.w * Dc[self.o_i] + (1 - self.w) * Dc[self.n_i]   # pressure-correction coefficient (SIMPLE: V/aP, SIMPLEC: V/(aP-sum|anb|))
            gpf = self.w[:, None] * gp[self.o_i] + (1 - self.w[:, None]) * gp[self.n_i]
            w2 = self.w[:, None]
            skew = np.column_stack([0.5 * np.einsum("ij,ij->i", gU[k][self.o_i] + gU[k][self.n_i], self.sv) for k in range(2)])
            uf = w2 * self.u[self.o_i] + (1 - w2) * self.u[self.n_i] + skew
            uf_old = w2 * u_old[self.o_i] + (1 - w2) * u_old[self.n_i] + skew
            pp = self.p
            Fs = self.F.copy()
            Fs[self.ii] = (rho * np.einsum("ij,ij->i", uf, self.Si)
                           - rho * Dbar_rc * self.gam[self.ii] * ((pp[self.n_i] - pp[self.o_i]) - np.einsum("ij,ij->i", gpf, self.d[self.ii]))
                           + (1 - s.alpha_u) * (self.F[self.ii] - rho * np.einsum("ij,ij->i", uf_old, self.Si)))
            uPb = self.u[self.o_b]
            Fs[self.bi] = np.where(kb == INLET, rho * np.einsum("ij,ij->i", self.ub, self.Sb),
                                   np.where(kb == OUTLET, rho * np.einsum("ij,ij->i", uPb, self.Sb), 0.0))
            imb = np.bincount(self.own, Fs, C) - np.bincount(self.n_i, Fs[self.ii], C)
            cont = float(np.abs(imb).sum())
            self._cont_scale.append(cont)
            scale = max(self._cont_scale[:5]) if max(self._cont_scale[:5]) > 0 else 1.0
            R["continuity"] = cont / scale if scale > 0 else 0.0
            if not np.isfinite(R["continuity"]) or max(R.values()) > 1e8:
                raise CFDError("Divergence detected (residuals are non-finite or exploding). Reduce relaxation factors, use upwind, "
                               "or check boundary conditions / Reynolds number (steady laminar flow does not exist at high Re).")

            cf = rho * Dbar * self.gam[self.ii]
            Pd = np.bincount(self.o_i, cf, C) + np.bincount(self.n_i, cf, C)
            if out.any():
                Pd += np.bincount(self.o_b[out], (rho * Dc[self.o_b] * self.gam[self.bi])[out], C)
            Pm = sp.coo_matrix((-np.concatenate([cf, cf]), (rows, cols)), shape=(C, C)).tocsr() + sp.diags(Pd)
            bp = -imb
            if not self.has_outlet:                                    # pure Neumann: pin one cell
                Pm = Pm.tolil()
                Pm[0, :] = 0
                Pm[:, 0] = 0
                Pm[0, 0] = 1.0
                Pm = Pm.tocsr()
                bp[0] = 0.0
            pc = LinearSolver(Pm, symmetric=True, tol=s.linear_tol).solve(bp)
            # corrections
            Fnew = Fs.copy()
            Fnew[self.ii] -= cf * (pc[self.n_i] - pc[self.o_i])
            if out.any():
                bo = self.bi[out]
                Fnew[bo] += (rho * Dc[self.o_b] * self.gam[self.bi])[out] * pc[self.o_b][out]
            pcb = np.where(out, 0.0, pc[self.o_b])
            gpc = self._grad(pc, pcb)
            self.u = self.u - Dc[:, None] * gpc
            self.p = self.p + s.alpha_p * pc
            self.F = Fnew
            self._update_ub()

            flows = {n: float(self.F[self.bi[idx]].sum()) for n, idx in self.patch_faces.items()}
            through = sum(abs(v) for v in flows.values()) / 2.0
            rec = dict(iteration=self.iteration, residuals=R, elapsed=time.time() - t0, flows=flows,
                       mass_imbalance=float(np.abs(np.bincount(self.own, self.F, C) - np.bincount(self.n_i, self.F[self.ii], C)).sum()),
                       converged=all(R[n] <= targets.get(n, 1e-6) for n in R))
            self.history.append(rec)
            yield rec
            if rec["converged"]:
                return

    def run(self, callback=None) -> dict:
        last = None
        for rec in self.iterate():
            last = rec
            if callback and callback(rec) is False:
                break
        return last or {}

    # ------------------------------------------------------------------ results
    def fields(self) -> dict:
        """Cell-centred solution (pressure gauge, shifted to zero mean when no outlet fixes the level)."""
        p = self.p.copy()
        if not self.has_outlet:
            p -= float((p * self.V).sum() / self.V.sum())
        return {"u": self.u[:, 0].copy(), "v": self.u[:, 1].copy(), "p": p, "speed": np.linalg.norm(self.u, axis=1),
                "cell_centers": self.geo.cell_centers.copy()}

    def boundary_data(self) -> dict:
        """Face-centre coordinates and velocity values at the boundary (for line sampling up to the wall)."""
        return {"points": self.fc[self.bi].copy(), "u": self.ub_cur[:, 0].copy(), "v": self.ub_cur[:, 1].copy()}


def save_restart(solver: "IncompressibleSolver", path: str) -> None:
    np.savez(path, u=solver.u, p=solver.p, F=solver.F, iteration=solver.iteration, n_cells=solver.C, n_faces=solver.nF)


def load_restart(solver: "IncompressibleSolver", path: str) -> None:
    d = np.load(path)
    if int(d["n_cells"]) != solver.C or int(d["n_faces"]) != solver.nF:
        raise SolverSetupError("Restart file does not match this mesh (different cell/face count).")
    solver.u, solver.p, solver.F = d["u"].copy(), d["p"].copy(), d["F"].copy()
    solver.iteration = int(d["iteration"])
