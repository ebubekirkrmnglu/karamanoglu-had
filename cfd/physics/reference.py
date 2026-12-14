"""Reference values for Reynolds number, force coefficients and surface plots, derived from the mesh and the BCs.

Why this module exists (v0.4 bug): the pre-run Reynolds check took the bounding box of every patch whose BC
type *started with* "wall" - including ``wall_slip`` boundaries that users put on the top/bottom of the outer
domain. For a typical C-grid that gives the domain size (e.g. 28 m) instead of the chord (1 m), and Re was
overestimated by that factor.

Rules used here:
* Only **no-slip** walls (``wall_noslip``, ``wall_moving``) are bodies. ``wall_slip``, ``symmetry``, ``farfield``,
  inlets and outlets are never part of the reference geometry.
* 2-D reference length = the largest distance between two points of the body walls (for an airfoil: leading edge ->
  trailing edge = chord). Computed exactly on the convex hull.
* 2-D reference area = length x 1 m (the solver works per unit depth).
* Freestream speed and direction come from the farfield / velocity-inlet BCs.
* Re is a *global similarity parameter* Re = rho U L / mu. The solver does not use it: it solves the Navier-Stokes
  equations in every cell with rho and mu. Re is used to judge the regime (laminar / transitional / turbulent),
  to estimate y+ and to normalise results. Local, cell-wise numbers (cell Reynolds number rho|u|h/mu, y+ per wall
  face) are separate post-processing diagnostics.
All values are suggestions shown to the user; the user can override every one of them.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

BODY_WALLS = ("wall_noslip", "wall_moving")
FREESTREAM_BCS = ("farfield", "velocity_inlet")


@dataclass
class ReferenceGuess:
    length: float | None = None
    area: float | None = None
    velocity: float | None = None
    density: float | None = None
    viscosity: float | None = None
    flow_angle_deg: float | None = None
    leading_edge: np.ndarray | None = None
    trailing_edge: np.ndarray | None = None
    moment_point: tuple = (0.0, 0.0, 0.0)
    body_patches: list = field(default_factory=list)
    ignored_patches: list = field(default_factory=list)      # wall-like patches that are NOT bodies (slip walls etc.)
    notes: list = field(default_factory=list)

    @property
    def reynolds(self) -> float | None:
        if None in (self.length, self.velocity, self.density, self.viscosity) or not self.viscosity:
            return None
        return self.density * self.velocity * self.length / self.viscosity


def farthest_pair(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Exact diameter of a 2-D/3-D point set (convex hull + pairwise on the hull)."""
    pts = np.asarray(pts, float)
    if len(pts) < 2:
        return pts[0], pts[0], 0.0
    cand = pts
    try:
        from scipy.spatial import ConvexHull
        dim = 2 if np.ptp(pts[:, 2]) < 1e-12 * max(np.ptp(pts[:, :2]), 1e-300) else 3
        hull = ConvexHull(pts[:, :dim])
        cand = pts[hull.vertices]
    except Exception:                       # degenerate (collinear) sets: brute force on a subsample
        if len(pts) > 4000:
            cand = pts[np.linspace(0, len(pts) - 1, 4000).astype(int)]
    d2 = ((cand[:, None, :] - cand[None, :, :]) ** 2).sum(-1)
    i, j = np.unravel_index(np.argmax(d2), d2.shape)
    return cand[i], cand[j], float(math.sqrt(d2[i, j]))


def body_points(mesh, bcs: dict) -> tuple[np.ndarray, list, list]:
    body, ignored = [], []
    ids = []
    for p in mesh.patches:
        t = bcs.get(p.name, {}).get("type", "")
        if t in BODY_WALLS:
            body.append(p.name)
            ids.append(np.unique(np.concatenate([b.conn.ravel() for b in p.blocks])))
        elif t.startswith("wall") or t == "symmetry":
            ignored.append(p.name)
    pts = mesh.points[np.unique(np.concatenate(ids))] if ids else np.zeros((0, 3))
    return pts, body, ignored


def freestream(bcs: dict, dim: int = 2) -> tuple[float | None, float | None, str]:
    """(speed, angle_deg, source) of the freestream from farfield / velocity-inlet BCs."""
    for kind in FREESTREAM_BCS:
        for name, bc in bcs.items():
            if bc.get("type") != kind:
                continue
            par = bc.get("params", {})
            U = par.get("velocity_magnitude")
            if U is None:
                continue
            if kind == "farfield":
                return float(U), math.degrees(float(par.get("aoa", 0.0))), f"farfield '{name}'"
            if "direction_x" in par or "direction_y" in par:
                return float(U), math.degrees(math.atan2(par.get("direction_y", 0.0), par.get("direction_x", 0.0))), f"velocity_inlet '{name}'"
            return float(U), None, f"velocity_inlet '{name}' (sınıra dik giriş: yön belirsiz)"
    # internal flows driven by a moving wall (cavity): the wall speed is the velocity scale
    best = (0.0, None, "")
    for name, bc in bcs.items():
        if bc.get("type") == "wall_moving":
            par = bc.get("params", {})
            vx, vy = par.get("wall_velocity_x", 0.0), par.get("wall_velocity_y", 0.0)
            sp = math.hypot(vx, vy)
            if sp > best[0]:
                best = (sp, math.degrees(math.atan2(vy, vx)), f"hareketli duvar '{name}' (iç akış hız ölçeği)")
    if best[0] > 0:
        return best
    return None, None, ""


def guess_reference(mesh, bcs: dict, rho: float | None = None, mu: float | None = None) -> ReferenceGuess:
    g = ReferenceGuess(density=rho, viscosity=mu)
    pts, g.body_patches, g.ignored_patches = body_points(mesh, bcs)
    if g.ignored_patches:
        g.notes.append("Referans uzunluğuna KATILMAYAN sınırlar (cisim değil): " + ", ".join(g.ignored_patches))
    if len(pts) >= 2:
        a, b, L = farthest_pair(pts)
        g.length = L
        le, te = (a, b) if a[0] <= b[0] else (b, a)          # leading edge = upstream end (smaller x)
        g.leading_edge, g.trailing_edge = le, te
        mp = le + 0.25 * (te - le)
        g.moment_point = (float(mp[0]), float(mp[1]), float(mp[2]) if mesh.dim == 3 else 0.0)
        g.area = L * 1.0 if mesh.dim == 2 else None
        if mesh.dim == 3:
            g.notes.append("3B: referans alanı otomatik belirlenemez (kanat alanı / ön alan): elle girin.")
    else:
        g.notes.append("No-slip duvar (cisim) bulunamadı: referans uzunluğu elle girilmeli.")
    U, ang, src = freestream(bcs, mesh.dim)
    g.velocity, g.flow_angle_deg = U, ang
    if src:
        g.notes.append(f"Serbest akım: {src}")
    if U is not None and ang is None:
        g.notes.append("Akış yönü bilinmiyor (giriş sınıra dik): hücum açısı 0° varsayıldı; Monitors sekmesinden düzeltin.")
        g.flow_angle_deg = 0.0
    return g


def directions(angle_deg: float, dim: int = 2) -> dict:
    """Drag along the freestream, lift perpendicular (counter-clockwise), pitching moment positive nose-up (about -z)."""
    a = math.radians(angle_deg)
    return {"drag_dir": (math.cos(a), math.sin(a), 0.0), "lift_dir": (-math.sin(a), math.cos(a), 0.0), "moment_axis": (0.0, 0.0, -1.0)}


def cell_reynolds(speed: np.ndarray, cell_volumes: np.ndarray, rho: float, mu: float, dim: int = 2) -> np.ndarray:
    """Local cell Reynolds number rho |u| h / mu with h = V^(1/dim) (diagnostic: > 2 means central differencing of
    convection is not bounded on that cell; upwind-biased schemes are used for that reason)."""
    h = np.asarray(cell_volumes) ** (1.0 / dim)
    return rho * np.asarray(speed) * h / mu
