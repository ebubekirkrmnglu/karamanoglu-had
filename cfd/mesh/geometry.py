"""Geometric quantities: face centres/area vectors, cell centres/volumes.

Area vectors point from owner to neighbour (outward for boundary faces).
2-D meshes use unit thickness: "volume" = area, face "area" = edge length.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .model import Mesh
from .topology import Topology


@dataclass
class Geometry:
    face_centers: np.ndarray   # (F,3)
    face_sf: np.ndarray        # (F,3) owner -> neighbour
    face_area: np.ndarray      # (F,)
    cell_centers: np.ndarray   # (C,3)
    cell_volumes: np.ndarray   # (C,)


def _poly_area_centroid_2d(mesh: Mesh) -> tuple[np.ndarray, np.ndarray]:
    area, cen = [], []
    for blk in mesh.blocks:
        p = mesh.points[blk.conn][:, :, :2]
        x, y = p[..., 0], p[..., 1]
        x1, y1 = np.roll(x, -1, axis=1), np.roll(y, -1, axis=1)
        cr = x * y1 - x1 * y
        a2 = cr.sum(axis=1)
        a = 0.5 * a2
        safe = np.where(np.abs(a2) > 1e-300, a2, 1.0)
        cx = ((x + x1) * cr).sum(axis=1) / (3 * safe)
        cy = ((y + y1) * cr).sum(axis=1) / (3 * safe)
        degenerate = np.abs(a2) <= 1e-300
        cx = np.where(degenerate, x.mean(axis=1), cx)
        cy = np.where(degenerate, y.mean(axis=1), cy)
        area.append(np.abs(a))
        cen.append(np.stack([cx, cy, np.full_like(cx, mesh.points[:, 2].mean())], axis=1))
    return np.concatenate(area), np.vstack(cen)


def _face_geometry_3d(pts: np.ndarray, fn: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    F = fn.shape[0]
    centers = np.zeros((F, 3))
    sf = np.zeros((F, 3))
    tri = fn[:, 3] < 0
    if tri.any():
        p0, p1, p2 = (pts[fn[tri, i]] for i in range(3))
        sf[tri] = 0.5 * np.cross(p1 - p0, p2 - p0)
        centers[tri] = (p0 + p1 + p2) / 3.0
    quad = ~tri
    if quad.any():
        p = pts[fn[quad]]                      # (q,4,3)
        c = p.mean(axis=1)
        s_tot = np.zeros_like(c)
        parts = []
        for i in range(4):
            a = 0.5 * np.cross(p[:, i] - c, p[:, (i + 1) % 4] - c)
            parts.append((a, (c + p[:, i] + p[:, (i + 1) % 4]) / 3.0))
            s_tot += a
        n_hat = s_tot / np.maximum(np.linalg.norm(s_tot, axis=1, keepdims=True), 1e-300)
        wsum = np.zeros(c.shape[0])
        csum = np.zeros_like(c)
        for a, cc in parts:
            w = np.einsum("ij,ij->i", a, n_hat)
            wsum += w
            csum += w[:, None] * cc
        sf[quad] = s_tot
        centers[quad] = csum / np.where(np.abs(wsum) > 1e-300, wsum, 1.0)[:, None]
    return centers, sf


def compute_geometry(mesh: Mesh, topo: Topology) -> Geometry:
    pts = mesh.points
    C, F = topo.n_cells, topo.n_faces
    if topo.dim == 2:
        fn = topo.face_nodes
        p0, p1 = pts[fn[:, 0]], pts[fn[:, 1]]
        fc = 0.5 * (p0 + p1)
        d = p1 - p0
        sf = np.stack([d[:, 1], -d[:, 0], np.zeros(F)], axis=1)
        vol, cc = _poly_area_centroid_2d(mesh)
    else:
        fc, sf = _face_geometry_3d(pts, topo.face_nodes)
        # estimated cell centre = mean of face centres
        cnt = np.bincount(topo.inc_cell, minlength=C).astype(float)
        cest = np.zeros((C, 3))
        for k in range(3):
            cest[:, k] = np.bincount(topo.inc_cell, weights=fc[topo.inc_face, k], minlength=C) / cnt
        # orient owner->neighbour using estimated owner centre
        sgn = np.sign(np.einsum("ij,ij->i", sf, fc - cest[topo.owner]))
        sgn[sgn == 0] = 1.0
        sf = sf * sgn[:, None]
        # pyramid decomposition
        s_out = sf[topo.inc_face] * np.where(topo.inc_cell == topo.owner[topo.inc_face], 1.0, -1.0)[:, None]
        h = np.einsum("ij,ij->i", s_out, fc[topo.inc_face] - cest[topo.inc_cell])
        pv = h / 3.0
        vol = np.bincount(topo.inc_cell, weights=pv, minlength=C)
        pc = 0.75 * fc[topo.inc_face] + 0.25 * cest[topo.inc_cell]
        cc = np.zeros((C, 3))
        for k in range(3):
            cc[:, k] = np.bincount(topo.inc_cell, weights=pv * pc[:, k], minlength=C)
        good = np.abs(vol) > 1e-300
        cc[good] /= vol[good][:, None]
        cc[~good] = cest[~good]
        vol = np.abs(vol)
    # orient 2-D face vectors outward from owner
    if topo.dim == 2:
        sgn = np.sign(np.einsum("ij,ij->i", sf, fc - cc[topo.owner]))
        sgn[sgn == 0] = 1.0
        sf = sf * sgn[:, None]
    return Geometry(fc, sf, np.linalg.norm(sf, axis=1), cc, vol)
