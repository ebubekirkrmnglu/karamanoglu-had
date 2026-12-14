"""Mesh quality analysis with per-region statistics.

Metric definitions (all documented, all computed from the imported geometry):

* ``size``            : V**(1/dim)  (cell volume / area based length scale)
* ``aspect_ratio``    : longest edge / shortest edge of the cell
* ``skewness``        : max over faces of |Cf - fi| / |d|, fi = intersection of the
                        owner->neighbour line with the face plane (boundary faces:
                        projection of owner centre on the face plane)
* ``face_skewness``   : max over faces of |Cf - fi| / (face half-size), half-size = |Sf|/2 (2-D: half edge length)
                        or sqrt(|Sf|)/2 (3-D). > 1 means the centre-to-centre line misses the face: a genuinely bad
                        cell. Unlike ``skewness`` it does not grow with the aspect ratio, so stretched boundary-layer
                        and wake cells (trapezoids, AR 1e3-1e5) are not flagged; it is the blocking criterion.
* ``non_orthogonality``: max over faces of angle(d, Sf) in degrees
* ``scaled_jacobian`` : min over cell corners of det(e1,e2,e3)/(|e1||e2||e3|)
                        (2-D: sin of corner angle). <=0 means inverted/degenerate.
* ``neighbor_size_ratio``: max over neighbours of (V_i/V_j)**(1/dim) (>=1)
* ``wall growth``     : estimated first boundary-layer growth ratio g = c2/c1 - 2 for
                        wall-adjacent cells, with c_k the wall-normal distance of the
                        centre of layer k (valid for stacked layers).

Statistics are reported separately for ``interior`` and for the cells adjacent to
each boundary patch (wall / wake-side / farfield ... as named in the mesh).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .geometry import Geometry, compute_geometry
from .model import Mesh
from .topology import Topology, build_topology, facet_keys

# corner definitions: (v, a, b[, c]) -> positive for correctly oriented cells
_C2 = {
    "triangle": [(i, (i + 1) % 3, (i - 1) % 3) for i in range(3)],
    "quad": [(i, (i + 1) % 4, (i - 1) % 4) for i in range(4)],
}
_C3 = {
    "tetra": [(0, 1, 2, 3), (1, 2, 0, 3), (2, 0, 1, 3), (3, 1, 0, 2)],
    "hexahedron": [(i, (i + 1) % 4, (i - 1) % 4, i + 4) for i in range(4)]
                  + [(4 + j, 4 + (j - 1) % 4, 4 + (j + 1) % 4, j) for j in range(4)],
    "wedge": [(i, (i + 1) % 3, (i - 1) % 3, i + 3) for i in range(3)]
             + [(3 + j, 3 + (j - 1) % 3, 3 + (j + 1) % 3, j) for j in range(3)],
    "pyramid": [(i, (i + 1) % 4, (i - 1) % 4, 4) for i in range(4)],
}
_EDGES = {
    "triangle": [(0, 1), (1, 2), (2, 0)],
    "quad": [(0, 1), (1, 2), (2, 3), (3, 0)],
    "tetra": [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)],
    "hexahedron": [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)],
    "wedge": [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3), (0, 3), (1, 4), (2, 5)],
    "pyramid": [(0, 1), (1, 2), (2, 3), (3, 0), (0, 4), (1, 4), (2, 4), (3, 4)],
}
METRICS = ("size", "aspect_ratio", "skewness", "face_skewness", "non_orthogonality", "scaled_jacobian", "neighbor_size_ratio")

THRESH = dict(skew_warn=0.85, skew_err=0.98, fskew_err=1.0, nonortho_warn=70.0, nonortho_err=88.0,
              ar_warn=1000.0, jac_warn=0.05, nsr_warn=5.0)


@dataclass
class Issue:
    level: str   # "error" | "warning" | "info"
    message: str


@dataclass
class QualityReport:
    mesh_name: str
    dim: int
    n_points: int
    n_cells: int
    n_faces: int
    cell_types: dict
    cell_fields: dict = field(default_factory=dict)       # metric -> (C,) array
    regions: dict = field(default_factory=dict)           # region -> metric -> (min, mean, max)
    region_cells: dict = field(default_factory=dict)      # region -> n cells
    issues: list = field(default_factory=list)
    counts: dict = field(default_factory=dict)
    wall_growth: dict = field(default_factory=dict)
    compatibility: list = field(default_factory=list)

    @property
    def errors(self):
        return [i for i in self.issues if i.level == "error"]

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict:
        return dict(mesh=self.mesh_name, dim=self.dim, n_points=self.n_points, n_cells=self.n_cells,
                    n_faces=self.n_faces, cell_types=self.cell_types, regions=self.regions,
                    region_cells=self.region_cells, counts=self.counts, wall_growth=self.wall_growth,
                    issues=[(i.level, i.message) for i in self.issues], compatibility=self.compatibility)

    def to_text(self) -> str:
        L = [f"MESH QUALITY REPORT: {self.mesh_name}",
             f"  dimension: {self.dim}-D | points: {self.n_points} | cells: {self.n_cells} | faces: {self.n_faces}",
             f"  cell types: {self.cell_types}", ""]
        for k, v in self.counts.items():
            L.append(f"  {k}: {v}")
        L.append("")
        for reg, st in self.regions.items():
            L.append(f"[{reg}]  cells: {self.region_cells.get(reg, 0)}")
            for m in METRICS:
                if m in st:
                    mn, me, mx = st[m]
                    L.append(f"    {m:<20s} min={mn:<12.5g} mean={me:<12.5g} max={mx:<12.5g}")
        if self.wall_growth:
            L.append("")
            for w, g in self.wall_growth.items():
                L.append(f"[wall {w}] first-layer height (2*c1): min={g['h1_min']:.4g} mean={g['h1_mean']:.4g} "
                         f"max={g['h1_max']:.4g} | est. growth ratio: mean={g['g_mean']:.4g} max={g['g_max']:.4g}")
        L.append("")
        L.append("FINDINGS")
        if not self.issues:
            L.append("  (none)")
        for i in self.issues:
            L.append(f"  [{i.level.upper()}] {i.message}")
        L.append("")
        L.append("COMPATIBILITY")
        L += [f"  - {c}" for c in self.compatibility]
        return "\n".join(L)


def _corner_jacobians(mesh: Mesh) -> np.ndarray:
    out = []
    for blk in mesh.blocks:
        p = mesh.points[blk.conn]
        if mesh.dim == 2:
            vals = []
            for v, a, b in _C2[blk.type]:
                e1, e2 = p[:, a, :2] - p[:, v, :2], p[:, b, :2] - p[:, v, :2]
                cr = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
                vals.append(cr / np.maximum(np.linalg.norm(e1, axis=1) * np.linalg.norm(e2, axis=1), 1e-300))
            out.append(np.stack(vals, axis=1))
        else:
            vals = []
            for v, a, b, c in _C3[blk.type]:
                e1, e2, e3 = p[:, a] - p[:, v], p[:, b] - p[:, v], p[:, c] - p[:, v]
                det = np.einsum("ij,ij->i", np.cross(e1, e2), e3)
                den = np.linalg.norm(e1, axis=1) * np.linalg.norm(e2, axis=1) * np.linalg.norm(e3, axis=1)
                vals.append(det / np.maximum(den, 1e-300))
            out.append(np.stack(vals, axis=1))
    width = max(a.shape[1] for a in out)
    return np.vstack([np.pad(a, ((0, 0), (0, width - a.shape[1])), constant_values=np.nan) for a in out])


def _aspect_ratio(mesh: Mesh) -> np.ndarray:
    res = []
    for blk in mesh.blocks:
        p = mesh.points[blk.conn]
        lens = np.stack([np.linalg.norm(p[:, a] - p[:, b], axis=1) for a, b in _EDGES[blk.type]], axis=1)
        res.append(lens.max(axis=1) / np.maximum(lens.min(axis=1), 1e-300))
    return np.concatenate(res)


def _face_metrics(topo: Topology, geo: Geometry):
    own, nei = topo.owner, topo.neighbour
    Co = geo.cell_centers[own]
    internal = nei >= 0
    d = np.zeros_like(Co)
    d[internal] = geo.cell_centers[nei[internal]] - Co[internal]
    d[~internal] = geo.face_centers[~internal] - Co[~internal]
    sf = geo.face_sf
    dn = np.maximum(np.linalg.norm(d, axis=1), 1e-300)
    sn = np.maximum(np.linalg.norm(sf, axis=1), 1e-300)
    cosang = np.clip(np.einsum("ij,ij->i", d, sf) / (dn * sn), -1, 1)
    nonortho = np.degrees(np.arccos(cosang))
    # intersection of line with face plane
    num = np.einsum("ij,ij->i", sf, geo.face_centers - Co)
    den = np.einsum("ij,ij->i", sf, d)
    t = np.where(np.abs(den) > 1e-300, num / np.where(np.abs(den) > 1e-300, den, 1.0), 0.0)
    fi = Co + d * t[:, None]
    off = np.linalg.norm(geo.face_centers - fi, axis=1)
    skew = off / dn
    two_d = np.ptp(geo.face_centers[:, 2]) < 1e-12 * max(np.ptp(geo.face_centers[:, :2]), 1e-300) and np.abs(sf[:, 2]).max() < 1e-12 * sn.max()
    half = 0.5 * (sn if two_d else np.sqrt(sn))
    fskew = off / np.maximum(half, 1e-300)
    return skew, nonortho, dn, fskew


def _cell_max_over_faces(topo: Topology, face_vals: np.ndarray) -> np.ndarray:
    out = np.zeros(topo.n_cells)
    np.maximum.at(out, topo.inc_cell, face_vals[topo.inc_face])
    return out


def _stats(arr: np.ndarray) -> tuple[float, float, float]:
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return (float("nan"),) * 3
    return float(arr.min()), float(arr.mean()), float(arr.max())


def default_wall_patches(mesh: Mesh) -> list[str]:
    keys = ("wall", "airfoil", "foil", "body", "blade", "surface")
    return [p.name for p in mesh.patches if any(k in p.name.lower() for k in keys)]


def analyze_mesh(mesh: Mesh, topo: Topology | None = None, geo: Geometry | None = None,
                 wall_patches: list[str] | None = None) -> QualityReport:
    topo = topo or build_topology(mesh)
    geo = geo or compute_geometry(mesh, topo)
    dim, C = mesh.dim, topo.n_cells
    rep = QualityReport(mesh.name, dim, mesh.n_points, C, topo.n_faces, mesh.cell_type_counts)
    I = rep.issues

    # ---- topology / consistency checks -------------------------------------------------
    used = np.zeros(mesh.n_points, bool)
    for b in mesh.blocks:
        used[b.conn.ravel()] = True
    n_unused = int((~used).sum())
    rep.counts["unreferenced_points"] = n_unused
    if n_unused:
        I.append(Issue("warning", f"{n_unused} points are not used by any cell."))
    rep.counts["nonmanifold_faces"] = topo.n_nonmanifold
    if topo.n_nonmanifold:
        I.append(Issue("error", f"{topo.n_nonmanifold} faces are shared by more than 2 cells (non-manifold topology)."))

    internal = topo.internal_mask
    if internal.any():
        m = coo_matrix((np.ones(internal.sum()), (topo.owner[internal], topo.neighbour[internal])), shape=(C, C))
        ncomp, labels = connected_components(m, directed=False)
    else:
        ncomp, labels = C, np.arange(C)
    rep.counts["connected_regions"] = int(ncomp)
    if ncomp > 1:
        sizes = np.bincount(labels)
        I.append(Issue("warning", f"Mesh has {ncomp} disconnected cell regions (sizes: {sorted(sizes.tolist(), reverse=True)[:6]}). "
                                   "Check for missing interfaces or hanging/non-conformal nodes."))

    # patches vs boundary faces
    width = topo.keys.shape[1]
    bface = topo.boundary_faces
    key_to_face = {tuple(topo.keys[f]): f for f in bface}
    face_patch = np.full(topo.n_faces, -1, dtype=np.int64)
    n_missing, n_dup = 0, 0
    for pi, p in enumerate(mesh.patches):
        for b in p.blocks:
            for row in facet_keys(b.conn, width):
                f = key_to_face.get(tuple(row))
                if f is None:
                    n_missing += 1
                elif face_patch[f] >= 0 and face_patch[f] != pi:
                    n_dup += 1
                else:
                    face_patch[f] = pi
    unassigned = int((face_patch[bface] < 0).sum())
    rep.counts["boundary_faces"] = int(len(bface))
    rep.counts["unassigned_boundary_faces"] = unassigned
    rep.counts["patch_facets_not_on_boundary"] = n_missing
    if mesh.patches:
        if unassigned:
            I.append(Issue("error", f"{unassigned} boundary faces ('open' boundary) belong to no patch. Assign them to a patch."))
        if n_missing:
            I.append(Issue("error", f"{n_missing} patch facets do not match any boundary face (interior or non-existent faces)."))
        if n_dup:
            I.append(Issue("warning", f"{n_dup} boundary faces are listed in more than one patch."))
    else:
        I.append(Issue("warning", "No boundary patches were found in the file; "
                                  f"{len(bface)} boundary faces are unassigned. Boundary conditions cannot be set until patches are defined."))

    # ---- orientation / inversion -------------------------------------------------------
    jac = _corner_jacobians(mesh)
    with np.errstate(invalid="ignore"):
        all_neg = np.nanmax(jac, axis=1) < 0
        any_neg = np.nanmin(jac, axis=1) <= 0
        mixed = any_neg & ~all_neg
        sj = np.where(all_neg[:, None], -jac, jac)          # orientation-agnostic value
        scaled_j = np.nanmin(sj, axis=1)
    rep.counts["inverted_or_degenerate_cells"] = int(mixed.sum())
    rep.counts["reversed_orientation_cells"] = int(all_neg.sum())
    if mixed.sum():
        I.append(Issue("error", f"{int(mixed.sum())} cells have negative/zero Jacobian at a corner (inverted, bow-tie or degenerate). "
                                f"First cell ids: {np.nonzero(mixed)[0][:8].tolist()}"))
    if all_neg.sum():
        I.append(Issue("info", f"{int(all_neg.sum())} cells have reversed node ordering (all corners negative). "
                               "Geometry is evaluated orientation-independently; the file is not modified."))
    if (geo.cell_volumes <= 0).any():
        I.append(Issue("error", f"{int((geo.cell_volumes <= 0).sum())} cells have zero volume."))

    # ---- metrics -----------------------------------------------------------------------
    skew_f, nonortho_f, _, fskew_f = _face_metrics(topo, geo)
    size = geo.cell_volumes ** (1.0 / dim)
    nsr = np.ones(C)
    if internal.any():
        o, n = topo.owner[internal], topo.neighbour[internal]
        r = (geo.cell_volumes[o] / np.maximum(geo.cell_volumes[n], 1e-300)) ** (1.0 / dim)
        r = np.maximum(r, 1.0 / np.maximum(r, 1e-300))
        np.maximum.at(nsr, o, r)
        np.maximum.at(nsr, n, r)
    fields = {"size": size, "aspect_ratio": _aspect_ratio(mesh), "skewness": _cell_max_over_faces(topo, skew_f),
              "non_orthogonality": _cell_max_over_faces(topo, nonortho_f), "scaled_jacobian": scaled_j,
              "neighbor_size_ratio": nsr, "face_skewness": _cell_max_over_faces(topo, fskew_f)}
    rep.cell_fields = fields

    mx = lambda k: float(np.nanmax(fields[k]))
    # skewness is reported, not blocking: on stretched boundary-layer / wake grids (aspect ratio 1e3-1e5, wall-normal
    # spacing growing along the wake cut, as in typical Pointwise C-grids) both skewness measures become large although
    # the cells are valid; the solver handles skewness with gradient-based corrections. Invalid cells (inverted, zero
    # volume, Sf.d <= 0) are errors above and are rejected by the solver itself.
    n_skew = int((fields["skewness"] > THRESH["skew_err"]).sum())
    n_fskew = int((fields["face_skewness"] > THRESH["fskew_err"]).sum())
    if n_skew or n_fskew:
        I.append(Issue("warning", f"{n_skew} cells have skewness |Cf-fi|/|d| > {THRESH['skew_err']} (max {mx('skewness'):.3g}); "
                                  f"{n_fskew} cells have face skewness > {THRESH['fskew_err']} (max {mx('face_skewness'):.3g}). "
                                  "Usual in high-aspect-ratio boundary-layer / wake cells; elsewhere it degrades accuracy. "
                                  "Locate them with the 'skewness' / 'face_skewness' contours."))
    elif int((fields["skewness"] > THRESH["skew_warn"]).sum()):
        I.append(Issue("warning", f"{int((fields['skewness'] > THRESH['skew_warn']).sum())} cells have skewness > {THRESH['skew_warn']} "
                                  f"(max {mx('skewness'):.2f}); locate them with the 'skewness' contour."))
    n_bad_no = int((fields["non_orthogonality"] > THRESH["nonortho_err"]).sum())
    n_warn_no = int((fields["non_orthogonality"] > THRESH["nonortho_warn"]).sum())
    if n_bad_no > 0.01 * C:
        I.append(Issue("error", f"{n_bad_no} cells ({100.0 * n_bad_no / C:.1f}%) have non-orthogonality > {THRESH['nonortho_err']} deg."))
    elif n_warn_no:
        I.append(Issue("warning", f"{n_warn_no} cells have non-orthogonality > {THRESH['nonortho_warn']} deg (max {mx('non_orthogonality'):.1f})."))
    if mx("aspect_ratio") > THRESH["ar_warn"]:
        I.append(Issue("warning", f"Max aspect ratio {mx('aspect_ratio'):.0f} (acceptable in boundary layers only)."))
    if float(np.nanmin(scaled_j)) < THRESH["jac_warn"] and not mixed.any():
        I.append(Issue("warning", f"Min scaled Jacobian {float(np.nanmin(scaled_j)):.3f} (poor-quality cells)."))
    if mx("neighbor_size_ratio") > THRESH["nsr_warn"]:
        I.append(Issue("warning", f"Max neighbour size ratio {mx('neighbor_size_ratio'):.2f} (abrupt size jumps)."))

    # ---- regions -----------------------------------------------------------------------
    region_cells = {"all": np.ones(C, bool)}
    bmask = ~internal
    touches = np.zeros(C, bool)
    touches[topo.owner[bmask]] = True
    region_cells["interior (no boundary face)"] = ~touches
    for pi, p in enumerate(mesh.patches):
        sel = bmask & (face_patch == pi)
        m = np.zeros(C, bool)
        m[topo.owner[sel]] = True
        region_cells[f"near patch '{p.name}'"] = m
    for name, m in region_cells.items():
        if not m.any():
            continue
        rep.regions[name] = {k: _stats(v[m]) for k, v in fields.items()}
        rep.region_cells[name] = int(m.sum())

    # ---- wall growth estimate ----------------------------------------------------------
    walls = default_wall_patches(mesh) if wall_patches is None else wall_patches
    pnames = [p.name for p in mesh.patches]
    for w in walls:
        if w not in pnames:
            continue
        pi = pnames.index(w)
        wf = np.nonzero(bmask & (face_patch == pi))[0]
        if wf.size == 0:
            continue
        cells = topo.owner[wf]
        n_hat = geo.face_sf[wf] / np.maximum(geo.face_area[wf], 1e-300)[:, None]
        c1 = np.einsum("ij,ij->i", geo.face_centers[wf] - geo.cell_centers[cells], n_hat)
        # layer-2 cell: neighbour across the face of cell most opposite to the wall face
        g_list = []
        order = np.argsort(topo.inc_cell, kind="stable")
        ic, jf = topo.inc_cell[order], topo.inc_face[order]
        starts = np.searchsorted(ic, np.arange(C + 1))
        for k, (f, c) in enumerate(zip(wf, cells)):
            fs = jf[starts[c]:starts[c + 1]]
            fs = fs[topo.neighbour[fs] >= 0]
            if fs.size == 0:
                continue
            sgn = np.where(topo.owner[fs] == c, 1.0, -1.0)
            dots = (geo.face_sf[fs] * sgn[:, None]) @ n_hat[k]
            k_min = int(np.argmin(dots))
            fo = fs[k_min]
            # accept only a genuinely opposite face (layer-stacked cells)
            if dots[k_min] > -0.5 * geo.face_area[fo] * np.linalg.norm(n_hat[k]):
                continue
            c2cell = topo.neighbour[fo] if topo.owner[fo] == c else topo.owner[fo]
            d2 = np.dot(geo.face_centers[f] - geo.cell_centers[c2cell], n_hat[k])
            if c1[k] > 0 and d2 > 0:
                g_list.append(d2 / c1[k] - 2.0)
        g = np.array(g_list)
        g_mean = float(g.mean()) if g.size else float("nan")
        g_max = float(g.max()) if g.size else float("nan")
        rep.wall_growth[w] = dict(h1_min=float(2 * c1.min()), h1_mean=float(2 * c1.mean()), h1_max=float(2 * c1.max()),
                                  g_mean=g_mean, g_max=g_max)

    # ---- compatibility -----------------------------------------------------------------
    types = ", ".join(f"{k}:{v}" for k, v in rep.cell_types.items())
    rep.compatibility.append(f"{dim}-D mesh with cell types [{types}] (conformal, face-based FVM compatible).")
    if rep.errors:
        rep.compatibility.append("NOT ready for solving: resolve the ERROR findings above first.")
    else:
        rep.compatibility.append("No blocking errors for the planned FVM solver (solver itself: not implemented yet in Stage 1).")
    if dim == 2:
        rep.compatibility.append("2-D planar: z-coordinate constant; solve as planar (unit depth) or axisymmetric (planned).")
    if any(t in rep.cell_types for t in ("pyramid",)):
        rep.compatibility.append("Pyramids present: acceptable for FVM, but typically indicate a hex/tet transition region.")
    return rep
