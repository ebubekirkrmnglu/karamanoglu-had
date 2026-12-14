"""Gmsh (.msh v2/v4, ASCII+binary) and VTK/VTU readers built on meshio.

meshio output is converted *strictly*: any element type outside the supported
list is reported, never silently dropped (except 0-D vertices, noted in ``notes``).
"""
from __future__ import annotations

import numpy as np

from ...core.errors import MeshFormatError, UnsupportedFormatError
from ..model import CELL_DIM, NODES_PER_TYPE, CellBlock, Mesh, Patch


def _merge_runs(items: list[tuple[str, np.ndarray]]) -> list[CellBlock]:
    out: list[CellBlock] = []
    for t, c in items:
        if out and out[-1].type == t:
            out[-1] = CellBlock(t, np.vstack([out[-1].conn, c]))
        else:
            out.append(CellBlock(t, c))
    return out


def from_meshio(m, path: str, fmt: str) -> Mesh:
    pts = np.asarray(m.points, dtype=float)
    if pts.shape[1] == 2:
        pts = np.hstack([pts, np.zeros((len(pts), 1))])
    notes: list[str] = []
    tags_all = m.cell_data.get("gmsh:physical") if getattr(m, "cell_data", None) else None
    geom_all = m.cell_data.get("gmsh:geometrical") if getattr(m, "cell_data", None) else None
    names = {}
    for nm, (tag, d) in (getattr(m, "field_data", None) or {}).items():
        names[(int(tag), int(d))] = nm

    cells = []   # (type, conn, phys, geom)
    for bi, cb in enumerate(m.cells):
        t = cb.type
        if t == "vertex":
            notes.append(f"{len(cb.data)} point (vertex) elements ignored.")
            continue
        if t not in NODES_PER_TYPE:
            raise UnsupportedFormatError(
                f"{path}: element type '{t}' is not supported (higher-order / polygonal / polyhedral cells need a later stage). "
                "Re-export the mesh with first-order elements.")
        phys = tags_all[bi] if tags_all is not None else np.zeros(len(cb.data), int)
        geom = geom_all[bi] if geom_all is not None else np.zeros(len(cb.data), int)
        cells.append((t, np.asarray(cb.data, dtype=np.int64), np.asarray(phys), np.asarray(geom)))
    if not cells:
        raise MeshFormatError(f"{path}: no cells found")
    vdim = max(CELL_DIM[c[0]] for c in cells)
    if vdim == 1:
        raise MeshFormatError(f"{path}: only line elements found - no 2-D/3-D cells")
    if vdim == 2:
        z = pts[:, 2]
        if np.ptp(z) > 1e-9 * max(1.0, np.abs(pts).max()):
            raise UnsupportedFormatError(
                f"{path}: 2-D cells with varying z (surface mesh in 3-D space). Provide a planar mesh (z=const) or a volume mesh.")
    vol = [(t, c, p, g) for t, c, p, g in cells if CELL_DIM[t] == vdim]
    bnd = [(t, c, p, g) for t, c, p, g in cells if CELL_DIM[t] == vdim - 1]
    low = [t for t, *_ in cells if CELL_DIM[t] < vdim - 1]
    if low:
        notes.append(f"Elements of dimension < {vdim - 1} ignored: {sorted(set(low))}")

    # zone ids from physical volume tags
    zone_ids = None
    zone_names: dict[int, str] = {}
    vol_phys = np.concatenate([v[2] for v in vol]) if vol else None
    if vol_phys is not None and np.any(vol_phys != 0):
        zone_ids = vol_phys.astype(np.int64)
        for tag in np.unique(zone_ids):
            zone_names[int(tag)] = names.get((int(tag), vdim), f"zone_{int(tag)}")

    # patches
    groups: dict[str, list[tuple[str, np.ndarray]]] = {}
    for t, c, p, g in bnd:
        for tag in np.unique(p):
            sel = p == tag
            if tag != 0:
                key = names.get((int(tag), vdim - 1), f"patch_{int(tag)}")
            elif np.any(g != 0):
                for gt in np.unique(g[sel]):
                    groups.setdefault(f"entity_{int(gt)}", []).append((t, c[sel & (g == gt)]))
                continue
            else:
                key = "unnamed_boundary_elements"
            groups.setdefault(key, []).append((t, c[sel]))
    patches = [Patch(n, _merge_runs(v)) for n, v in groups.items()]

    mesh = Mesh(pts, _merge_runs([(t, c) for t, c, _, _ in vol]), patches, dim=vdim,
                source_path=path, source_format=fmt, zone_ids=zone_ids, zone_names=zone_names, notes=notes)
    mesh.validate_indices()
    return mesh


def read_with_meshio(path: str, file_format: str | None, label: str) -> Mesh:
    import meshio
    try:
        m = meshio.read(path, file_format=file_format)
    except Exception as exc:  # meshio raises many types
        raise MeshFormatError(f"{path}: cannot read as {label}: {exc}") from exc
    return from_meshio(m, path, label)


def write_with_meshio(mesh: Mesh, path: str, file_format: str | None = None, cell_data: dict | None = None) -> None:
    import meshio
    from .su2 import _WEDGE_SWAP
    cells = []
    for b in mesh.blocks:
        cells.append((b.type, b.conn))
    cd = None
    if cell_data:
        cd = {k: [np.asarray(v)[o:o + len(b)] for b, o in zip(mesh.blocks, np.cumsum([0] + [len(x) for x in mesh.blocks[:-1]]))]
              for k, v in cell_data.items()}
    meshio.Mesh(mesh.points[:, :mesh.dim] if mesh.dim == 2 else mesh.points, cells, cell_data=cd).write(path, file_format=file_format)
