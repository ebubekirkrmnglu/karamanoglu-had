"""Convert the internal Mesh to PyVista objects (pure functions, no rendering)."""
from __future__ import annotations

import numpy as np

from ..mesh.model import Mesh

VTK_CELL = {"line": 3, "triangle": 5, "quad": 9, "tetra": 10, "hexahedron": 12, "wedge": 13, "pyramid": 14}
_WEDGE_TO_VTK = [0, 2, 1, 3, 5, 4]


def _vtk_cells(blocks):
    cells, types = [], []
    for b in blocks:
        conn = b.conn[:, _WEDGE_TO_VTK] if b.type == "wedge" else b.conn
        n = conn.shape[1]
        cells.append(np.hstack([np.full((len(conn), 1), n, dtype=np.int64), conn]).ravel())
        types.append(np.full(len(conn), VTK_CELL[b.type], dtype=np.uint8))
    return np.concatenate(cells), np.concatenate(types)


def mesh_to_grid(mesh: Mesh):
    import pyvista as pv
    c, t = _vtk_cells(mesh.blocks)
    return pv.UnstructuredGrid(c, t, mesh.points)


def patches_to_polydata(mesh: Mesh) -> dict:
    import pyvista as pv
    out = {}
    for p in mesh.patches:
        if not p.blocks:
            continue
        c, t = _vtk_cells(p.blocks)
        out[p.name] = pv.UnstructuredGrid(c, t, mesh.points)
    return out
