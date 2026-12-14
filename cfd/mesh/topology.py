"""Face/cell connectivity built from cell node lists (owner/neighbour form)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .model import Mesh

# local face definitions (node indices inside the cell)
_FACES_2D = {
    "triangle": [(0, 1), (1, 2), (2, 0)],
    "quad": [(0, 1), (1, 2), (2, 3), (3, 0)],
}
_FACES_3D = {
    "tetra": [(0, 1, 2), (0, 1, 3), (1, 2, 3), (0, 2, 3)],
    "hexahedron": [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)],
    "wedge": [(0, 1, 2), (3, 4, 5), (0, 1, 4, 3), (1, 2, 5, 4), (2, 0, 3, 5)],
    "pyramid": [(0, 1, 2, 3), (0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)],
}
_PAD = np.iinfo(np.int64).max


@dataclass
class Topology:
    dim: int
    n_cells: int
    face_nodes: np.ndarray      # (F, w) w=2 (2-D) or 4 (3-D, -1 padded)
    owner: np.ndarray           # (F,)
    neighbour: np.ndarray       # (F,) -1 for boundary faces
    inc_cell: np.ndarray        # (I,) cell id of each cell-face incidence
    inc_face: np.ndarray        # (I,) face id of each incidence
    face_count: np.ndarray      # (F,) number of cells sharing the face
    keys: np.ndarray            # (F, w) sorted node keys (pad = _PAD) - for patch matching

    @property
    def n_faces(self) -> int:
        return self.face_nodes.shape[0]

    @property
    def internal_mask(self) -> np.ndarray:
        return self.neighbour >= 0

    @property
    def boundary_faces(self) -> np.ndarray:
        return np.nonzero(self.neighbour < 0)[0]

    @property
    def n_nonmanifold(self) -> int:
        return int((self.face_count > 2).sum())


def facet_keys(conn: np.ndarray, width: int) -> np.ndarray:
    """Sorted, padded node keys for facets (used to match patches to faces)."""
    c = np.full((conn.shape[0], width), _PAD, dtype=np.int64)
    c[:, : conn.shape[1]] = conn
    c.sort(axis=1)
    return c


def build_topology(mesh: Mesh) -> Topology:
    dim = mesh.dim
    table = _FACES_2D if dim == 2 else _FACES_3D
    width = 2 if dim == 2 else 4
    nodes_list, cell_list = [], []
    offset = 0
    for blk in mesh.blocks:
        if blk.type not in table:
            raise ValueError(f"Cell type '{blk.type}' is not valid for a {dim}-D mesh")
        n = len(blk)
        ids = np.arange(offset, offset + n)
        for local in table[blk.type]:
            arr = np.full((n, width), -1, dtype=np.int64)
            arr[:, : len(local)] = blk.conn[:, list(local)]
            nodes_list.append(arr)
            cell_list.append(ids)
        offset += n
    if not nodes_list:
        raise ValueError("Mesh has no cells")
    nodes = np.vstack(nodes_list)
    cells = np.concatenate(cell_list)
    keys = nodes.copy()
    keys[keys < 0] = _PAD
    keys.sort(axis=1)
    uniq, first_idx, inverse, counts = np.unique(keys, axis=0, return_index=True,
                                                 return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)
    n_faces = uniq.shape[0]
    owner = np.full(n_faces, -1, dtype=np.int64)
    neigh = np.full(n_faces, -1, dtype=np.int64)
    # the same face may appear with different incidence order; take min cell as owner
    order = np.lexsort((cells, inverse))          # sort by face then cell id
    f_sorted, c_sorted = inverse[order], cells[order]
    is_first = np.r_[True, f_sorted[1:] != f_sorted[:-1]]
    owner[f_sorted[is_first]] = c_sorted[is_first]
    second = np.zeros_like(is_first)
    second[1:] = (~is_first[1:]) & is_first[:-1]
    neigh[f_sorted[second]] = c_sorted[second]
    # geometry uses node order of the owner's incidence
    owner_inc = np.empty(n_faces, dtype=np.int64)
    owner_inc[f_sorted[is_first]] = order[is_first]
    face_nodes = nodes[owner_inc]
    return Topology(dim, offset, face_nodes, owner, neigh, cells, inverse, counts, uniq)


def assign_face_patches(mesh: Mesh, topo: Topology) -> np.ndarray:
    """Return (F,) array: patch index of every boundary face, -1 for internal / unassigned faces."""
    width = topo.keys.shape[1]
    face_patch = np.full(topo.n_faces, -1, dtype=np.int64)
    key_to_face = {tuple(topo.keys[f]): f for f in topo.boundary_faces}
    for pi, p in enumerate(mesh.patches):
        for b in p.blocks:
            for row in facet_keys(b.conn, width):
                f = key_to_face.get(tuple(row))
                if f is not None:
                    face_patch[f] = pi
    return face_patch
