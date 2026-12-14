"""Mesh data model.

Conventions
-----------
* Points are stored exactly as read (float64, shape (N, 3); 2-D meshes have z = const).
* Cells are stored as *runs* of identical cell types (``CellBlock``) in the original
  file order, so that cell numbering is never changed by the importer.
* Node ordering of each cell type follows the Gmsh/meshio convention. For ``wedge``
  the base triangle (0,1,2) is counter-clockwise seen from the top triangle (3,4,5).
  (VTK/SU2 use the opposite handedness for prisms; the readers/writers convert.)
* Boundary patches hold facets (lines in 2-D, triangles/quads in 3-D).
* The importer never moves points or renumbers cells.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

NODES_PER_TYPE = {
    "line": 2, "triangle": 3, "quad": 4,
    "tetra": 4, "pyramid": 5, "wedge": 6, "hexahedron": 8,
}
CELL_DIM = {"line": 1, "triangle": 2, "quad": 2, "tetra": 3, "pyramid": 3, "wedge": 3, "hexahedron": 3}
VOLUME_TYPES_2D = ("triangle", "quad")
VOLUME_TYPES_3D = ("tetra", "pyramid", "wedge", "hexahedron")


@dataclass
class CellBlock:
    type: str
    conn: np.ndarray  # (n, nodes_per_type) int64, 0-based

    def __post_init__(self):
        if self.type not in NODES_PER_TYPE:
            raise ValueError(f"Unsupported cell type '{self.type}'")
        self.conn = np.ascontiguousarray(self.conn, dtype=np.int64)
        if self.conn.ndim != 2 or self.conn.shape[1] != NODES_PER_TYPE[self.type]:
            raise ValueError(f"Block '{self.type}' must have shape (n,{NODES_PER_TYPE[self.type]}), got {self.conn.shape}")

    def __len__(self) -> int:
        return self.conn.shape[0]


@dataclass
class Patch:
    """Named group of boundary facets."""
    name: str
    blocks: list[CellBlock] = field(default_factory=list)

    @property
    def n_facets(self) -> int:
        return sum(len(b) for b in self.blocks)


@dataclass
class Mesh:
    points: np.ndarray
    blocks: list[CellBlock]
    patches: list[Patch] = field(default_factory=list)
    dim: int = 3
    name: str = "mesh"
    source_path: str = ""
    source_format: str = ""
    zone_ids: np.ndarray | None = None       # optional per-cell zone tag (e.g. Gmsh physical volume)
    zone_names: dict[int, str] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def __post_init__(self):
        self.points = np.ascontiguousarray(self.points, dtype=np.float64)
        if self.points.ndim != 2 or self.points.shape[1] not in (2, 3):
            raise ValueError("points must have shape (N,2) or (N,3)")
        if self.points.shape[1] == 2:
            self.points = np.hstack([self.points, np.zeros((len(self.points), 1))])

    @property
    def n_points(self) -> int:
        return self.points.shape[0]

    @property
    def n_cells(self) -> int:
        return sum(len(b) for b in self.blocks)

    @property
    def cell_type_counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for b in self.blocks:
            out[b.type] = out.get(b.type, 0) + len(b)
        return out

    def patch(self, name: str) -> Patch:
        for p in self.patches:
            if p.name == name:
                return p
        raise KeyError(name)

    def bounding_box(self) -> tuple[np.ndarray, np.ndarray]:
        return self.points.min(axis=0), self.points.max(axis=0)

    def validate_indices(self) -> None:
        """Raise ValueError if any connectivity refers to a non-existent point."""
        n = self.n_points
        for b in self.blocks:
            if len(b) and (b.conn.min() < 0 or b.conn.max() >= n):
                raise ValueError(f"Cell block '{b.type}' references point index outside [0,{n - 1}]")
        for p in self.patches:
            for b in p.blocks:
                if len(b) and (b.conn.min() < 0 or b.conn.max() >= n):
                    raise ValueError(f"Patch '{p.name}' references point index outside [0,{n - 1}]")
