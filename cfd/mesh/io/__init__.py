"""Mesh I/O front-end with an honest support table."""
from __future__ import annotations

import os

from ...core.errors import MeshFormatError, UnsupportedFormatError
from ..model import Mesh

# status: "implemented" (code + automated test), "unverified" (code, no real-world test), "no"
SUPPORT = {
    "su2": dict(ext=[".su2"], status="implemented", note="ASCII, 2-D/3-D, all standard cell types; no multi-zone/periodic."),
    "gmsh": dict(ext=[".msh"], status="implemented", note="v2/v4 via meshio, physical groups -> patches; first-order elements only."),
    "vtk": dict(ext=[".vtk", ".vtu"], status="implemented", note="Cells only; boundary patches only if lower-dimensional tagged cells exist."),
    "cgns": dict(ext=[".cgns"], status="unverified",
                 note="HDF5, single unstructured zone, BC via element ranges. Tested on a synthetic file only; no ADF / structured zones."),
    "openfoam": dict(ext=[], status="no", note="polyMesh reader planned (Stage 3)."),
    "fluent": dict(ext=[".msh (Fluent)", ".cas"], status="no", note="Fluent mesh reader planned (Stage 3)."),
    "nastran": dict(ext=[".bdf", ".nas"], status="no", note="Not implemented."),
    "plot3d": dict(ext=[".xyz", ".p3d"], status="no", note="Not implemented."),
}


def detect_format(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    if os.path.isdir(path) and os.path.isdir(os.path.join(path, "polyMesh")) or os.path.basename(path) == "polyMesh":
        raise UnsupportedFormatError("OpenFOAM polyMesh reading is not implemented yet (planned for Stage 3).")
    if ext == ".su2":
        return "su2"
    if ext == ".msh":
        with open(path, "rb") as f:
            head = f.read(64)
        if head.lstrip().startswith(b"$MeshFormat"):
            return "gmsh"
        raise UnsupportedFormatError(f"{path}: '.msh' is not a Gmsh file (Fluent .msh reading is not implemented yet).")
    if ext in (".vtk", ".vtu"):
        return "vtk"
    if ext == ".cgns":
        return "cgns"
    if ext in (".cas", ".h5", ".bdf", ".nas", ".xyz", ".p3d"):
        raise UnsupportedFormatError(f"Format '{ext}' is not supported yet. See docs/SUPPORT_MATRIX.md.")
    raise UnsupportedFormatError(f"Unknown mesh file extension '{ext}'.")


def read_mesh(path: str, fmt: str | None = None) -> Mesh:
    if not os.path.exists(path):
        raise MeshFormatError(f"File not found: {path}")
    fmt = fmt or detect_format(path)
    try:
        if fmt == "su2":
            from .su2 import read_su2
            mesh = read_su2(path)
        elif fmt == "gmsh":
            from .meshio_based import read_with_meshio
            mesh = read_with_meshio(path, "gmsh", "gmsh")
        elif fmt == "vtk":
            from .meshio_based import read_with_meshio
            mesh = read_with_meshio(path, None, "vtk")
        elif fmt == "cgns":
            from .cgns import read_cgns
            mesh = read_cgns(path)
        else:
            raise UnsupportedFormatError(f"Format '{fmt}' is not supported. See docs/SUPPORT_MATRIX.md.")
    except ValueError as exc:       # inconsistent connectivity etc. -> explicit, typed error
        raise MeshFormatError(f"{path}: inconsistent mesh data: {exc}") from exc
    mesh.name = os.path.splitext(os.path.basename(path))[0]
    return mesh


def write_mesh(mesh: Mesh, path: str, fmt: str | None = None) -> None:
    ext = os.path.splitext(path)[1].lower()
    fmt = fmt or {".su2": "su2", ".vtu": "vtk", ".vtk": "vtk", ".msh": "gmsh"}.get(ext)
    if fmt == "su2":
        from .su2 import write_su2
        write_su2(mesh, path)
    elif fmt in ("vtk", "gmsh"):
        from .meshio_based import write_with_meshio
        write_with_meshio(mesh, path, None if fmt == "vtk" else "gmsh")
    else:
        raise UnsupportedFormatError(f"Writing to '{ext}' is not supported.")
