"""CGNS/HDF5 reader for *unstructured*, single-zone meshes.

Implements the documented CGNS-to-HDF5 mapping: every CGNS node is an HDF5 group
with attributes ``name``/``label``/``type`` and payload in the dataset `` data``
(leading space). Supported: Elements_t of fixed types NODE/BAR_2/TRI_3/QUAD_4/
TETRA_4/PYRA_5/PENTA_6/HEXA_8 and MIXED; boundary patches from ZoneBC/BC_t with
PointRange or PointList referencing element ids.

NOT supported (explicit errors): ADF-format files, structured zones, multi-zone
files, NGON_n/NFACE_n polyhedra, higher-order elements.

STATUS: verified only against a synthetic file written by this project's tests
following the CGNS mapping. Files exported by Pointwise/ANSYS have NOT been
tested - please report any failure.
"""
from __future__ import annotations

import numpy as np

from ...core.errors import MeshFormatError, UnsupportedFormatError
from ..model import CELL_DIM, CellBlock, Mesh, Patch

CGNS_TYPES = {2: ("vertex", 1), 3: ("line", 2), 5: ("triangle", 3), 7: ("quad", 4), 10: ("tetra", 4),
              12: ("pyramid", 5), 14: ("wedge", 6), 17: ("hexahedron", 8)}
_MIXED, _NGON, _NFACE = 20, 22, 23


def _s(node, attr: str) -> str:
    v = node.attrs.get(attr)
    if v is None:
        return ""
    return bytes(np.asarray(v).astype("int8").tobytes()).decode("ascii", "ignore").strip("\x00 ")


def _data(node):
    ds = node.get(" data")
    return None if ds is None else ds[()]


def _children(node, label: str):
    return [c for c in node.values() if hasattr(c, "attrs") and _s(c, "label") == label]


def read_cgns(path: str) -> Mesh:
    import h5py
    with open(path, "rb") as f:
        sig = f.read(8)
    if sig != b"\x89HDF\r\n\x1a\n":
        raise UnsupportedFormatError(
            f"{path}: not an HDF5 file. ADF-format CGNS is not supported - re-export from your mesher "
            "as CGNS 'HDF5' (Pointwise: CGNS export options -> File Type: HDF5) or convert with cgnsconvert -h.")
    try:
        h = h5py.File(path, "r")
    except OSError as exc:
        raise MeshFormatError(f"{path}: cannot open HDF5: {exc}") from exc
    with h:
        bases = _children(h, "CGNSBase_t")
        if len(bases) != 1:
            raise UnsupportedFormatError(f"{path}: expected exactly 1 CGNSBase_t, found {len(bases)}")
        base = bases[0]
        bd = _data(base)
        cell_dim = int(bd[0]) if bd is not None else 3
        zones = _children(base, "Zone_t")
        if len(zones) != 1:
            raise UnsupportedFormatError(f"{path}: {len(zones)} zones found; only single-zone unstructured meshes are supported yet.")
        z = zones[0]
        zt = _children(z, "ZoneType_t")
        ztype = bytes(np.asarray(_data(zt[0])).astype("int8").tobytes()).decode().strip("\x00 ") if zt else "Unstructured"
        if ztype != "Unstructured":
            raise UnsupportedFormatError(
                f"{path}: zone type '{ztype}' - structured CGNS zones are not supported yet. "
                "Export an unstructured grid, or use a SU2/Gmsh export.")
        gc = _children(z, "GridCoordinates_t")
        if not gc:
            raise MeshFormatError(f"{path}: no GridCoordinates")
        coords = {c.name.split("/")[-1]: _data(c) for c in _children(gc[0], "DataArray_t")}
        if "CoordinateX" not in coords or "CoordinateY" not in coords:
            raise MeshFormatError(f"{path}: CoordinateX/Y missing")
        n = len(coords["CoordinateX"])
        pts = np.zeros((n, 3))
        for k, nm in enumerate(("CoordinateX", "CoordinateY", "CoordinateZ")):
            if nm in coords:
                pts[:, k] = coords[nm]

        # collect elements: id -> (type, conn)
        sections = []   # (start, end, name, list of (type, conn))
        for sec in _children(z, "Elements_t"):
            d = _data(sec)
            etype = int(d[0])
            rng = _data(sec.get("ElementRange"))
            start, end = int(rng[0]), int(rng[1])
            conn = _data(sec.get("ElementConnectivity")).astype(np.int64)
            if etype in (_NGON, _NFACE) or etype > 23:
                raise UnsupportedFormatError(f"{path}: element section '{sec.name}' uses polyhedral/high-order type {etype}")
            elems = []
            if etype == _MIXED:
                i = 0
                while i < len(conn):
                    t = int(conn[i])
                    if t not in CGNS_TYPES:
                        raise UnsupportedFormatError(f"{path}: unsupported element type {t} in MIXED section")
                    name, npe = CGNS_TYPES[t]
                    elems.append((name, conn[i + 1:i + 1 + npe] - 1))
                    i += 1 + npe
            else:
                if etype not in CGNS_TYPES:
                    raise UnsupportedFormatError(f"{path}: unsupported element type code {etype}")
                name, npe = CGNS_TYPES[etype]
                arr = conn.reshape(-1, npe) - 1
                elems = [(name, r) for r in arr]
            if len(elems) != end - start + 1:
                raise MeshFormatError(f"{path}: section '{sec.name}' range {start}-{end} != {len(elems)} elements")
            sections.append((start, end, sec.name.split("/")[-1], elems))

        elem_by_id: dict[int, tuple[str, np.ndarray]] = {}
        for start, _, _, elems in sections:
            for k, e in enumerate(elems):
                elem_by_id[start + k] = e

        vol_items, bnd_sections = [], []
        for start, end, name, elems in sections:
            dims = {CELL_DIM.get(t, 0) for t, _ in elems}
            if dims == {cell_dim}:
                vol_items += elems
            elif dims == {cell_dim - 1}:
                bnd_sections.append((name, start, end))
            elif dims == {0}:
                continue
            else:
                raise UnsupportedFormatError(f"{path}: section '{name}' mixes element dimensions {sorted(dims)}")
        if not vol_items:
            raise MeshFormatError(f"{path}: no volume elements found")

        def to_blocks(items):
            out: list[CellBlock] = []
            run: list[np.ndarray] = []
            cur = None
            for t, c in items:
                if t != cur and run:
                    out.append(CellBlock(cur, np.array(run)))
                    run = []
                cur = t
                run.append(c)
            if run:
                out.append(CellBlock(cur, np.array(run)))
            return out

        patches: list[Patch] = []
        zbc = _children(z, "ZoneBC_t")
        if zbc:
            for bc in _children(zbc[0], "BC_t"):
                ids = None
                pr, pl = bc.get("PointRange"), bc.get("PointList")
                if pr is not None:
                    r = np.asarray(_data(pr)).ravel()
                    if r.size != 2:
                        raise UnsupportedFormatError(f"{path}: BC '{bc.name}' PointRange is not an element range")
                    ids = np.arange(int(r[0]), int(r[1]) + 1)
                elif pl is not None:
                    ids = np.asarray(_data(pl)).ravel()
                if ids is None:
                    raise MeshFormatError(f"{path}: BC '{bc.name}' has neither PointRange nor PointList")
                loc = _children(bc, "GridLocation_t")
                if loc:
                    ltxt = bytes(np.asarray(_data(loc[0])).astype("int8").tobytes()).decode().strip("\x00 ")
                    if ltxt == "Vertex":
                        raise UnsupportedFormatError(f"{path}: BC '{bc.name}' is vertex-located; face/edge-located BCs needed.")
                try:
                    items = [elem_by_id[int(i)] for i in ids]
                except KeyError as exc:
                    raise MeshFormatError(f"{path}: BC '{bc.name}' refers to unknown element id {exc}") from exc
                patches.append(Patch(bc.name.split("/")[-1], to_blocks(items)))
        elif bnd_sections:
            for name, start, end in bnd_sections:
                patches.append(Patch(name, to_blocks([elem_by_id[i] for i in range(start, end + 1)])))
        mesh = Mesh(pts, to_blocks(vol_items), patches, dim=cell_dim, source_path=path, source_format="cgns")
        if cell_dim == 2 and np.ptp(pts[:, 2]) > 1e-9:
            raise UnsupportedFormatError(f"{path}: 2-D cells with varying z are not supported.")
        mesh.validate_indices()
        return mesh
