"""SU2 native mesh (.su2) reader/writer (ASCII).

Supported: NDIME 2/3, line/tri/quad/tet/hex/prism/pyramid, MARKER_TAG/MARKER_ELEMS.
Not supported (explicit error): multi-zone files, periodic markers, FFD boxes.
"""
from __future__ import annotations

import numpy as np

from ...core.errors import MeshFormatError, UnsupportedFormatError
from ..model import CellBlock, Mesh, Patch, CELL_DIM

SU2_TYPES = {3: "line", 5: "triangle", 9: "quad", 10: "tetra", 12: "hexahedron", 13: "wedge", 14: "pyramid"}
SU2_CODES = {v: k for k, v in SU2_TYPES.items()}
NPE = {"line": 2, "triangle": 3, "quad": 4, "tetra": 4, "hexahedron": 8, "wedge": 6, "pyramid": 5}
# VTK/SU2 prism handedness is opposite to the internal (Gmsh) convention
_WEDGE_SWAP = [0, 2, 1, 3, 5, 4]


def _clean_lines(path: str):
    out = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for no, line in enumerate(f, 1):
            line = line.split("%", 1)[0].strip()
            if line:
                out.append((no, line))
    return out


def _runs(types: list[str], conns: list[list[int]], to_internal: bool) -> list[CellBlock]:
    blocks: list[CellBlock] = []
    start = 0
    for i in range(1, len(types) + 1):
        if i == len(types) or types[i] != types[start]:
            arr = np.array(conns[start:i], dtype=np.int64)
            if types[start] == "wedge" and to_internal:
                arr = arr[:, _WEDGE_SWAP]
            blocks.append(CellBlock(types[start], arr))
            start = i
    return blocks


def read_su2(path: str) -> Mesh:
    lines = _clean_lines(path)
    n, i = len(lines), 0
    ndime = None
    points = None
    elem_types: list[str] = []
    elem_conn: list[list[int]] = []
    patches: list[Patch] = []
    cur_tag = None
    npoin = 0
    while i < n:
        no, line = lines[i]
        if "=" not in line:
            raise MeshFormatError(f"{path}: line {no}: expected 'KEY= value', found '{line[:40]}'")
        key, val = (s.strip() for s in line.split("=", 1))
        key = key.upper()
        i += 1
        try:
            if key == "NDIME":
                ndime = int(val)
                if ndime not in (2, 3):
                    raise MeshFormatError(f"NDIME must be 2 or 3, got {ndime}")
            elif key == "NZONE":
                if int(val) != 1:
                    raise UnsupportedFormatError("Multi-zone SU2 meshes are not supported yet.")
            elif key == "IZONE":
                pass
            elif key == "NELEM":
                cnt = int(val.split()[0])
                for _ in range(cnt):
                    eno, eline = lines[i]
                    tok = eline.split()
                    code = int(tok[0])
                    if code not in SU2_TYPES:
                        raise UnsupportedFormatError(f"line {eno}: unknown SU2 element type {code}")
                    t = SU2_TYPES[code]
                    elem_types.append(t)
                    elem_conn.append([int(x) for x in tok[1:1 + NPE[t]]])
                    if len(elem_conn[-1]) != NPE[t]:
                        raise MeshFormatError(f"line {eno}: element needs {NPE[t]} nodes")
                    i += 1
            elif key == "NPOIN":
                if ndime is None:
                    raise MeshFormatError("NDIME must precede NPOIN")
                npoin = int(val.split()[0])
                rows = []
                for _ in range(npoin):
                    pno, pline = lines[i]
                    tok = pline.split()
                    if len(tok) < ndime:
                        raise MeshFormatError(f"line {pno}: point needs {ndime} coordinates")
                    rows.append([float(x) for x in tok[:ndime]])
                    i += 1
                points = np.array(rows, dtype=np.float64)
            elif key == "NMARK":
                pass
            elif key == "MARKER_TAG":
                cur_tag = val
            elif key == "MARKER_ELEMS":
                if cur_tag is None:
                    raise MeshFormatError("MARKER_ELEMS without MARKER_TAG")
                cnt = int(val.split()[0])
                ts, cs = [], []
                for _ in range(cnt):
                    mno, mline = lines[i]
                    tok = mline.split()
                    code = int(tok[0])
                    if code not in SU2_TYPES or CELL_DIM[SU2_TYPES[code]] != (ndime or 3) - 1:
                        raise MeshFormatError(f"line {mno}: invalid marker element type {code} for {ndime}-D mesh")
                    t = SU2_TYPES[code]
                    ts.append(t)
                    cs.append([int(x) for x in tok[1:1 + NPE[t]]])
                    i += 1
                patches.append(Patch(cur_tag, _runs(ts, cs, True)))
                cur_tag = None
            elif key.startswith("NPERIODIC") or key.startswith("PERIODIC"):
                raise UnsupportedFormatError("Periodic SU2 markers are not supported yet.")
            elif key.startswith("FFD"):
                raise UnsupportedFormatError("FFD boxes inside SU2 meshes are not supported.")
            else:
                raise UnsupportedFormatError(f"line {no}: unknown SU2 keyword '{key}' - refusing to guess.")
        except IndexError as exc:
            raise MeshFormatError(f"{path}: file ended while reading '{key}' (declared more entries than present)") from exc
        except ValueError as exc:
            raise MeshFormatError(f"{path}: line {no}: bad number in '{key}' section: {exc}") from exc
    if ndime is None or points is None or not elem_types:
        raise MeshFormatError(f"{path}: missing NDIME / NPOIN / NELEM section")
    vol_dim = {CELL_DIM[t] for t in elem_types}
    if vol_dim != {ndime}:
        raise MeshFormatError(f"{path}: volume elements have dimension {sorted(vol_dim)} but NDIME={ndime}")
    mesh = Mesh(points, _runs(elem_types, elem_conn, True), patches, dim=ndime, source_path=path, source_format="su2")
    mesh.validate_indices()
    return mesh


def write_su2(mesh: Mesh, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"NDIME= {mesh.dim}\n")
        f.write(f"NELEM= {mesh.n_cells}\n")
        k = 0
        for b in mesh.blocks:
            conn = b.conn[:, _WEDGE_SWAP] if b.type == "wedge" else b.conn
            for row in conn:
                f.write(f"{SU2_CODES[b.type]} " + " ".join(map(str, row)) + f" {k}\n")
                k += 1
        f.write(f"NPOIN= {mesh.n_points}\n")
        for i, p in enumerate(mesh.points):
            f.write(" ".join(f"{x:.16e}" for x in p[:mesh.dim]) + f" {i}\n")
        f.write(f"NMARK= {len(mesh.patches)}\n")
        for p in mesh.patches:
            f.write(f"MARKER_TAG= {p.name}\nMARKER_ELEMS= {p.n_facets}\n")
            for b in p.blocks:
                for row in b.conn:
                    f.write(f"{SU2_CODES[b.type]} " + " ".join(map(str, row)) + "\n")
