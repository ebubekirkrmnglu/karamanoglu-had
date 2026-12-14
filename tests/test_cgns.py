"""CGNS reader test on a synthetic HDF5 file written per the CGNS/HDF5 node mapping."""
import h5py
import numpy as np
import pytest

from cfd.core.errors import UnsupportedFormatError
from cfd.mesh.io import read_mesh
from cfd.mesh.quality import analyze_mesh


def _node(parent, name, label, dtype_code, data=None):
    g = parent.create_group(name)
    g.attrs["name"] = np.frombuffer(name.encode().ljust(33, b"\x00"), dtype="int8")
    g.attrs["label"] = np.frombuffer(label.encode().ljust(33, b"\x00"), dtype="int8")
    g.attrs["type"] = np.frombuffer(dtype_code.encode() + b"\x00", dtype="int8")
    if data is not None:
        g.create_dataset(" data", data=data)
    return g


def _str(s):
    return np.frombuffer(s.encode(), dtype="int8")


def write_cgns(path, zone_type="Unstructured"):
    # 2x1 quads, boundary bars: bottom(2) right(1) top(2) left(1)
    pts = np.array([[0, 0], [1, 0], [2, 0], [0, 1], [1, 1], [2, 1]], float)
    quads = np.array([[1, 2, 5, 4], [2, 3, 6, 5]])
    bars = {"bottom": [[1, 2], [2, 3]], "right": [[3, 6]], "top": [[6, 5], [5, 4]], "left": [[4, 1]]}
    with h5py.File(path, "w") as f:
        _node(f, "CGNSLibraryVersion", "CGNSLibraryVersion_t", "R4", np.array([4.0], dtype="f4"))
        base = _node(f, "Base", "CGNSBase_t", "I4", np.array([2, 2], dtype="i4"))
        z = _node(base, "Zone1", "Zone_t", "I4", np.array([[6, 2, 0]], dtype="i4"))
        _node(z, "ZoneType", "ZoneType_t", "C1", _str(zone_type))
        gc = _node(z, "GridCoordinates", "GridCoordinates_t", "MT")
        _node(gc, "CoordinateX", "DataArray_t", "R8", pts[:, 0])
        _node(gc, "CoordinateY", "DataArray_t", "R8", pts[:, 1])
        e = _node(z, "Quads", "Elements_t", "I4", np.array([7, 0], dtype="i4"))
        _node(e, "ElementRange", "IndexRange_t", "I4", np.array([1, 2], dtype="i4"))
        _node(e, "ElementConnectivity", "DataArray_t", "I4", quads.ravel().astype("i4"))
        start = 3
        zbc = _node(z, "ZoneBC", "ZoneBC_t", "MT")
        for name, b in bars.items():
            e = _node(z, f"Bars_{name}", "Elements_t", "I4", np.array([3, 0], dtype="i4"))
            _node(e, "ElementRange", "IndexRange_t", "I4", np.array([start, start + len(b) - 1], dtype="i4"))
            _node(e, "ElementConnectivity", "DataArray_t", "I4", np.array(b).ravel().astype("i4"))
            bc = _node(zbc, name, "BC_t", "C1", _str("BCWall"))
            _node(bc, "PointRange", "IndexRange_t", "I4", np.array([[start], [start + len(b) - 1]], dtype="i4"))
            _node(bc, "GridLocation", "GridLocation_t", "C1", _str("EdgeCenter"))
            start += len(b)


def test_cgns_unstructured_with_bcs(tmp_path):
    f = str(tmp_path / "t.cgns")
    write_cgns(f)
    m = read_mesh(f)
    assert m.dim == 2 and m.n_cells == 2 and m.n_points == 6
    assert {p.name: p.n_facets for p in m.patches} == {"bottom": 2, "right": 1, "top": 2, "left": 1}
    rep = analyze_mesh(m)
    assert rep.ok and rep.counts["unassigned_boundary_faces"] == 0


def test_cgns_structured_zone_rejected_clearly(tmp_path):
    f = str(tmp_path / "s.cgns")
    write_cgns(f, zone_type="Structured")
    with pytest.raises(UnsupportedFormatError, match="structured"):
        read_mesh(f)


def test_cgns_adf_rejected_clearly(tmp_path):
    f = tmp_path / "adf.cgns"
    f.write_bytes(b"\x00\x00\x00\x00ADF-not-hdf5" * 10)
    with pytest.raises(UnsupportedFormatError, match="HDF5"):
        read_mesh(str(f))
