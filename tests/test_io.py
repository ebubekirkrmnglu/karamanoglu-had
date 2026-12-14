import numpy as np
import pytest

from cfd.core.errors import MeshFormatError, UnsupportedFormatError
from cfd.mesh.generate.structured import naca4_ogrid, rect_hgrid
from cfd.mesh.io import SUPPORT, read_mesh, write_mesh
from cfd.mesh.model import CellBlock, Mesh, Patch
from cfd.mesh.quality import analyze_mesh
from tests.test_mesh_core import cube_hex


def same_mesh(a, b):
    assert a.dim == b.dim and a.n_cells == b.n_cells
    assert np.allclose(a.points[:, :a.dim], b.points[:, :b.dim])
    for ba, bb in zip(a.blocks, b.blocks):
        assert ba.type == bb.type and (ba.conn == bb.conn).all()   # order preserved exactly
    assert {p.name: p.n_facets for p in a.patches} == {p.name: p.n_facets for p in b.patches}


def test_su2_roundtrip_2d(tmp_path):
    m = naca4_ogrid("2412", 49, 20, 2e-3, 10.0)
    f = str(tmp_path / "a.su2")
    write_mesh(m, f)
    r = read_mesh(f)
    same_mesh(m, r)
    assert analyze_mesh(r).counts["unassigned_boundary_faces"] == 0


def test_su2_roundtrip_3d_mixed_with_wedge(tmp_path):
    pts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1.0], [1, 1, 0], [1, 1, 1]])
    wedge = CellBlock("wedge", np.array([[0, 1, 2, 3, 4, 5]]))
    tet = CellBlock("tetra", np.array([[1, 6, 2, 4]]))
    m = Mesh(pts, [wedge, tet], [Patch("bottom", [CellBlock("triangle", np.array([[0, 1, 2]]))])], dim=3)
    f = str(tmp_path / "w.su2")
    write_mesh(m, f)
    r = read_mesh(f)
    same_mesh(m, r)


def test_su2_errors(tmp_path):
    f = tmp_path / "bad.su2"
    f.write_text("NDIME= 2\nNELEM= 2\n9 0 1 2 3 0\n")
    with pytest.raises(MeshFormatError):
        read_mesh(str(f))
    f.write_text("NDIME= 2\nFOO= 3\n")
    with pytest.raises(UnsupportedFormatError):
        read_mesh(str(f))
    f.write_text("NDIME= 2\nNELEM= 1\n9 0 1 2 9 0\nNPOIN= 4\n0 0 0\n1 0 1\n1 1 2\n0 1 3\nNMARK= 0\n")
    with pytest.raises(MeshFormatError):       # index 9 out of range
        read_mesh(str(f))


def test_gmsh_roundtrip_with_physical_names(tmp_path):
    import meshio
    m = rect_hgrid(3, 2)
    quads = m.blocks[0].conn
    lines, phys = [], []
    for k, p in enumerate(m.patches):
        lines.append(p.blocks[0].conn)
        phys.append(np.full(len(p.blocks[0].conn), k + 1))
    mm = meshio.Mesh(m.points[:, :2], [("quad", quads), ("line", np.vstack(lines))],
                     cell_data={"gmsh:physical": [np.full(len(quads), 10), np.concatenate(phys)],
                                "gmsh:geometrical": [np.full(len(quads), 1), np.concatenate(phys)]},
                     field_data={"fluid": np.array([10, 2]), "bottom": np.array([1, 1]), "right": np.array([2, 1]),
                                 "top": np.array([3, 1]), "left": np.array([4, 1])})
    f = str(tmp_path / "m22.msh")
    meshio.write(f, mm, file_format="gmsh22", binary=False)
    r = read_mesh(f)
    assert r.dim == 2 and r.n_cells == 6
    assert sorted(p.name for p in r.patches) == ["bottom", "left", "right", "top"]
    assert analyze_mesh(r).counts["unassigned_boundary_faces"] == 0
    assert r.zone_names == {10: "fluid"}


MSH41 = """$MeshFormat
4.1 0 8
$EndMeshFormat
$PhysicalNames
3
1 1 "wall"
1 2 "inlet"
2 3 "fluid"
$EndPhysicalNames
$Entities
0 2 1 0
1 0 0 0 1 1 0 1 1 2 1 2
2 0 1 0 1 1 0 1 2 2 1 2
3 0 0 0 1 1 0 1 3 4 1 2 -1 -2
$EndEntities
$Nodes
3 4 1 4
1 1 0 2
1
2
0 0 0
1 0 0
1 2 0 2
3
4
1 1 0
0 1 0
2 3 0 0
$EndNodes
$Elements
3 3 1 3
1 1 1 1
1 1 2
1 2 1 1
2 4 3
2 3 3 1
3 1 2 3 4
$EndElements
"""


def test_gmsh_v41_ascii_handwritten(tmp_path):
    f = tmp_path / "h41.msh"
    f.write_text(MSH41)
    r = read_mesh(str(f))
    assert r.dim == 2 and r.n_cells == 1 and r.blocks[0].type == "quad"
    names = {p.name: p.n_facets for p in r.patches}
    assert names == {"wall": 1, "inlet": 1}


def test_gmsh_3d_hex_and_vtu(tmp_path):
    m = cube_hex(2)
    f = str(tmp_path / "c.vtu")
    write_mesh(m, f)
    r = read_mesh(f)
    assert r.dim == 3 and r.n_cells == 8
    assert np.allclose(r.points, m.points)
    assert any("No boundary patches" in i.message for i in analyze_mesh(r).issues)


def test_surface_mesh_in_3d_space_rejected(tmp_path):
    import meshio
    pts = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 1.0], [0, 1, 2.0]])
    f = str(tmp_path / "s.vtu")
    meshio.Mesh(pts, [("quad", np.array([[0, 1, 2, 3]]))]).write(f)
    with pytest.raises(UnsupportedFormatError):
        read_mesh(f)


def test_unsupported_formats_give_clear_errors(tmp_path):
    f = tmp_path / "x.cas"
    f.write_text("(0 hello)")
    with pytest.raises(UnsupportedFormatError):
        read_mesh(str(f))
    g = tmp_path / "fluent.msh"
    g.write_text("(0 \"Fluent mesh\")\n")
    with pytest.raises(UnsupportedFormatError):
        read_mesh(str(g))
    with pytest.raises(MeshFormatError):
        read_mesh(str(tmp_path / "missing.su2"))
    assert SUPPORT["openfoam"]["status"] == "no" and SUPPORT["fluent"]["status"] == "no"
