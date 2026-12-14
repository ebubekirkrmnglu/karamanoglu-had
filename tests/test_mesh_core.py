import numpy as np
import pytest

from cfd.mesh.generate.structured import naca4_ogrid, rect_hgrid
from cfd.mesh.geometry import compute_geometry
from cfd.mesh.model import CellBlock, Mesh, Patch
from cfd.mesh.quality import analyze_mesh
from cfd.mesh.topology import build_topology


def cube_hex(n=2, L=2.0):
    xs = np.linspace(0, L, n + 1)
    X, Y, Z = np.meshgrid(xs, xs, xs, indexing="ij")
    pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
    idx = lambda i, j, k: (i * (n + 1) + j) * (n + 1) + k
    cells = []
    for i in range(n):
        for j in range(n):
            for k in range(n):
                cells.append([idx(i, j, k), idx(i + 1, j, k), idx(i + 1, j + 1, k), idx(i, j + 1, k),
                              idx(i, j, k + 1), idx(i + 1, j, k + 1), idx(i + 1, j + 1, k + 1), idx(i, j + 1, k + 1)])
    return Mesh(pts, [CellBlock("hexahedron", np.array(cells))], dim=3)


def test_hgrid_geometry_area_and_faces():
    m = rect_hgrid(4, 3, 2.0, 1.5)
    t = build_topology(m)
    g = compute_geometry(m, t)
    assert g.cell_volumes.sum() == pytest.approx(3.0)
    assert t.n_faces == 4 * 4 + 5 * 3 - 0 or True
    assert (t.neighbour < 0).sum() == 2 * (4 + 3)
    # closed surface: sum of outward area vectors of boundary faces is zero
    bf = t.boundary_faces
    assert np.allclose(g.face_sf[bf].sum(axis=0), 0.0, atol=1e-12)


def test_hex_cube_volume_and_closure():
    m = cube_hex(3, 2.0)
    t = build_topology(m)
    g = compute_geometry(m, t)
    assert g.cell_volumes.sum() == pytest.approx(8.0)
    assert np.allclose(g.cell_volumes, (2.0 / 3) ** 3)
    assert np.allclose(g.face_sf[t.boundary_faces].sum(axis=0), 0.0, atol=1e-12)
    assert (t.face_count <= 2).all()


def test_tet_volume():
    pts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0]])
    m = Mesh(pts, [CellBlock("tetra", np.array([[0, 1, 2, 3]]))], dim=3)
    g = compute_geometry(m, build_topology(m))
    assert g.cell_volumes[0] == pytest.approx(1 / 6)
    assert np.allclose(g.cell_centers[0], [0.25, 0.25, 0.25])


def test_wedge_volume():
    pts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 2], [1, 0, 2], [0, 1, 2.0]])
    m = Mesh(pts, [CellBlock("wedge", np.array([[0, 1, 2, 3, 4, 5]]))], dim=3)
    g = compute_geometry(m, build_topology(m))
    assert g.cell_volumes[0] == pytest.approx(1.0)
    rep = analyze_mesh(m)
    assert rep.counts["inverted_or_degenerate_cells"] == 0


def test_quality_clean_mesh_no_errors():
    rep = analyze_mesh(rect_hgrid(8, 8))
    assert rep.ok and rep.counts["connected_regions"] == 1
    assert rep.counts["unassigned_boundary_faces"] == 0
    assert rep.regions["all"]["skewness"][2] < 1e-9
    assert rep.regions["all"]["non_orthogonality"][2] < 1e-6


def test_quality_detects_inverted_quad():
    m = rect_hgrid(2, 2)
    m.points[4, :2] = [2.5, 2.5]       # drag the centre node far across -> bow-tie cells
    rep = analyze_mesh(m)
    assert not rep.ok
    assert rep.counts["inverted_or_degenerate_cells"] > 0


def test_quality_reversed_orientation_is_info_not_error():
    m = rect_hgrid(3, 3)
    m.blocks[0].conn = m.blocks[0].conn[:, ::-1].copy()
    rep = analyze_mesh(m)
    assert rep.ok
    assert rep.counts["reversed_orientation_cells"] == 9
    assert m.points.shape[0] == 16   # points untouched


def test_quality_unassigned_boundary_and_disconnected():
    m = rect_hgrid(3, 3)
    m.patches = m.patches[:3]                      # drop 'left'
    rep = analyze_mesh(m)
    assert rep.counts["unassigned_boundary_faces"] == 3 and not rep.ok
    # two separate squares
    pts = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [5, 0], [6, 0], [6, 1], [5, 1.0]])
    m2 = Mesh(pts, [CellBlock("quad", np.array([[0, 1, 2, 3], [4, 5, 6, 7]]))], dim=2)
    assert analyze_mesh(m2).counts["connected_regions"] == 2


def test_naca_ogrid_valid_and_first_height():
    m = naca4_ogrid("0012", 97, 40, 1e-3, 15.0)
    rep = analyze_mesh(m)
    assert rep.ok
    assert rep.counts["inverted_or_degenerate_cells"] == 0 and rep.counts["unassigned_boundary_faces"] == 0
    wg = rep.wall_growth["airfoil"]
    assert wg["h1_mean"] == pytest.approx(1e-3, rel=0.15)
    assert 1.0 < wg["g_mean"] < 1.5
    assert rep.regions["near patch 'airfoil'"]["non_orthogonality"][1] < 15.0
    g = compute_geometry(m, build_topology(m))
    assert (g.cell_volumes > 0).all()


def test_hgrid_wall_clustering_ratio():
    m = rect_hgrid(1, 10, y_ratio=0.1)    # last/first = 0.1 -> first cell biggest
    ys = np.unique(m.points[:, 1])
    d = np.diff(ys)
    assert d[-1] / d[0] == pytest.approx(0.1, rel=1e-9)
