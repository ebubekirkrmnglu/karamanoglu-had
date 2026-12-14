"""Structured mesh generators (algebraic).

Known limitation (documented in docs/SUPPORT_MATRIX.md): the sharp trailing edge of an
O-grid is a topological singularity; the 1-2 cells touching it have high skewness.
A C-grid with wake refinement is planned.

* :func:`rect_hgrid`   - H-grid (quads) on a rectangle with wall-clustering options.
* :func:`naca4_ogrid`  - O-grid (quads) around a NACA 4-digit airfoil with controlled
                         first-cell height / growth rate and LE/TE clustering blend.

Not yet implemented (planned): C-grid, wake refinement, unstructured/prism meshing.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

from ..model import CellBlock, Mesh, Patch


def _stretch(n: int, ratio_ends: float = 1.0) -> np.ndarray:
    """n+1 points in [0,1]; ratio_ends = last/first spacing (1 = uniform)."""
    if abs(ratio_ends - 1.0) < 1e-12 or n == 1:
        return np.linspace(0, 1, n + 1)
    g = ratio_ends ** (1.0 / (n - 1))
    d = g ** np.arange(n)
    s = np.concatenate([[0.0], np.cumsum(d)])
    return s / s[-1]


def rect_hgrid(nx: int, ny: int, lx: float = 1.0, ly: float = 1.0, x0: float = 0.0, y0: float = 0.0,
               x_ratio: float = 1.0, y_ratio: float = 1.0, name: str = "hgrid",
               patch_names: tuple[str, str, str, str] = ("bottom", "right", "top", "left")) -> Mesh:
    """Quad H-grid. Patches (counter-clockwise): bottom, right, top, left."""
    if nx < 1 or ny < 1:
        raise ValueError("nx, ny must be >= 1")
    xs = x0 + lx * _stretch(nx, x_ratio)
    ys = y0 + ly * _stretch(ny, y_ratio)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    pts = np.stack([X.ravel(), Y.ravel()], axis=1)
    idx = lambda i, j: i * (ny + 1) + j
    ii, jj = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    ii, jj = ii.ravel(), jj.ravel()
    quads = np.stack([idx(ii, jj), idx(ii + 1, jj), idx(ii + 1, jj + 1), idx(ii, jj + 1)], axis=1)
    bottom = np.array([[idx(i, 0), idx(i + 1, 0)] for i in range(nx)])
    right = np.array([[idx(nx, j), idx(nx, j + 1)] for j in range(ny)])
    top = np.array([[idx(i + 1, ny), idx(i, ny)] for i in range(nx)])
    left = np.array([[idx(0, j + 1), idx(0, j)] for j in range(ny)])
    patches = [Patch(n, [CellBlock("line", c)]) for n, c in zip(patch_names, (bottom, right, top, left))]
    return Mesh(pts, [CellBlock("quad", quads)], patches, dim=2, name=name, source_format="generated:hgrid")


def naca4_coords(code: str, n_surface: int, clustering: float = 0.5, te_clustering: float | None = None) -> np.ndarray:
    """Closed (zero-thickness TE) NACA 4-digit contour, counter-clockwise, starting at the TE upper side.

    Returns (2*n_surface-... ) unique points: upper TE -> LE -> lower TE (TE point not repeated).
    ``clustering`` blends uniform (0) and cosine (1) chordwise spacing at the leading edge; ``te_clustering`` (default:
    same value) at the trailing edge. A fine leading edge matters for Spalart-Allmaras at incidence (suction peak).
    """
    if len(code) != 4 or not code.isdigit():
        raise ValueError("NACA code must be 4 digits, e.g. '0012'")
    m, p, t = int(code[0]) / 100.0, int(code[1]) / 10.0, int(code[2:]) / 100.0
    t_param = np.linspace(0.0, 1.0, n_surface)
    # convex combination of monotone maps: full cosine (LE+TE), half cosine (LE only), half sine (TE only), uniform
    cl = float(clustering)
    ct = cl if te_clustering is None else float(te_clustering)
    cb = min(cl, ct)
    x = (cb * 0.5 * (1 - np.cos(np.pi * t_param)) + (cl - cb) * (1 - np.cos(0.5 * np.pi * t_param))
         + (ct - cb) * np.sin(0.5 * np.pi * t_param) + (1 - cl - ct + cb) * t_param)
    yt = 5 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4)
    if m > 0 and p > 0:
        yc = np.where(x < p, m / p**2 * (2 * p * x - x**2), m / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * x - x**2))
        dyc = np.where(x < p, 2 * m / p**2 * (p - x), 2 * m / (1 - p) ** 2 * (p - x))
    else:
        yc, dyc = np.zeros_like(x), np.zeros_like(x)
    th = np.arctan(dyc)
    xu, yu = x - yt * np.sin(th), yc + yt * np.cos(th)
    xl, yl = x + yt * np.sin(th), yc - yt * np.cos(th)
    yu[-1] = yl[-1] = yc[-1]
    xu[-1] = xl[-1] = x[-1]
    # upper TE -> LE (reverse), then lower LE -> TE (skip duplicated LE, skip duplicated TE)
    upper = np.stack([xu[::-1], yu[::-1]], axis=1)
    lower = np.stack([xl[1:-1], yl[1:-1]], axis=1)
    return np.vstack([upper, lower])


def _growth_for_first_height(h1: float, length: float, n: int) -> float:
    if h1 * n >= length:
        return 1.0
    f = lambda g: h1 * (g**n - 1) / (g - 1) - length
    return brentq(f, 1.0 + 1e-9, 10.0)


def naca4_ogrid(code: str = "0012", n_surface: int = 129, n_normal: int = 60, first_height: float = 1e-3,
                radius: float = 20.0, clustering: float = 0.5, chord: float = 1.0, name: str | None = None,
                blend_exponent: float = 0.25, normal_smoothing: int = 10,
                far_uniformity: float = 0.6) -> Mesh:
    """O-grid around a NACA 4-digit airfoil. Patches: 'airfoil' (wall) and 'farfield'.

    ``first_height`` is the wall-normal size of the first cell layer (in chord units).
    Radial growth rate is solved so that ``n_normal`` layers span from the wall to the
    farfield circle of ``radius`` (measured from mid-chord).
    """
    surf = naca4_coords(code, n_surface, clustering) * chord
    ns = len(surf)
    centre = np.array([0.5 * chord, 0.0])
    rel = surf - centre
    ang = np.arctan2(rel[:, 1], rel[:, 0])
    # farfield point at the same polar angle (far_uniformity=0) or at an arc-length-uniform angle (=1)
    R = radius * chord
    th = np.unwrap(ang)
    th = th - th[0]
    if th[-1] < 0:
        th = -th
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(surf, axis=0), axis=1))])
    th_uniform = th[0] + (th[-1] - th[0]) * arc / arc[-1]
    th_far = (1 - far_uniformity) * th + far_uniformity * th_uniform + (ang[0])
    far = centre + R * np.stack([np.cos(th_far), np.sin(th_far)], axis=1)
    L = np.linalg.norm(far - surf, axis=1)
    g = _growth_for_first_height(first_height * chord, L.mean(), n_normal)
    s = (g ** np.arange(n_normal + 1) - 1) / (g**n_normal - 1) if g > 1 else np.linspace(0, 1, n_normal + 1)
    # outward unit normals of the closed contour (central differences -> bisector at LE/TE)
    tang = np.roll(surf, -1, axis=0) - np.roll(surf, 1, axis=0)          # contour runs counter-clockwise
    tang /= np.linalg.norm(tang, axis=1, keepdims=True)
    nrm = np.stack([tang[:, 1], -tang[:, 0]], axis=1)                    # rotate -90 deg -> outward
    for _ in range(max(0, int(normal_smoothing))):                       # smooth to avoid kinks
        nrm = 0.25 * np.roll(nrm, 1, axis=0) + 0.5 * nrm + 0.25 * np.roll(nrm, -1, axis=0)
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    # blend: wall-normal lines near the wall (orthogonality), radial lines towards the farfield
    b = (s ** blend_exponent)[None, :, None]
    near = surf[:, None, :] + nrm[:, None, :] * (s[None, :] * L[:, None])[:, :, None]
    radial = surf[:, None, :] + (far - surf)[:, None, :] * s[None, :, None]
    P = (1 - b) * near + b * radial                                       # (ns, nn+1, 2)
    pts = P.reshape(-1, 2)
    idx = lambda i, j: (i % ns) * (n_normal + 1) + j
    ii, jj = np.meshgrid(np.arange(ns), np.arange(n_normal), indexing="ij")
    ii, jj = ii.ravel(), jj.ravel()
    quads = np.stack([idx(ii, jj), idx(ii, jj + 1), idx(ii + 1, jj + 1), idx(ii + 1, jj)], axis=1)  # CCW
    wall = np.array([[idx(i + 1, 0), idx(i, 0)] for i in range(ns)])
    farf = np.array([[idx(i, n_normal), idx(i + 1, n_normal)] for i in range(ns)])
    mesh = Mesh(pts, [CellBlock("quad", quads)],
                [Patch("airfoil", [CellBlock("line", wall)]), Patch("farfield", [CellBlock("line", farf)])],
                dim=2, name=name or f"naca{code}_ogrid", source_format="generated:ogrid")
    mesh.notes.append(f"O-grid: {ns} surface cells x {n_normal} layers, growth rate {g:.4f}, first height {first_height} chord.")
    return mesh


def quads_to_triangles(mesh: Mesh, alternate: bool = True, name: str | None = None) -> Mesh:
    """Split every quad into two triangles (diagonal alternates if ``alternate``). Patches are kept unchanged."""
    if mesh.dim != 2 or any(b.type != "quad" for b in mesh.blocks):
        raise ValueError("quads_to_triangles needs a 2-D all-quad mesh")
    q = np.vstack([b.conn for b in mesh.blocks])
    k = np.arange(len(q))
    flip = (k % 2 == 1) if alternate else np.zeros(len(q), bool)
    a = np.where(flip[:, None], q[:, [1, 2, 3]], q[:, [0, 1, 2]])
    b = np.where(flip[:, None], q[:, [1, 3, 0]], q[:, [0, 2, 3]])
    tris = np.empty((2 * len(q), 3), dtype=np.int64)
    tris[0::2], tris[1::2] = a, b
    return Mesh(mesh.points.copy(), [CellBlock("triangle", tris)], list(mesh.patches), dim=2,
                name=name or mesh.name + "_tri", source_format="generated:tri")


def perturb_interior_nodes(mesh: Mesh, amplitude: float = 0.25, seed: int = 1, name: str | None = None) -> Mesh:
    """Randomly displace interior nodes by ``amplitude`` x (smallest local edge length) to create skewed,
    non-orthogonal cells. Boundary nodes (those on any patch) are not moved."""
    pts = mesh.points.copy()
    on_bnd = np.zeros(len(pts), bool)
    for p in mesh.patches:
        for b in p.blocks:
            on_bnd[b.conn.ravel()] = True
    h = np.full(len(pts), np.inf)
    for blk in mesh.blocks:
        c = blk.conn
        for i in range(c.shape[1]):
            e = np.linalg.norm(pts[c[:, i]] - pts[c[:, (i + 1) % c.shape[1]]], axis=1)
            np.minimum.at(h, c[:, i], e)
    rng = np.random.default_rng(seed)
    d = rng.uniform(-1, 1, size=(len(pts), 2)) * (amplitude * h)[:, None]
    d[on_bnd] = 0.0
    pts[:, :2] += d
    out = Mesh(pts, [CellBlock(b.type, b.conn.copy()) for b in mesh.blocks], list(mesh.patches), dim=2,
               name=name or mesh.name + "_perturbed", source_format="generated:perturbed")
    return out


def extrude_mesh(mesh: Mesh, nz: int = 2, depth: float = 1.0, front: str = "front", back: str = "back", name: str | None = None) -> Mesh:
    """Extrude a 2-D mesh of quads and/or triangles into a 3-D mesh of hexahedra and/or wedges (prisms).

    Cells are ordered layer-major (cell = layer*n2d + cell2d). Line patches become quad patches; ``front`` (z=0) and ``back`` (z=depth)
    patches are added (quads and triangles as in the base mesh)."""
    if mesh.dim != 2 or any(b.type not in ("quad", "triangle") for b in mesh.blocks):
        raise ValueError("extrude_mesh needs a 2-D mesh made of quads and/or triangles")
    n = mesh.n_points
    p2 = mesh.points
    z = np.linspace(0.0, depth, nz + 1)
    pts = np.vstack([np.column_stack([p2[:, 0], p2[:, 1], np.full(n, zk)]) for zk in z])
    blocks = []
    for k in range(nz):
        for b in mesh.blocks:
            blocks.append(CellBlock("hexahedron" if b.type == "quad" else "wedge", np.hstack([b.conn + k * n, b.conn + (k + 1) * n])))
    patches = []
    for p in mesh.patches:
        lines = np.vstack([b.conn for b in p.blocks])
        quads = np.vstack([np.column_stack([lines[:, 0] + k * n, lines[:, 1] + k * n, lines[:, 1] + (k + 1) * n, lines[:, 0] + (k + 1) * n])
                           for k in range(nz)])
        patches.append(Patch(p.name, [CellBlock("quad", quads)]))
    patches.append(Patch(front, [CellBlock(b.type, b.conn.copy()) for b in mesh.blocks]))
    patches.append(Patch(back, [CellBlock(b.type, b.conn + nz * n) for b in mesh.blocks]))
    return Mesh(pts, blocks, patches, dim=3, name=name or mesh.name + "_extruded", source_format="generated:extruded")


def extrude_quads(mesh: Mesh, nz: int = 2, depth: float = 1.0, front: str = "front", back: str = "back", name: str | None = None) -> Mesh:
    """Extrude a 2-D all-quad mesh into hexahedra (see :func:`extrude_mesh`)."""
    if any(b.type != "quad" for b in mesh.blocks):
        raise ValueError("extrude_quads needs a 2-D all-quad mesh")
    return extrude_mesh(mesh, nz, depth, front, back, name)


_HEX_TO_TETS = np.array([[0, 1, 2, 6], [0, 2, 3, 6], [0, 3, 7, 6], [0, 7, 4, 6], [0, 4, 5, 6], [0, 5, 1, 6]])


def hexes_to_tets(mesh: Mesh, name: str | None = None) -> Mesh:
    """Split every hexahedron of a structured-type mesh into 6 tetrahedra (conformal for translation-invariant grids);
    quad patches are split into 2 triangles consistent with the interior diagonals."""
    if mesh.dim != 3 or any(b.type != "hexahedron" for b in mesh.blocks):
        raise ValueError("hexes_to_tets needs an all-hexahedral 3-D mesh")
    hx = np.vstack([b.conn for b in mesh.blocks])
    tets = np.concatenate([hx[:, t] for t in _HEX_TO_TETS], axis=0)
    # cell order: tet j of hex i -> index j*nhex + i  (deterministic, documented)
    # boundary quads: split along the diagonal that the tets use. Build the set of all tet faces and keep triangles that lie on the boundary quads.
    tri_all = np.concatenate([tets[:, [0, 1, 2]], tets[:, [0, 1, 3]], tets[:, [1, 2, 3]], tets[:, [0, 2, 3]]])
    key = np.sort(tri_all, axis=1)
    patches = []
    qkeys = {}
    for p in mesh.patches:
        quads = np.vstack([b.conn for b in p.blocks])
        for q in quads:
            for tri in ((q[0], q[1], q[2]), (q[0], q[2], q[3]), (q[0], q[1], q[3]), (q[1], q[2], q[3])):
                qkeys.setdefault(tuple(sorted(tri)), p.name)
    uniq = {}
    for t in key:
        uniq[tuple(t)] = uniq.get(tuple(t), 0) + 1
    by_patch: dict[str, list] = {p.name: [] for p in mesh.patches}
    for tri, cnt in uniq.items():
        if cnt == 1 and tri in qkeys:                     # boundary triangle (belongs to exactly one tet) that lies in a patch quad
            by_patch[qkeys[tri]].append(tri)
    for p in mesh.patches:
        patches.append(Patch(p.name, [CellBlock("triangle", np.array(by_patch[p.name], dtype=np.int64))]))
    return Mesh(mesh.points.copy(), [CellBlock("tetra", tets)], patches, dim=3, name=name or mesh.name + "_tets", source_format="generated:tets")


def geometric_spacing(length: float, n: int, first: float) -> np.ndarray:
    """n+1 points on [0, length] with first spacing ``first`` and constant growth ratio (solved by bisection)."""
    if n < 1 or length <= 0 or first <= 0:
        raise ValueError("n >= 1, length > 0 and first > 0 required")
    if first * n >= length:
        return np.linspace(0.0, length, n + 1)
    lo, hi = 1.0 + 1e-12, 10.0
    for _ in range(200):
        g = 0.5 * (lo + hi)
        if first * (g**n - 1) / (g - 1) > length:
            hi = g
        else:
            lo = g
    g = 0.5 * (lo + hi)
    d = first * g ** np.arange(n)
    x = np.concatenate([[0.0], np.cumsum(d)])
    return x * (length / x[-1])


def flat_plate_grid(n_up: int = 24, n_plate: int = 96, ny: int = 80, first_height: float = 2e-6, dx_le: float = 5e-4,
                    x_up: float = 1.0 / 3.0, plate_length: float = 2.0, height: float = 1.0, name: str = "flat_plate") -> Mesh:
    """Quad grid of the NASA TMR 2-D zero-pressure-gradient flat plate: x in [-x_up, plate_length], y in [0, height].
    Patches: inlet (x=-x_up), symmetry (y=0, x<0), plate (y=0, 0<=x<=L), outlet (x=L), top (y=height).
    Spacing: geometric away from the leading edge (dx_le) in both directions, geometric from the wall (first_height)."""
    up = -geometric_spacing(x_up, n_up, dx_le)[::-1]
    pl = geometric_spacing(plate_length, n_plate, dx_le)
    xs = np.concatenate([up[:-1], pl])
    ys = geometric_spacing(height, ny, first_height)
    nxp = len(xs)
    X, Y = np.meshgrid(xs, ys)                       # (ny+1, nxp)
    pts = np.column_stack([X.ravel(), Y.ravel(), np.zeros(X.size)])
    idx = lambda i, j: j * nxp + i                   # noqa: E731
    I, J = np.meshgrid(np.arange(nxp - 1), np.arange(ny))
    I, J = I.ravel(), J.ravel()
    quads = np.column_stack([idx(I, J), idx(I + 1, J), idx(I + 1, J + 1), idx(I, J + 1)])
    bot = np.column_stack([idx(np.arange(nxp - 1), 0), idx(np.arange(1, nxp), 0)])
    n_sym = n_up
    patches = [Patch("inlet", [CellBlock("line", np.column_stack([idx(0, np.arange(1, ny + 1)), idx(0, np.arange(ny))]))]),
               Patch("symmetry", [CellBlock("line", bot[:n_sym])]),
               Patch("plate", [CellBlock("line", bot[n_sym:])]),
               Patch("outlet", [CellBlock("line", np.column_stack([idx(nxp - 1, np.arange(ny)), idx(nxp - 1, np.arange(1, ny + 1))]))]),
               Patch("top", [CellBlock("line", np.column_stack([idx(np.arange(1, nxp)[::-1], ny), idx(np.arange(nxp - 1)[::-1], ny)]))])]
    mesh = Mesh(pts, [CellBlock("quad", quads)], patches, dim=2, name=name, source_format="generated:flatplate")
    mesh.notes.append(f"Flat plate: {nxp - 1} x {ny} cells, first height {first_height:g} m, LE spacing {dx_le:g} m.")
    return mesh


def airfoil_cgrid(contour: np.ndarray, n_wake: int = 64, n_normal: int = 96, first_height: float = 1e-5, radius: float = 100.0,
                  wake_length: float = 100.0, wake_first_scale: float = 0.02, wake_first_max: float = 2e-3, far_uniformity: float = 1.0, blend_exponent: float = 1.0,
                  normal_smoothing: int = 5, blend_distance: float = 2.0, te_blend: float = 0.3, name: str = "airfoil_cgrid") -> Mesh:
    """Algebraic C-grid around a closed (sharp trailing edge) airfoil with a wake cut.

    ``contour``: (n, 2) airfoil points, counter-clockwise, starting at the trailing edge upper side, TE not repeated
    (the format of :func:`naca4_coords`); chord along x, TE at the largest x.
    Topology: inner grid line = lower wake (outlet -> TE) + airfoil (TE -> lower surface -> LE -> upper surface -> TE)
    + upper wake (TE -> outlet). The two wake rows share their nodes (the cut is interior, the mesh is conformal).
    Wall-normal lines (smoothed normals, geometric spacing from ``first_height``) blend into straight lines to the outer
    C boundary (semicircle of ``radius`` around the TE + straight lines y = +-radius to the outlet plane).
    Wake first-cell height grows smoothly with the distance dx from the TE: h1 (1 + xi^2/(1+xi)), xi = dx/wake_first_scale
    (quadratic, then linear), capped at wake_first_max.
    Patches: 'airfoil', 'farfield' (C boundary), 'outlet' (downstream plane x = x_TE + wake_length).
    """
    c = np.asarray(contour, float)
    te = c[0].copy()
    # airfoil part of the inner line: TE, lower surface (TE -> LE), upper surface (LE -> TE)
    air = np.vstack([te, c[::-1]])
    air[-1] = te
    ds_te = np.linalg.norm(air[1] - air[0])
    xw = te[0] + geometric_spacing(wake_length, n_wake, ds_te)          # TE ... outlet
    wake = np.column_stack([xw[1:], np.full(n_wake, te[1])])
    inner = np.vstack([wake[::-1], air, wake])
    Ni = len(inner)
    nw = n_wake
    ia0, ia1 = nw, nw + len(air) - 1                                     # TE indices (lower / upper side)
    # outward normals: rotate the tangent by +90 deg (inner line runs clockwise around the body)
    t = np.zeros_like(inner)
    ta = np.gradient(air, axis=0)                                        # airfoil only (one-sided at the two TE ends)
    t[ia0:ia1 + 1] = ta
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-300)
    n = np.column_stack([-t[:, 1], t[:, 0]])
    for _ in range(max(0, int(normal_smoothing))):                       # light smoothing on the airfoil; TE ends fixed
        nn = n.copy()
        nn[ia0 + 1:ia1] = 0.25 * n[ia0:ia1 - 1] + 0.5 * n[ia0 + 1:ia1] + 0.25 * n[ia0 + 2:ia1 + 1]
        n = nn / np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-300)
    # trailing-edge region: the normals of the aft airfoil turn smoothly to the vertical (w = ((x - x0)/te_blend)^2 over the
    # last te_blend of the chord) and the wake lines are exactly vertical. Grid lines then neither cross nor shear the wake
    # cells (a lean carried into the wake made thin wake cells highly skewed); the price is a small wall non-orthogonality
    # at the TE (= half the TE wedge angle, ~8 deg for NACA 0012).
    xte = te[0]
    x0 = xte - te_blend
    for lo, hi, sgn in ((ia0, ia0 + (ia1 - ia0) // 2, -1.0), (ia0 + (ia1 - ia0) // 2, ia1 + 1, 1.0)):
        x = inner[lo:hi, 0]
        w = np.clip((x - x0) / te_blend, 0.0, 1.0) ** 2
        v = (1 - w)[:, None] * n[lo:hi] + w[:, None] * np.array([0.0, sgn])
        n[lo:hi] = v / np.linalg.norm(v, axis=1, keepdims=True)
    n[:ia0] = (0.0, -1.0)
    n[ia1 + 1:] = (0.0, 1.0)
    # outer boundary
    R = radius
    outer = np.empty_like(inner)
    xo = te[0] + wake_length
    outer[:ia0] = np.column_stack([inner[:ia0, 0], np.full(ia0, te[1] - R)])
    outer[ia1 + 1:] = np.column_stack([inner[ia1 + 1:, 0], np.full(Ni - ia1 - 1, te[1] + R)])
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(air, axis=0), axis=1))])
    sa = arc / arc[-1]
    # polar angle seen from the TE (for a near-uniform spread), blended with the arc-length parameter
    phi_a = np.interp(sa, [0, 1], [-np.pi / 2, -np.pi / 2 - np.pi])                # arc-length uniform: -90 -> -270 deg
    phi_p = np.concatenate([[-np.pi / 2], -np.pi / 2 - np.pi * (np.arange(1, len(air) - 1) / (len(air) - 1)), [-1.5 * np.pi]])
    phi = (1 - far_uniformity) * phi_p + far_uniformity * phi_a
    outer[ia0:ia1 + 1] = te + R * np.column_stack([np.cos(phi), np.sin(phi)])
    # outer wake points: spacing continues the C-arc spacing at the TE (avoids slivers along the outer boundary)
    ds_out = max(R * abs(phi[1] - phi[0]), ds_te)
    xo_w = te[0] + geometric_spacing(wake_length, n_wake, min(ds_out, wake_length / n_wake))[1:]
    outer[:ia0, 0] = xo_w[::-1]
    outer[ia1 + 1:, 0] = xo_w
    # radial distribution per line
    h = np.full(Ni, first_height)
    dw = np.abs(inner[:, 0] - te[0])
    xi = dw / wake_first_scale                                           # quadratic near the TE, linear further downstream
    hw = np.minimum(first_height * (1.0 + xi**2 / (1.0 + xi)), max(wake_first_max, first_height))
    h[:ia0] = hw[:ia0]
    h[ia1 + 1:] = hw[ia1 + 1:]
    Lr = np.linalg.norm(outer - inner, axis=1)
    # one common wall-normal distribution D (first height h1) for every line, so that the j = const lines stay smooth;
    # in the wake the first layers are at least uniform with the local wake height: d_j = max(D_j, j h_i)
    D = geometric_spacing(R, n_normal, first_height)
    jj = np.arange(n_normal + 1)
    S = np.maximum(D[None, :], jj[None, :] * h[:, None])
    S = S / S[:, -1:]
    # blend: pure wall-normal lines near the body, straight lines to the outer boundary beyond blend_distance
    tt = np.clip(S * Lr[:, None] / blend_distance, 0.0, 1.0) ** blend_exponent
    b = 3 * tt**2 - 2 * tt**3
    near = inner[:, None, :] + n[:, None, :] * (S * Lr[:, None])[:, :, None]
    straight = inner[:, None, :] + (outer - inner)[:, None, :] * S[:, :, None]
    P = (1 - b[:, :, None]) * near + b[:, :, None] * straight          # (Ni, Nj+1, 2)
    # node numbering with the wake cut merged: node(i, 0) == node(Ni-1-i, 0) for the upper wake (and the upper TE)
    Nj = n_normal + 1
    nid = -np.ones((Ni, Nj), dtype=np.int64)
    pts = []
    for i in range(Ni):
        for j in range(Nj):
            if j == 0 and i >= ia1:
                nid[i, j] = nid[Ni - 1 - i, 0]
                continue
            nid[i, j] = len(pts)
            pts.append(P[i, j])
    pts = np.array(pts)
    I, J = np.meshgrid(np.arange(Ni - 1), np.arange(n_normal), indexing="ij")
    I, J = I.ravel(), J.ravel()
    quads = np.column_stack([nid[I, J], nid[I + 1, J], nid[I + 1, J + 1], nid[I, J + 1]])
    wall = np.column_stack([nid[ia0:ia1, 0], nid[ia0 + 1:ia1 + 1, 0]])
    far = np.column_stack([nid[1:, -1], nid[:-1, -1]])
    out = np.vstack([np.column_stack([nid[0, 1:], nid[0, :-1]]), np.column_stack([nid[-1, :-1], nid[-1, 1:]])])
    patches = [Patch("airfoil", [CellBlock("line", wall)]), Patch("farfield", [CellBlock("line", far)]), Patch("outlet", [CellBlock("line", out)])]
    mesh = Mesh(pts, [CellBlock("quad", quads)], patches, dim=2, name=name, source_format="generated:cgrid")
    mesh.notes.append(f"C-grid: {len(air) - 1} airfoil + 2x{n_wake} wake cells x {n_normal} layers, first height {first_height:g}, "
                      f"farfield radius {radius:g}, wake length {wake_length:g}.")
    return mesh


def naca4_cgrid(code: str = "0012", n_surface: int = 129, n_wake: int = 64, n_normal: int = 96, first_height: float = 1e-5,
                radius: float = 100.0, wake_length: float = 100.0, clustering: float = 1.0, te_clustering: float = 0.6, **kw) -> Mesh:
    """C-grid around a NACA 4-digit airfoil (chord 1, closed TE); see :func:`airfoil_cgrid`.
    Defaults: cosine clustering at the leading edge, milder at the trailing edge (keeps the TE/wake-cut cells healthy)."""
    return airfoil_cgrid(naca4_coords(code, n_surface, clustering, te_clustering), n_wake, n_normal, first_height, radius, wake_length,
                         name=kw.pop("name", f"naca{code}_cgrid"), **kw)
