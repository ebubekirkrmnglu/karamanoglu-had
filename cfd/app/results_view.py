"""Flow visualisation of a finished 2-D run (Fluent "Graphics": Contours, Pathlines, Streamlines, Vectors).

Rendering follows the way commercial post-processors draw cell-centred finite-volume results:
- cell values are interpolated to the mesh NODES (inverse-distance weighting of the cells around a node; velocity is set to zero at
  no-slip wall nodes), and the field is drawn with Gouraud shading over a triangulation of the cells, so the colours vary smoothly
  across cells instead of one flat colour per cell ("Node Values" in Fluent);
- colormap: TURBO (Google's improved rainbow, perceptually smoother than "jet"), 'Banded' mode draws N discrete levels;
- streamlines / vectors / pathlines use the node field interpolated linearly on the triangles (inside the airfoil there are no
  triangles, so lines stop at the wall).
Only the cells inside the current view window (plus a margin) are processed, so a zoom around the airfoil stays fast on large meshes.
"""
from __future__ import annotations

import logging

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit,
                               QPushButton, QScrollArea, QSpinBox, QVBoxLayout, QWidget)

log = logging.getLogger("cfd.results")
CMAP = "turbo"

# field key -> (Fluent name, unit)
FIELD_INFO = {
    "static_pressure": ("Static Pressure", "Pa"),
    "dynamic_pressure": ("Dynamic Pressure", "Pa"),
    "total_pressure": ("Total Pressure", "Pa"),
    "pressure_coefficient": ("Pressure Coefficient", "-"),
    "velocity_magnitude": ("Velocity Magnitude", "m/s"),
    "x_velocity": ("X Velocity", "m/s"),
    "y_velocity": ("Y Velocity", "m/s"),
    "vorticity": ("Vorticity Magnitude", "1/s"),
    "k": ("Turbulent Kinetic Energy (k)", "m²/s²"),
    "epsilon": ("Turbulent Dissipation Rate (ε)", "m²/s³"),
    "omega": ("Specific Dissipation Rate (ω)", "1/s"),
    "nuTilde": ("Modified Turbulent Viscosity (ν̃)", "m²/s"),
    "viscosity_ratio": ("Turbulent Viscosity Ratio (μt/μ)", "-"),
    "wall_distance": ("Wall Distance", "m"),
}


def triangulate_cells(mesh):
    """Triangles over the mesh nodes (fan split of each polygon) and, per triangle, the cell index it came from."""
    tris, owner = [], []
    c0 = 0
    for b in mesh.blocks:
        conn = b.conn
        n, k = conn.shape
        ids = np.arange(c0, c0 + n)
        for j in range(1, k - 1):
            tris.append(np.stack([conn[:, 0], conn[:, j], conn[:, j + 1]], axis=1))
            owner.append(ids)
        c0 += n
    return np.concatenate(tris), np.concatenate(owner)


def cells_to_nodes(mesh, cell_values: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Inverse-distance-weighted average of the cells sharing each node."""
    npts = len(mesh.points)
    acc = np.zeros(npts)
    wsum = np.zeros(npts)
    c0 = 0
    for b in mesh.blocks:
        conn = b.conn
        n = conn.shape[0]
        cc = centers[c0:c0 + n]
        val = cell_values[c0:c0 + n]
        for j in range(conn.shape[1]):
            nd = conn[:, j]
            d = np.linalg.norm(mesh.points[nd, :2] - cc[:, :2], axis=1)
            w = 1.0 / np.maximum(d, 1e-300)
            acc += np.bincount(nd, weights=w * val, minlength=npts)
            wsum += np.bincount(nd, weights=w, minlength=npts)
        c0 += n
    out = np.zeros(npts)
    ok = wsum > 0
    out[ok] = acc[ok] / wsum[ok]
    return out


def chain_segments(segs: np.ndarray) -> list[np.ndarray]:
    """Join 2-node boundary segments (node index pairs) into ordered polylines."""
    from collections import defaultdict
    adj = defaultdict(list)
    for a, b in segs:
        adj[a].append(b)
        adj[b].append(a)
    seen, loops = set(), []
    for start in list(adj):
        if start in seen:
            continue
        loop = [start]
        seen.add(start)
        prev, cur = None, start
        while True:
            nxt = [n for n in adj[cur] if n != prev and n not in seen]
            if not nxt:
                break
            prev, cur = cur, nxt[0]
            loop.append(cur)
            seen.add(cur)
        loops.append(np.array(loop))
    return loops


class FlowData:
    """Node-interpolated fields of one solution, built lazily."""

    def __init__(self, mesh, result: dict, rho: float, mu: float, u_ref: float, wall_patches: list[str]):
        self.mesh, self.rho, self.mu, self.u_ref = mesh, rho, mu, max(u_ref, 1e-12)
        self.res = result
        self.pts = mesh.points[:, :2]
        self.tris, self.owner = triangulate_cells(mesh)
        self.centers = np.concatenate([mesh.points[b.conn].mean(axis=1) for b in mesh.blocks])
        self.wall_nodes = np.unique(np.concatenate([b.conn.ravel() for p in mesh.patches if p.name in wall_patches
                                                    for b in p.blocks])) if wall_patches else np.zeros(0, int)
        self.wall_loops = []
        for p in mesh.patches:
            if p.name in wall_patches:
                segs = np.concatenate([b.conn[:, :2] for b in p.blocks])
                self.wall_loops += chain_segments(segs)
        self._node: dict[str, np.ndarray] = {}

    def available(self) -> list[str]:
        r = self.res
        keys = ["static_pressure", "dynamic_pressure", "total_pressure", "pressure_coefficient", "velocity_magnitude", "x_velocity",
                "y_velocity", "vorticity"]
        for k in ("k", "epsilon", "omega", "nuTilde"):
            if k in r:
                keys.append(k)
        if "mu_t" in r:
            keys.append("viscosity_ratio")
        if "wall_distance" in r:
            keys.append("wall_distance")
        return keys

    def cell_field(self, key: str) -> np.ndarray:
        r = self.res
        u, v, p = r["u"], r["v"], r["p"]
        q = 0.5 * self.rho * (u * u + v * v)
        return {"static_pressure": lambda: p, "dynamic_pressure": lambda: q, "total_pressure": lambda: p + q,
                "pressure_coefficient": lambda: p / (0.5 * self.rho * self.u_ref ** 2),
                "velocity_magnitude": lambda: np.hypot(u, v), "x_velocity": lambda: u, "y_velocity": lambda: v,
                "viscosity_ratio": lambda: r["mu_t"] / self.mu}.get(key, lambda: r[key])()

    def node(self, key: str) -> np.ndarray:
        if key in self._node:
            return self._node[key]
        if key == "velocity_magnitude":
            val = np.hypot(self.node("x_velocity"), self.node("y_velocity"))
        elif key == "dynamic_pressure":
            val = 0.5 * self.rho * self.node("velocity_magnitude") ** 2
        elif key == "total_pressure":
            val = self.node("static_pressure") + self.node("dynamic_pressure")
        elif key == "vorticity":
            val = self._vorticity()
        else:
            val = cells_to_nodes(self.mesh, self.cell_field(key), self.centers)
            if key in ("x_velocity", "y_velocity") and len(self.wall_nodes):
                val[self.wall_nodes] = 0.0                    # no-slip
            if key in ("k", "nuTilde", "viscosity_ratio", "wall_distance") and len(self.wall_nodes):
                val[self.wall_nodes] = 0.0
        self._node[key] = val
        return val

    def _vorticity(self) -> np.ndarray:
        """|dv/dx - du/dy| from the linear node fields (per-triangle gradient, area-averaged to nodes)."""
        u, v = self.node("x_velocity"), self.node("y_velocity")
        t = self.tris
        x, y = self.pts[t, 0], self.pts[t, 1]
        a2 = (x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0])
        a2 = np.where(np.abs(a2) < 1e-300, 1e-300, a2)

        def grad(f):
            fv = f[t]
            gx = ((fv[:, 1] - fv[:, 0]) * (y[:, 2] - y[:, 0]) - (fv[:, 2] - fv[:, 0]) * (y[:, 1] - y[:, 0])) / a2
            gy = ((fv[:, 2] - fv[:, 0]) * (x[:, 1] - x[:, 0]) - (fv[:, 1] - fv[:, 0]) * (x[:, 2] - x[:, 0])) / a2
            return gx, gy
        vx, _ = grad(v)
        _, uy = grad(u)
        w = np.abs(vx - uy) * np.abs(a2)
        n = len(self.pts)
        acc = sum(np.bincount(t[:, j], weights=w, minlength=n) for j in range(3))
        ws = sum(np.bincount(t[:, j], weights=np.abs(a2), minlength=n) for j in range(3))
        return np.where(ws > 0, acc / np.maximum(ws, 1e-300), 0.0)

    def airfoil_box(self, mx: float = 0.6, my: float = 0.45):
        if not len(self.wall_nodes):
            lo, hi = self.pts.min(axis=0), self.pts.max(axis=0)
            return lo[0], hi[0], lo[1], hi[1]
        w = self.pts[self.wall_nodes]
        lo, hi = w.min(axis=0), w.max(axis=0)
        c = max(hi[0] - lo[0], 1e-12)
        return lo[0] - mx * c, hi[0] + mx * c, 0.5 * (lo[1] + hi[1]) - my * c, 0.5 * (lo[1] + hi[1]) + my * c

    def crop(self, box, margin: float = 0.02):
        """Triangles whose bounding box intersects the (slightly enlarged) view box."""
        x0, x1, y0, y1 = box
        dx, dy = (x1 - x0) * margin, (y1 - y0) * margin
        tx, ty = self.pts[self.tris, 0], self.pts[self.tris, 1]
        m = (tx.max(axis=1) >= x0 - dx) & (tx.min(axis=1) <= x1 + dx) & (ty.max(axis=1) >= y0 - dy) & (ty.min(axis=1) <= y1 + dy)
        return self.tris[m]


class ResultsTab(QWidget):
    """Right-hand 'Sonuçlar' tab: controls + Matplotlib canvas."""

    def __init__(self, parent=None):
        super().__init__(parent)
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
        from matplotlib.figure import Figure
        self.data: FlowData | None = None
        self.fig = Figure(figsize=(8, 6), facecolor="white")
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        ctl = QWidget()
        cl = QVBoxLayout(ctl)
        cl.setContentsMargins(4, 4, 4, 4)
        sa = QScrollArea()
        sa.setWidgetResizable(True)
        sa.setWidget(ctl)
        sa.setMinimumWidth(290)
        sa.setMaximumWidth(340)
        lay.addWidget(sa)
        right = QVBoxLayout()
        right.addWidget(self.toolbar)
        right.addWidget(self.canvas, 1)
        lay.addLayout(right, 1)

        g = QGroupBox("Graphics")
        f = QFormLayout(g)
        self.cb_kind = QComboBox()
        for k, t in (("contours", "Contours (kontur)"), ("streamlines", "Streamlines (akım çizgileri)"),
                     ("pathlines", "Pathlines (parçacık yörüngeleri)"), ("vectors", "Velocity Vectors (hız vektörleri)")):
            self.cb_kind.addItem(t, k)
        f.addRow("Tür", self.cb_kind)
        self.cb_field = QComboBox()
        f.addRow("Contours of", self.cb_field)
        self.cb_color = QComboBox()
        f.addRow("Colored by (çizgi/vektör)", self.cb_color)
        cl.addWidget(g)

        g = QGroupBox("Kontur seçenekleri")
        f = QFormLayout(g)
        self.cb_style = QComboBox()
        self.cb_style.addItem("Smooth (yumuşak geçiş, Node Values)", "smooth")
        self.cb_style.addItem("Banded (seviyeli)", "banded")
        f.addRow("Görünüm", self.cb_style)
        self.sp_levels = QSpinBox()
        self.sp_levels.setRange(4, 200)
        self.sp_levels.setValue(20)
        f.addRow("Levels (seviye)", self.sp_levels)
        self.ck_lines = QCheckBox("Kontur çizgilerini göster")
        f.addRow(self.ck_lines)
        self.ck_edges = QCheckBox("Mesh kenarlarını göster")
        f.addRow(self.ck_edges)
        self.ck_bg = QCheckBox("Çizgi/vektörlerin arkasında kontur")
        self.ck_bg.setChecked(True)
        f.addRow(self.ck_bg)
        self.ed_min, self.ed_max = QLineEdit(), QLineEdit()
        self.ed_min.setPlaceholderText("otomatik")
        self.ed_max.setPlaceholderText("otomatik")
        f.addRow("Min", self.ed_min)
        f.addRow("Max", self.ed_max)
        cl.addWidget(g)

        g = QGroupBox("Çizgi / vektör seçenekleri")
        f = QFormLayout(g)
        self.sp_nseed = QSpinBox()
        self.sp_nseed.setRange(5, 400)
        self.sp_nseed.setValue(45)
        f.addRow("Pathline sayısı", self.sp_nseed)
        self.sp_density = QDoubleSpinBox()
        self.sp_density.setRange(0.3, 6.0)
        self.sp_density.setSingleStep(0.25)
        self.sp_density.setValue(1.6)
        f.addRow("Streamline yoğunluğu", self.sp_density)
        self.sp_vec = QSpinBox()
        self.sp_vec.setRange(10, 150)
        self.sp_vec.setValue(45)
        f.addRow("Vektör ızgarası", self.sp_vec)
        cl.addWidget(g)

        g = QGroupBox("Görünüm alanı")
        f = QFormLayout(g)
        self.cb_view = QComboBox()
        self.cb_view.addItem("Kanat çevresi", "airfoil")
        self.cb_view.addItem("Kanat - yakın (ön kenar dahil)", "close")
        self.cb_view.addItem("Tüm alan", "all")
        self.cb_view.addItem("Mevcut yakınlaştırma (araç çubuğu ile)", "current")
        f.addRow(self.cb_view)
        cl.addWidget(g)

        self.bt_draw = QPushButton("Display (çiz)")
        self.bt_draw.setStyleSheet("font-weight: bold; padding: 6px;")
        cl.addWidget(self.bt_draw)
        self.info = QLabel("Çözüm yüklenmedi. Bir çözüm bitince alanlar burada görünür.")
        self.info.setWordWrap(True)
        cl.addWidget(self.info)
        cl.addStretch(1)
        self.bt_draw.clicked.connect(self.draw)
        # zoom / pan with the toolbar: the picture is recomputed for the new view (otherwise the image computed for the previous
        # view is only magnified and its pixels show up as "steps" along the wall)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(300)
        self._timer.timeout.connect(self._redraw_view)
        self._drawing = False
        # zoom history (each zoom redraws the figure, which empties Matplotlib's own back/forward stack)
        self._views: list[tuple] = []
        self._vi = -1
        self._forced_box = None
        self._nav_push = False
        for name, slot in (("home", self._nav_home), ("back", self._nav_back), ("forward", self._nav_forward)):
            act = self.toolbar._actions.get(name)
            if act is not None:
                try:
                    act.triggered.disconnect()
                except (RuntimeError, TypeError):
                    pass
                act.triggered.connect(slot)
        self._update_nav()
        self.cb_kind.currentIndexChanged.connect(self._kind_changed)
        self._kind_changed()
        self._empty()

    # ----------------------------------------------------------------- data
    def _empty(self):
        self.fig.clear()
        ax = self.fig.add_subplot(111)
        ax.axis("off")
        ax.text(0.5, 0.5, "Çözüm yok\n\nÖnceki bir çözümü açmak için: File > Load solution (result.npz)\n"
                "veya çözümle birlikte kaydedilmiş bir case: File > Open case", ha="center", va="center", color="#888888", fontsize=12, transform=ax.transAxes)
        self.canvas.draw_idle()

    def set_solution(self, mesh, result: dict, rho: float, mu: float, u_ref: float, wall_patches: list[str]):
        if mesh is None or mesh.dim != 2:
            self.data = None
            self.info.setText("Akış görüntüleme şu an 2-B çözümler için. 3-B sonuçlar Mesh görünümünde (PyVista) gösterilir.")
            self._empty()
            return
        self.data = FlowData(mesh, result, rho, mu, u_ref, wall_patches)
        keep_f, keep_c = self.cb_field.currentData(), self.cb_color.currentData()
        for cb in (self.cb_field, self.cb_color):
            cb.blockSignals(True)
            cb.clear()
            for k in self.data.available():
                cb.addItem(FIELD_INFO[k][0], k)
            cb.blockSignals(False)
        from .solver_panel import set_combo_data
        set_combo_data(self.cb_field, keep_f or "static_pressure")
        set_combo_data(self.cb_color, keep_c or "velocity_magnitude")
        self.info.setText(f"ρ = {rho:g} kg/m³, U_ref = {u_ref:g} m/s. Basınçlar gauge (operating pressure'a göre).\n"
                          "Hücre değerleri düğümlere ağırlıklı ortalama ile aktarılıp yumuşak gölgelendirilir (Fluent 'Node Values').")
        self.draw()

    def _kind_changed(self):
        k = self.cb_kind.currentData()
        self.cb_color.setEnabled(k != "contours")
        self.ck_bg.setEnabled(k != "contours")
        self.ck_bg.setChecked(k == "streamlines")      # Fluent look: black streamlines over contours; pathlines/vectors coloured on white

    # ----------------------------------------------------------------- drawing
    def _box(self):
        d = self.data
        mode = self.cb_view.currentData()
        if mode == "current" and getattr(self, "_ax", None) is not None:
            ax = self._ax
            x0, x1 = ax.get_xlim()
            y0, y1 = ax.get_ylim()
            return x0, x1, y0, y1
        if mode == "all":
            lo, hi = d.pts.min(axis=0), d.pts.max(axis=0)
            return lo[0], hi[0], lo[1], hi[1]
        if mode == "close":
            return d.airfoil_box(0.25, 0.25)
        return d.airfoil_box()

    def _range(self, vals):
        lo, hi = float(np.nanmin(vals)), float(np.nanmax(vals))
        try:
            lo = float(self.ed_min.text())
        except ValueError:
            pass
        try:
            hi = float(self.ed_max.text())
        except ValueError:
            pass
        if hi <= lo:
            hi = lo + max(abs(lo), 1.0) * 1e-6
        return lo, hi

    AX_RECT = (0.17, 0.04, 0.80, 0.92)

    def _fit_box(self, box):
        """Enlarge the view box so that it has the aspect ratio of the plot area (the image then fills it completely)."""
        x0, x1, y0, y1 = box
        w, h = self.fig.get_size_inches()
        r = (h * self.AX_RECT[3]) / (w * self.AX_RECT[2])
        bw, bh = x1 - x0, y1 - y0
        if bh / bw < r:
            c, bh = 0.5 * (y0 + y1), bw * r
            y0, y1 = c - 0.5 * bh, c + 0.5 * bh
        else:
            c, bw = 0.5 * (x0 + x1), bh / r
            x0, x1 = c - 0.5 * bw, c + 0.5 * bw
        return x0, x1, y0, y1

    def _raster(self, tri, finder, key, box, nx):
        import matplotlib.tri as mtri
        x0, x1, y0, y1 = box
        ny = max(20, int(round(nx * (y1 - y0) / (x1 - x0))))
        xs, ys = np.linspace(x0, x1, nx), np.linspace(y0, y1, ny)
        X, Y = np.meshgrid(xs, ys)
        Z = mtri.LinearTriInterpolator(tri, self.data.node(key), trifinder=finder)(X, Y)
        return xs, ys, X, Y, np.ma.masked_invalid(np.ma.filled(Z, np.nan))

    def _on_limits(self, _ax=None):
        if not self._drawing:
            self._timer.start()

    def _redraw_view(self):
        if self.data is None or getattr(self, "_ax", None) is None:
            return
        self.cb_view.blockSignals(True)
        self.cb_view.setCurrentIndex(self.cb_view.findData("current"))
        self.cb_view.blockSignals(False)
        self._nav_push = True                           # a zoom / pan: new entry in the view history
        self.draw(keep_history=True)

    # -- back / forward / home through the views drawn so far
    def _update_nav(self):
        acts = getattr(self.toolbar, "_actions", {})
        if "back" in acts:
            acts["back"].setEnabled(self._vi > 0)
        if "forward" in acts:
            acts["forward"].setEnabled(0 <= self._vi < len(self._views) - 1)
        if "home" in acts:
            acts["home"].setEnabled(len(self._views) > 0)

    def _goto_view(self, i: int):
        if self.data is None or not (0 <= i < len(self._views)):
            return
        self._vi = i
        self._forced_box = self._views[i]
        self.draw(keep_history=True)
        self._forced_box = None
        self._update_nav()

    def _nav_back(self, *_):
        self._goto_view(self._vi - 1)

    def _nav_forward(self, *_):
        self._goto_view(self._vi + 1)

    def _nav_home(self, *_):
        self._goto_view(0)

    def draw(self, keep_history: bool = False):
        if self.data is None:
            return
        self._drawing = True
        self._drawn_box = None
        try:
            self._draw()
        finally:
            self._drawing = False
        box = getattr(self, "_drawn_box", None)
        if box is not None:
            if not keep_history:                         # 'Display': this view is the new home
                self._views, self._vi = [box], 0
            elif self._nav_push:
                self._views = self._views[: self._vi + 1] + [box]
                self._vi = len(self._views) - 1
        self._nav_push = False
        self._update_nav()

    def _draw(self):
        import matplotlib.tri as mtri
        from matplotlib import colormaps
        from matplotlib.colors import BoundaryNorm, Normalize
        d = self.data
        box = self._fit_box(self._forced_box if self._forced_box is not None else self._box())
        x0, x1, y0, y1 = box
        tris = d.crop(box)
        if len(tris) == 0:
            self.info.setText("Görünüm alanında hücre yok.")
            return
        self._drawn_box = box
        tri = mtri.Triangulation(d.pts[:, 0], d.pts[:, 1], tris)
        finder = tri.get_trifinder()
        kind = self.cb_kind.currentData()
        fkey = self.cb_field.currentData() or "static_pressure"
        ckey = self.cb_color.currentData() or "velocity_magnitude"
        self.fig.clear()
        ax = self.fig.add_axes(self.AX_RECT)            # layout like Fluent: colour bar on the left, field name above it
        cax = self.fig.add_axes([0.04, 0.12, 0.025, 0.70])
        self._ax = ax
        ax.set_facecolor("white")
        cmap = colormaps[CMAP].with_extremes(bad=(1, 1, 1, 0))
        nx = int(max(600, min(2400, self.fig.get_size_inches()[0] * self.fig.dpi * self.AX_RECT[2] * 1.5)))
        bar_key, mappable, norm = None, None, None
        if kind == "contours" or self.ck_bg.isChecked():
            bar_key = fkey if kind == "contours" else ckey
            xs, ys, X, Y, Z = self._raster(tri, finder, bar_key, box, nx)
            lo, hi = self._range(Z.compressed()) if Z.count() else (0.0, 1.0)
            if self.cb_style.currentData() == "banded":
                lev = np.linspace(lo, hi, self.sp_levels.value() + 1)
                norm = BoundaryNorm(lev, cmap.N, extend="both")
            else:
                norm = Normalize(lo, hi)
            mappable = ax.imshow(Z, extent=(x0, x1, y0, y1), origin="lower", cmap=cmap, norm=norm, interpolation="bilinear",
                                 alpha=1.0 if kind == "contours" else 0.55, zorder=1)
            if self.ck_lines.isChecked():
                ax.contour(X, Y, Z, levels=np.linspace(lo, hi, self.sp_levels.value() + 1), colors="k", linewidths=0.35, alpha=0.6, zorder=2)
        if self.ck_edges.isChecked():
            self._draw_edges(ax, box)
        if kind in ("streamlines", "pathlines", "vectors"):
            m2 = self._lines(ax, tri, finder, kind, ckey, box, mappable is None)
            if mappable is None:
                mappable, bar_key = m2, ckey
        for loop in d.wall_loops:                       # body: white with a thin outline (as in Fluent)
            xy = d.pts[loop]
            ax.fill(xy[:, 0], xy[:, 1], color="white", zorder=5)
            ax.plot(np.r_[xy[:, 0], xy[0, 0]], np.r_[xy[:, 1], xy[0, 1]], color="#555555", lw=0.6, zorder=6)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        if mappable is not None and bar_key:
            from matplotlib.ticker import FormatStrFormatter
            from matplotlib.cm import ScalarMappable
            if norm is not None:                         # full-strength colours in the bar even if the image is translucent
                cb = self.fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax)
            else:
                cb = self.fig.colorbar(mappable, cax=cax)
            vmin, vmax = mappable.get_clim() if norm is None else (norm.vmin, norm.vmax)
            cb.set_ticks(np.linspace(vmin, vmax, 11))
            cb.ax.yaxis.set_major_formatter(FormatStrFormatter("%.2e"))
            cb.ax.tick_params(labelsize=7)
            name, unit = FIELD_INFO[bar_key]
            title = {"contours": "contour-1", "streamlines": "streamline-1", "pathlines": "pathlines-1", "vectors": "vector-1"}[kind]
            self.fig.text(0.02, 0.96, f"{title}\n{name}", fontsize=8, va="top")
            self.fig.text(0.02, 0.10, f"[{unit}]", fontsize=8, va="top")
        else:
            cax.set_visible(False)
        ax.callbacks.connect("xlim_changed", self._on_limits)
        ax.callbacks.connect("ylim_changed", self._on_limits)
        self.canvas.draw_idle()

    def _draw_edges(self, ax, box):
        """Cell outlines (polygons, not the triangles used for shading) inside the view."""
        from matplotlib.collections import LineCollection
        d = self.data
        x0, x1, y0, y1 = box
        segs = []
        for b in d.mesh.blocks:
            P = d.pts[b.conn]                                       # (n, k, 2)
            c = P.mean(axis=1)
            m = (c[:, 0] >= x0) & (c[:, 0] <= x1) & (c[:, 1] >= y0) & (c[:, 1] <= y1)
            P = P[m]
            for j in range(P.shape[1]):
                segs.append(np.stack([P[:, j], P[:, (j + 1) % P.shape[1]]], axis=1))
        if segs:
            ax.add_collection(LineCollection(np.concatenate(segs), colors="#333333", linewidths=0.15, alpha=0.6, zorder=4))

    def _interp_grid(self, tri, box, n_long=420, finder=None):
        """Velocity and colour field on a regular grid over the view (NaN inside the body / outside the mesh)."""
        import matplotlib.tri as mtri
        d = self.data
        x0, x1, y0, y1 = box
        nx = n_long
        ny = max(20, int(round(n_long * (y1 - y0) / max(x1 - x0, 1e-12))))
        xs, ys = np.linspace(x0, x1, nx), np.linspace(y0, y1, ny)
        X, Y = np.meshgrid(xs, ys)
        finder = finder or tri.get_trifinder()
        out = {}
        for k in ("x_velocity", "y_velocity"):
            it = mtri.LinearTriInterpolator(tri, d.node(k), trifinder=finder)
            out[k] = np.ma.filled(it(X, Y), np.nan)
        return xs, ys, X, Y, out, finder

    def _lines(self, ax, tri, finder, kind, ckey, box, colored_alone):
        import matplotlib.tri as mtri
        from matplotlib.collections import LineCollection
        d = self.data
        xs, ys, X, Y, g, finder = self._interp_grid(tri, box, 420 if kind != "vectors" else 400, finder)
        U, V = g["x_velocity"], g["y_velocity"]
        cz = np.ma.filled(mtri.LinearTriInterpolator(tri, d.node(ckey), trifinder=finder)(X, Y), np.nan)
        lo, hi = self._range(cz[np.isfinite(cz)]) if np.isfinite(cz).any() else (0, 1)
        if kind == "streamlines":
            col = np.nan_to_num(cz, nan=lo) if colored_alone else "black"
            sp = ax.streamplot(xs, ys, np.nan_to_num(U), np.nan_to_num(V), density=self.sp_density.value(), color=col,
                               cmap=CMAP if colored_alone else None, norm=None, linewidth=0.7, arrowsize=0.7, zorder=3)
            if colored_alone:
                sp.lines.set_clim(lo, hi)
                return sp.lines
            return None
        if kind == "vectors":
            n = self.sp_vec.value()
            sx = max(1, len(xs) // n)
            Uq, Vq = U[::sx, ::sx], V[::sx, ::sx]
            Cq = cz[::sx, ::sx]
            mag = np.hypot(Uq, Vq)
            ok = np.isfinite(mag)
            q = ax.quiver(X[::sx, ::sx][ok], Y[::sx, ::sx][ok], (Uq / np.maximum(mag, 1e-30))[ok], (Vq / np.maximum(mag, 1e-30))[ok],
                          Cq[ok], cmap=CMAP, clim=(lo, hi), angles="xy", scale_units="width", scale=n * 1.15, width=0.0022, zorder=3)
            return q
        # pathlines: particles released from a rake upstream of the body, integrated with RK2 on the grid field
        from scipy.interpolate import RegularGridInterpolator
        fu = RegularGridInterpolator((ys, xs), U, bounds_error=False, fill_value=np.nan)
        fv = RegularGridInterpolator((ys, xs), V, bounds_error=False, fill_value=np.nan)
        fc = RegularGridInterpolator((ys, xs), cz, bounds_error=False, fill_value=np.nan)
        x0, x1, y0, y1 = box
        ns = self.sp_nseed.value()
        P = np.stack([np.full(ns, x0 + 0.01 * (x1 - x0)), np.linspace(y0 + 0.03 * (y1 - y0), y1 - 0.03 * (y1 - y0), ns)], axis=1)
        h = (x1 - x0) / 700.0
        alive = np.ones(ns, bool)
        segs, cols = [], []
        for _ in range(4000):
            if not alive.any():
                break
            q = P[alive][:, ::-1]
            u1, v1 = fu(q), fv(q)
            s1 = np.hypot(u1, v1)
            bad = ~np.isfinite(s1) | (s1 < 1e-9 * d.u_ref)
            dt = h / np.where(bad, 1.0, s1)
            mid = P[alive] + 0.5 * dt[:, None] * np.stack([u1, v1], axis=1)
            u2, v2 = fu(mid[:, ::-1]), fv(mid[:, ::-1])
            new = P[alive] + dt[:, None] * np.stack([u2, v2], axis=1)
            bad |= ~np.isfinite(new).all(axis=1)
            ok = ~bad
            idx = np.where(alive)[0]
            segs.append(np.stack([P[idx[ok]], new[ok]], axis=1))
            cols.append(fc(P[idx[ok]][:, ::-1]))
            P[idx[ok]] = new[ok]
            alive[idx[bad]] = False
            alive &= (P[:, 0] >= x0) & (P[:, 0] <= x1) & (P[:, 1] >= y0) & (P[:, 1] <= y1)
        if not segs:
            return None
        S = np.concatenate(segs)
        C = np.concatenate(cols)
        lc = LineCollection(S, cmap=CMAP, linewidths=1.1, zorder=3)
        lc.set_array(C)
        lc.set_clim(lo, hi)
        ax.add_collection(lc)
        return lc

    def save(self, path: str):
        self.fig.savefig(path, dpi=250, bbox_inches="tight")
