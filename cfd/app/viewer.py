"""Visualization widget: PyVista/VTK (preferred) with a Matplotlib 2-D fallback."""
from __future__ import annotations

import logging
import os

import numpy as np
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from ..mesh.model import Mesh

log = logging.getLogger("cfd.viewer")
PALETTE = ["#d62728", "#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b", "#e377c2", "#17becf", "#bcbd22", "#7f7f7f"]


class ViewerWidget(QWidget):
    """Common API: set_mesh, set_field, set_show_edges, set_show_nodes, fit, screenshot."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.mesh: Mesh | None = None
        self.field: np.ndarray | None = None
        self.field_name = ""
        self.show_edges = True
        self.show_nodes = False
        self.clim: tuple[float, float] | None = None
        self.backend = "none"
        self.backend_note = ""
        self._cbar = None
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        want = os.environ.get("CFD_VIEWER", "auto").lower()
        self._pl = None
        if want in ("auto", "pyvista"):
            try:
                from pyvistaqt import QtInteractor
                self._pl = QtInteractor(self)
                lay.addWidget(self._pl)          # QtInteractor is itself the QWidget
                self.backend = "pyvista"
            except Exception as exc:
                log.warning("PyVista viewer unavailable (%s); using Matplotlib fallback.", exc)
                self.backend_note = f"PyVista başlatılamadı: {type(exc).__name__}: {exc}"
                self._pl = None
        if self._pl is None:
            from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
            from matplotlib.figure import Figure
            self._fig = Figure(figsize=(6, 5))
            self._ax = self._fig.add_subplot(111)
            self._canvas = FigureCanvasQTAgg(self._fig)
            lay.addWidget(NavigationToolbar2QT(self._canvas, self))
            lay.addWidget(self._canvas)
            self.backend = "matplotlib"
            self._msg = QLabel("")
            lay.addWidget(self._msg)

    # ------------------------------------------------------------------ API
    def set_mesh(self, mesh: Mesh | None):
        self.mesh, self.field = mesh, None
        self.refresh(reset_camera=True)

    def set_field(self, name: str, values: np.ndarray | None):
        self.field_name, self.field = name, values
        self.refresh()

    def set_show_edges(self, on: bool):
        self.show_edges = on
        self.refresh()

    def set_show_nodes(self, on: bool):
        self.show_nodes = on
        self.refresh()

    def set_clim(self, lo: float | None, hi: float | None):
        self.clim = None if lo is None or hi is None else (lo, hi)
        self.refresh()

    def fit(self):
        if self.backend == "pyvista":
            self._pl.reset_camera()
            self._pl.render()
        elif self.mesh is not None:
            self._ax.autoscale()
            self._canvas.draw_idle()

    def zoom_to_patch(self, name: str, margin: float = 0.15) -> None:
        """Zoom the view to the bounding box of a boundary patch (e.g. the airfoil)."""
        if self.mesh is None:
            return
        ids = np.unique(np.concatenate([b.conn.ravel() for b in self.mesh.patch(name).blocks]))
        pts = self.mesh.points[ids]
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        pad = margin * max(float((hi - lo).max()), 1e-12)
        lo, hi = lo - pad, hi + pad
        if self.backend == "pyvista":
            self._pl.reset_camera(bounds=[lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]])
            self._pl.render()
        else:
            self._ax.set_xlim(lo[0], hi[0])
            self._ax.set_ylim(lo[1], hi[1])
            self._canvas.draw_idle()

    def screenshot(self, path: str) -> None:
        if self.backend == "pyvista":
            self._pl.screenshot(path)
        else:
            self._fig.savefig(path, dpi=200)

    # ------------------------------------------------------------- rendering
    def refresh(self, reset_camera: bool = False):
        if self.backend == "pyvista":
            self._refresh_pv(reset_camera)
        else:
            self._refresh_mpl()

    def _refresh_pv(self, reset_camera: bool):
        from ..viz.pvconvert import mesh_to_grid, patches_to_polydata
        pl = self._pl
        pl.clear()
        try:
            for nm in list(pl.scalar_bars.keys()):
                pl.remove_scalar_bar(nm)
        except Exception:
            pass
        if self.mesh is None:
            return
        grid = mesh_to_grid(self.mesh)
        if self.field is not None and len(self.field) == grid.n_cells:
            grid.cell_data[self.field_name] = self.field
            kw = dict(scalars=self.field_name, cmap="turbo", show_edges=self.show_edges, edge_color="#444444", line_width=0.5)
            if self.clim:
                kw["clim"] = self.clim
            pl.add_mesh(grid, **kw)
        else:
            pl.add_mesh(grid, color="#dfe7ef", show_edges=self.show_edges, edge_color="#7a8794", line_width=0.5)
            for k, (name, pd) in enumerate(patches_to_polydata(self.mesh).items()):
                pl.add_mesh(pd, color=PALETTE[k % len(PALETTE)], line_width=3, render_lines_as_tubes=False, label=name)
            if self.mesh.patches:
                pl.add_legend(bcolor="white")
        if self.show_nodes:
            pl.add_points(self.mesh.points, color="black", point_size=3, render_points_as_spheres=False)
        if reset_camera:
            if self.mesh.dim == 2:
                pl.view_xy()
                pl.enable_parallel_projection()
                pl.enable_image_style()
            else:
                pl.view_isometric()
                pl.disable_parallel_projection()
            pl.reset_camera()
        pl.render()

    def _refresh_mpl(self):
        from matplotlib.collections import LineCollection, PolyCollection
        ax = self._ax
        if self._cbar is not None:               # otherwise a new colorbar is stacked on every refresh
            try:
                self._cbar.remove()
            except Exception:
                pass
            self._cbar = None
        ax.clear()
        self._msg.setText("")
        if self.mesh is None:
            self._canvas.draw_idle()
            return
        m = self.mesh
        if m.dim != 2:
            self._msg.setText("3-D görüntüleme için PyVista gerekli (bu makinede yüklenemedi). Yalnızca 2-B mesh çizilebilir.")
            self._canvas.draw_idle()
            return
        polys = np.concatenate([m.points[b.conn][:, :, :2] for b in m.blocks]) if all(len(b.conn[0]) == len(m.blocks[0].conn[0]) for b in m.blocks) else \
            [m.points[row][:, :2] for b in m.blocks for row in b.conn]
        pc = PolyCollection(polys, facecolors="#dfe7ef" if self.field is None else None, edgecolors="#7a8794" if self.show_edges else "none", linewidths=0.3)
        if self.field is not None:
            pc.set_array(self.field)
            if self.clim:
                pc.set_clim(*self.clim)
            self._cbar = self._fig.colorbar(pc, ax=ax, label=self.field_name)
        ax.add_collection(pc)
        for k, p in enumerate(m.patches):
            segs = [m.points[row][:, :2] for b in p.blocks for row in b.conn]
            ax.add_collection(LineCollection(segs, colors=PALETTE[k % len(PALETTE)], linewidths=2, label=p.name))
        if self.show_nodes:
            ax.plot(m.points[:, 0], m.points[:, 1], "k.", ms=2)
        ax.set_aspect("equal")
        ax.autoscale()
        if m.patches:
            ax.legend(loc="upper right", fontsize=7)
        self._canvas.draw_idle()
