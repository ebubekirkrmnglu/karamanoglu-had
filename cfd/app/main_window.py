"""Main window: left Setup tabs, right Visualization, bottom Solver Monitor."""
from __future__ import annotations

import copy
import logging
import os
import time

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog,
                               QFormLayout, QHBoxLayout, QLabel, QMainWindow, QMessageBox, QPlainTextEdit, QPushButton,
                               QScrollArea, QSpinBox, QSplitter, QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout,
                               QWidget, QLineEdit)

from .. import BRAND, DEVELOPER_NOTE, __version__
from ..core.case import BC_REGISTRY, Case, mesh_ref_from
from ..core.resources import detect_resources, estimate_solver_memory_gb, memory_warning
from ..mesh.generate.structured import naca4_ogrid, rect_hgrid
from ..mesh.geometry import compute_geometry
from ..mesh.io import SUPPORT, read_mesh, write_mesh
from ..mesh.quality import METRICS, analyze_mesh
from ..mesh.topology import build_topology
from ..physics.capabilities import EXPERIMENTAL, IMPLEMENTED, MODEL_CONSTANTS, TURBULENCE, check_selection, residual_variables
from ..physics.materials import builtin_materials
from .aero_panel import (ForcesTab, SurfaceTab, build_reference_tab, build_scale_box, refresh_reference, sync_reference_widgets,
                         update_reference_text)
from .brand import brand_label, branded_dialog_layout
from .monitor import ConstantsTable, IterationsTab, ResidualPanel
from .solver_panel import BCParamsDialog, SolverController, build_solver_tabs
from .viewer import ViewerWidget
from .workers import TaskRunner

log = logging.getLogger("cfd.gui")
TAB_NAMES = ["Geometry", "Mesh", "Models", "Materials", "Boundary Conditions", "Solver", "Initialization", "Convergence", "Monitors"]
NOT_YET = {"Geometry": "Geometri içe aktarma/CAD: planlanmadı (mesh doğrudan içe aktarılır)."}


class _LogBridge(logging.Handler):
    def __init__(self, widget: QPlainTextEdit):
        super().__init__()
        self.widget = widget
        self.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"))

    def emit(self, record):
        try:
            self.widget.appendPlainText(self.format(record))
        except RuntimeError:
            pass


class GenerateDialog(QDialog):
    def __init__(self, kind: str, parent=None):
        super().__init__(parent)
        self.kind = kind
        self.setWindowTitle("Mesh üret: " + ("H-grid (dikdörtgen)" if kind == "hgrid" else "NACA O-grid"))
        lay = branded_dialog_layout(self, self.windowTitle())
        form = QFormLayout()
        lay.addLayout(form)
        self.w: dict[str, QWidget] = {}

        def spin(name, label, val, lo, hi, dec=None, step=None):
            sp = QSpinBox() if dec is None else QDoubleSpinBox()
            sp.setRange(lo, hi)
            if dec is not None:
                sp.setDecimals(dec)
                sp.setSingleStep(step or 0.1)
            sp.setValue(val)
            form.addRow(label, sp)
            self.w[name] = sp

        if kind == "hgrid":
            spin("nx", "nx (hücre)", 40, 1, 5000)
            spin("ny", "ny (hücre)", 40, 1, 5000)
            spin("lx", "Lx [m]", 1.0, 1e-6, 1e6, 4)
            spin("ly", "Ly [m]", 1.0, 1e-6, 1e6, 4)
            spin("x_ratio", "x son/ilk aralık oranı", 1.0, 0.001, 1000, 3)
            spin("y_ratio", "y son/ilk aralık oranı", 1.0, 0.001, 1000, 3)
        else:
            self.code = QLineEdit("0012")
            form.addRow("NACA 4 hane", self.code)
            spin("n_surface", "Yüzey noktası (üst/alt yarı)", 129, 17, 2000)
            spin("n_normal", "Duvar-normal katman", 60, 5, 1000)
            spin("first_height", "İlk hücre yüksekliği [chord]", 1e-3, 1e-7, 1.0, 7, 1e-4)
            spin("radius", "Farfield yarıçapı [chord]", 20.0, 2.0, 1e4, 2)
            spin("clustering", "LE/TE kümelenme (0=düz, 1=kosinüs)", 0.5, 0.0, 1.0, 2, 0.1)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)

    def build(self):
        v = {k: w.value() for k, w in self.w.items()}
        if self.kind == "hgrid":
            return rect_hgrid(int(v["nx"]), int(v["ny"]), v["lx"], v["ly"], x_ratio=v["x_ratio"], y_ratio=v["y_ratio"])
        return naca4_ogrid(self.code.text().strip(), int(v["n_surface"]), int(v["n_normal"]), v["first_height"], v["radius"], v["clustering"])


class MainWindow(QMainWindow):
    mesh_loaded = Signal()

    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"CFD Platform {__version__}")
        self.resize(1500, 950)
        self.mesh = None
        self.topo = None
        self.geo = None
        self.report = None
        self.case = Case()
        self.res = detect_resources()
        self.case.resources["cores"] = self.res.default_cores
        self._tasks: list[TaskRunner] = []
        self._build_menu()
        self._build_body()
        self._attach_logging()
        self.statusBar().showMessage("Hazır. Mesh açmak için File > Open mesh…")
        log.info("CFD Platform %s started (viewer backend: %s)", __version__, self.viewer.backend)
        if self.viewer.backend_note:
            log.warning(self.viewer.backend_note)
        self._refresh_monitor_vars()

    # ------------------------------------------------------------------ UI
    def _build_menu(self):
        mb = self.menuBar()
        self._brand = brand_label()                                  # keep a Python reference (PySide ownership)
        mb.setCornerWidget(self._brand, Qt.TopRightCorner)           # always visible, top-right
        f = mb.addMenu("&File")
        for text, slot in [("Save project… (ayarlar + mesh + çözüm, tek dosya)", self.save_project),
                           ("Open project…", self.open_project), ("Open mesh…", self.open_mesh), ("Open case…", self.open_case),
                           ("Save case…", self.save_case), ("Save solution…", self.save_solution),
                           ("Load solution (result.npz)…", self.open_solution),
                           ("Export mesh (.vtu / .su2 / .msh)…", self.export_mesh), ("Save image…", self.save_image)]:
            a = QAction(text, self)
            a.triggered.connect(slot)
            f.addAction(a)
        f.addSeparator()
        q = QAction("Quit", self)
        q.triggered.connect(self.close)
        f.addAction(q)
        m = mb.addMenu("&Mesh")
        for text, slot in [("Generate H-grid…", lambda: self.generate("hgrid")), ("Generate NACA O-grid…", lambda: self.generate("ogrid")),
                           ("Run quality check", self.run_quality)]:
            a = QAction(text, self)
            a.triggered.connect(slot)
            m.addAction(a)
        v = mb.addMenu("&View")
        a = QAction("Fit to view", self)
        a.triggered.connect(lambda: self.viewer.fit())
        v.addAction(a)
        h = mb.addMenu("&Help")
        a = QAction("Format support / About", self)
        a.triggered.connect(self.about)
        h.addAction(a)

    def _build_body(self):
        self.viewer = ViewerWidget()
        self.tabs = QTabWidget()
        self.tabs.setTabPosition(QTabWidget.North)
        self.tabs.setUsesScrollButtons(True)
        self._tab_widgets = {}
        for name in TAB_NAMES:
            w = QWidget()
            self._tab_widgets[name] = w
            sa = QScrollArea()
            sa.setWidgetResizable(True)
            sa.setWidget(w)
            self.tabs.addTab(sa, name)
            QVBoxLayout(w)
            if name in NOT_YET:
                lab = QLabel(NOT_YET[name] + "\n\n(Henüz uygulanmadı - bu sekme çalışıyormuş gibi gösterilmez.)")
                lab.setWordWrap(True)
                w.layout().addWidget(lab)
                w.layout().addStretch(1)
        self._build_mesh_tab()
        self._build_models_tab()
        self._build_materials_tab()
        self._build_bc_tab()
        self._build_geometry_note()
        # right: top tabs (Mesh view | Iterations) and bottom tabs (residual values, model constants, resources, log)
        self.iterations = IterationsTab()
        self.forces_tab = ForcesTab()
        self.surface_tab = SurfaceTab()
        self.view_tabs = QTabWidget()
        self.view_tabs.addTab(self.viewer, "Mesh")
        self.view_tabs.addTab(self.iterations, "Iterations")
        self.view_tabs.addTab(self.forces_tab, "Kuvvetler (CL/CD/CM)")
        self.view_tabs.addTab(self.surface_tab, "Yüzey (Cp/Cf/y+)")
        from .results_view import ResultsTab
        self.results_tab = ResultsTab()
        self.view_tabs.addTab(self.results_tab, "Sonuçlar (Contours / Streamlines)")
        self.monitor = self._build_monitor()
        build_solver_tabs(self)
        build_reference_tab(self)
        self.solver_ctl = SolverController(self)
        self.result = None
        right = QSplitter(Qt.Vertical)
        right.addWidget(self.view_tabs)
        right.addWidget(self.monitor)
        right.setStretchFactor(0, 4)
        right.setStretchFactor(1, 1)
        right.setSizes([640, 280])
        main = QSplitter(Qt.Horizontal)
        main.addWidget(self.tabs)
        main.addWidget(right)
        main.setStretchFactor(0, 0)
        main.setStretchFactor(1, 1)
        main.setSizes([430, 1070])
        # bottom-left developer note, always visible (status messages are shown in the status bar below it)
        holder = QWidget()
        hv = QVBoxLayout(holder)
        hv.setContentsMargins(0, 0, 0, 0)
        hv.setSpacing(0)
        hv.addWidget(main, 1)
        self._dev_note = QLabel(DEVELOPER_NOTE)
        self._dev_note.setObjectName("developerNote")
        self._dev_note.setStyleSheet("color: #1b4f8f; font-weight: 600; padding: 2px 8px;")
        self._dev_note.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        hv.addWidget(self._dev_note, 0, Qt.AlignLeft)
        self.setCentralWidget(holder)
        self.tabs.setCurrentIndex(TAB_NAMES.index("Mesh"))

    def _build_geometry_note(self):
        pass

    # -- Mesh tab --------------------------------------------------------
    def _build_mesh_tab(self):
        lay = self._tab_widgets["Mesh"].layout()
        self.mesh_info = QLabel("Mesh yüklenmedi.")
        self.mesh_info.setWordWrap(True)
        self.mesh_info.setTextInteractionFlags(Qt.TextSelectableByMouse)
        lay.addWidget(self.mesh_info)
        row = QHBoxLayout()
        b1, b2 = QPushButton("Mesh aç…"), QPushButton("Kalite kontrolü")
        b1.clicked.connect(self.open_mesh)
        b2.clicked.connect(self.run_quality)
        row.addWidget(b1)
        row.addWidget(b2)
        lay.addLayout(row)
        lay.addWidget(build_scale_box(self))
        form = QFormLayout()
        self.cb_field = QComboBox()
        self.cb_field.addItem("Patches")
        self.cb_field.addItems(list(METRICS))
        self.cb_field.currentTextChanged.connect(self._field_changed)
        form.addRow("Renklendirme", self.cb_field)
        self.ck_edges = QCheckBox("Hücre kenarlarını göster")
        self.ck_edges.setChecked(True)
        self.ck_edges.toggled.connect(lambda on: self.viewer.set_show_edges(on))
        self.ck_nodes = QCheckBox("Düğümleri göster")
        self.ck_nodes.toggled.connect(lambda on: self.viewer.set_show_nodes(on))
        form.addRow(self.ck_edges)
        form.addRow(self.ck_nodes)
        self.cb_zoom = QComboBox()
        self.cb_zoom.activated.connect(self._zoom_patch)
        form.addRow("Patch'e yakınlaş", self.cb_zoom)
        self.clim_lo, self.clim_hi = QLineEdit(), QLineEdit()
        self.clim_lo.setPlaceholderText("otomatik")
        self.clim_hi.setPlaceholderText("otomatik")
        for e in (self.clim_lo, self.clim_hi):
            e.editingFinished.connect(self._clim_changed)
        form.addRow("Renk aralığı min", self.clim_lo)
        form.addRow("Renk aralığı max", self.clim_hi)
        lay.addLayout(form)
        self.report_box = QPlainTextEdit()
        self.report_box.setReadOnly(True)
        self.report_box.setPlaceholderText("Kalite raporu burada görünecek.")
        self.report_box.setMinimumHeight(260)
        lay.addWidget(self.report_box, 1)

    # -- Models tab (capability matrix is real data from capabilities.py) ---
    # Fluent names of the turbulence models and their near-wall treatment in this solver
    TURB_INFO = {
        "laminar": ("Laminar", "-"),
        "spalart_allmaras": ("Spalart-Allmaras (1 eqn)", "Low-Re: duvar fonksiyonu yok, y+ ≈ 1 gerekir"),
        "k_epsilon": ("k-epsilon (2 eqn) - Standard", "Enhanced Wall Treatment (iki katmanlı), y+ ≈ 1 önerilir"),
        "rng_k_epsilon": ("k-epsilon (2 eqn) - RNG", "Enhanced Wall Treatment (iki katmanlı), y+ ≈ 1 önerilir"),
        "realizable_k_epsilon": ("k-epsilon (2 eqn) - Realizable", "Enhanced Wall Treatment (iki katmanlı), y+ ≈ 1 önerilir"),
        "k_omega": ("k-omega (2 eqn) - Standard (Wilcox 1988)", "Low-Re: ω_duvar = 60ν/(β y²), y+ ≈ 1 gerekir"),
        "sst_k_omega": ("k-omega (2 eqn) - SST (Menter 2003)", "Low-Re: ω_duvar = 60ν/(β₁ y²), y+ ≈ 1 gerekir"),
        "transition_sst": ("Transition SST (4 eqn)", "planlanan"),
        "rsm": ("Reynolds Stress (7 eqn)", "planlanan"),
        "les": ("Large Eddy Simulation", "planlanan: zamana bağlı (transient) çözücü gerektirir"),
        "des_iddes": ("Detached Eddy Simulation", "planlanan: zamana bağlı (transient) çözücü gerektirir"),
    }

    def _build_models_tab(self):
        from PySide6.QtCore import Qt as _Qt
        lay = self._tab_widgets["Models"].layout()
        form = QFormLayout()
        self.cb_time = QComboBox(); self.cb_time.addItems(["steady", "transient"])
        self.cb_regime = QComboBox(); self.cb_regime.addItems(["incompressible", "compressible"])
        self.cb_turb = QComboBox(); self.cb_turb.addItems(list(TURBULENCE))
        avail = {m for (m, d, rg, tm) in IMPLEMENTED | EXPERIMENTAL}
        for cb, ok in ((self.cb_time, {"steady"}), (self.cb_regime, {"incompressible"}), (self.cb_turb, avail)):
            mdl = cb.model()
            for i in range(cb.count()):
                if cb.itemText(i) not in ok:                        # planned: visible but not selectable
                    it = mdl.item(i)
                    it.setFlags(it.flags() & ~_Qt.ItemIsEnabled)
                    it.setToolTip("Henüz uygulanmadı (planlanan)")
        for i in range(self.cb_turb.count()):
            k = self.cb_turb.itemText(i)
            self.cb_turb.setItemData(i, self.TURB_INFO.get(k, (k, ""))[0], _Qt.ToolTipRole)
        self.ck_energy = QCheckBox("Energy (enerji denklemi) - henüz yok")
        self.ck_energy.setEnabled(False)
        self.ck_energy.setToolTip("Sıkıştırılamaz akışta sıcaklık akışı etkilemez; enerji denklemi (ısı transferi) sonraki aşamada.")
        for w in (self.cb_time, self.cb_regime, self.cb_turb):
            w.currentTextChanged.connect(self._models_changed)
        self.ck_energy.toggled.connect(self._models_changed)
        form.addRow("Time (zaman)", self.cb_time); form.addRow("Regime (rejim)", self.cb_regime); form.addRow("Viscous Model (türbülans)", self.cb_turb)
        self.lbl_turb_name = QLabel("")
        self.lbl_wall = QLabel("")
        self.lbl_wall.setWordWrap(True)
        form.addRow("Model", self.lbl_turb_name)
        form.addRow("Near-Wall Treatment (duvar yaklaşımı)", self.lbl_wall)
        form.addRow(self.ck_energy)
        lay.addLayout(form)
        self.models_msg = QLabel("")
        self.models_msg.setWordWrap(True)
        lay.addWidget(self.models_msg)
        tbl = QTableWidget(len(TURBULENCE), 3)
        tbl.setHorizontalHeaderLabels(["Model", "Fluent adı", "Durum"])
        for r, (k, v) in enumerate(TURBULENCE.items()):
            impl = [f"{d}B" for (m, d, rg, tm) in IMPLEMENTED if m == k]
            exp = [f"{d}B" for (m, d, rg, tm) in EXPERIMENTAL if m == k]
            status = (("uygulandı + doğrulandı: " + "/".join(impl)) if impl else "") + ((" ; deneysel: " + "/".join(exp)) if exp else "")
            for c, txt in enumerate([k, self.TURB_INFO.get(k, (k,))[0], status.strip(" ;") or "planlanan"]):
                tbl.setItem(r, c, QTableWidgetItem(txt))
        tbl.resizeColumnsToContents()
        tbl.setEditTriggers(QTableWidget.NoEditTriggers)
        lay.addWidget(tbl, 1)
        self._models_changed()

    def _models_changed(self, *_):
        p = self.case.physics
        p.time, p.regime, p.turbulence, p.energy = self.cb_time.currentText(), self.cb_regime.currentText(), self.cb_turb.currentText(), self.ck_energy.isChecked()
        dim = self.mesh.dim if self.mesh else 2
        issues = check_selection(dim, p.regime, p.time, p.turbulence)
        self.models_msg.setText("\n".join(f"[{i.level.upper()}] {i.message}" for i in issues) or "Seçim uyumlu.")
        name, wall = self.TURB_INFO.get(p.turbulence, (p.turbulence, ""))
        self.lbl_turb_name.setText(name)
        self.lbl_wall.setText(wall)
        if hasattr(self, "res_table"):
            self._refresh_monitor_vars()
        if hasattr(self, "update_turb_controls"):
            self.update_turb_controls()
        from .solver_panel import refresh_init_from
        refresh_init_from(self)

    # -- Materials tab ----------------------------------------------------
    def _build_materials_tab(self):
        lay = self._tab_widgets["Materials"].layout()
        self._materials = builtin_materials()
        self.cb_mat = QComboBox(); self.cb_mat.addItems(list(self._materials))
        self.mat_info = QPlainTextEdit(); self.mat_info.setReadOnly(True)
        self.cb_mat.currentTextChanged.connect(self._mat_changed)
        lay.addWidget(self.cb_mat); lay.addWidget(self.mat_info, 1)
        self._mat_changed(self.cb_mat.currentText())

    def _mat_changed(self, name: str):
        m = self._materials[name]
        self.case.material = m.to_dict()
        T = 288.15
        lines = [f"{m.name} ({m.kind}), EOS: {m.eos}", f"R = {m.gas_constant} J/(kg K), cp = {m.cp} J/(kg K)"]
        if m.kind == "gas":
            lines += [f"gamma = {m.gamma:.4f}", f"mu(288.15 K) = {float(m.mu(T)):.4e} Pa.s", f"a(288.15 K) = {float(m.speed_of_sound(T)):.2f} m/s",
                      f"rho(101325 Pa, 288.15 K) = {float(m.rho(101325.0, T)):.4f} kg/m3"]
        else:
            lines += [f"rho = {m.density} kg/m3", f"mu = {m.mu_const} Pa.s"]
        lines += [""] + m.validity_notes()
        self.mat_info.setPlainText("\n".join(lines))
        refresh_reference(self)

    # -- Boundary Conditions tab ------------------------------------------
    def _build_bc_tab(self):
        lay = self._tab_widgets["Boundary Conditions"].layout()
        self.bc_table = QTableWidget(0, 3)
        self.bc_table.setHorizontalHeaderLabels(["Patch", "BC tipi", "Parametreler (SI)"])
        self.bc_table.horizontalHeader().setStretchLastSection(True)
        lay.addWidget(self.bc_table, 1)
        note = QLabel("Çözücünün desteklediği BC tipleri: wall_noslip, wall_moving, velocity_inlet, pressure_outlet, symmetry, wall_slip. "
                      "Diğer tipler seçilebilir ve kaydedilir ama çözücü onları reddeder. Basınçlar gauge/absolute seçilerek girilir.")
        note.setWordWrap(True)
        lay.addWidget(note)
        v = QPushButton("Case'i doğrula")
        v.clicked.connect(self.validate_case)
        lay.addWidget(v)

    def _fill_bc_table(self):
        self.bc_table.setRowCount(0)
        if not self.mesh:
            return
        # name-based SUGGESTIONS only (the user confirms). Position names (top/bottom/left/right) are deliberately not guessed:
        # on an external-flow mesh they are usually farfield boundaries, and v0.4 turned them into walls (wrong flow + wrong Re).
        guesses = {"lid": "wall_moving", "wall": "wall_noslip", "airfoil": "wall_noslip", "wing": "wall_noslip", "body": "wall_noslip",
                   "far": "farfield", "inlet": "velocity_inlet", "inflow": "velocity_inlet", "outlet": "pressure_outlet",
                   "outflow": "pressure_outlet", "exit": "pressure_outlet", "sym": "symmetry"}
        self._filling_bc = True
        for r, p in enumerate(self.mesh.patches):
            self.bc_table.insertRow(r)
            it = QTableWidgetItem(p.name); it.setFlags(Qt.ItemIsEnabled)
            self.bc_table.setItem(r, 0, it)
            cb = QComboBox(); cb.addItems(["(seçiniz)"] + list(BC_REGISTRY))
            cur = self.case.boundary_conditions.get(p.name, {}).get("type")
            if cur is None:   # suggestion only - the user confirms by saving
                cur = next((v for k, v in guesses.items() if k in p.name.lower()), "(seçiniz)")
                if cur.startswith("wall") and self._on_outer_box(p):
                    # a patch called "Wall" on the outer rectangle (Pointwise default name for the top / bottom of a far-field box)
                    # is NOT a solid wall for external flow: a no-slip wall there grows boundary layers along the whole domain and
                    # diverged at iteration 1 in the top-right corner. Suggest symmetry instead and say so.
                    cur = "symmetry"
                    self.append_log(f"'{p.name}' dış sınırda (alanın kenarında) olduğu için 'symmetry' önerildi, no-slip wall değil. "
                                    "Hücum açısını akışa veriyorsanız 'farfield' seçin.")
            cb.setCurrentText(cur)
            cb.currentTextChanged.connect(lambda t, name=p.name: self._bc_changed(name, t))
            self.bc_table.setCellWidget(r, 1, cb)
            btn = QPushButton("Düzenle…")
            btn.clicked.connect(lambda _=False, name=p.name: self._edit_bc_params(name))
            self.bc_table.setCellWidget(r, 2, btn)
            self._bc_changed(p.name, cur)
        self._filling_bc = False
        from .solver_panel import refresh_init_from
        refresh_init_from(self)

    def _on_outer_box(self, patch) -> bool:
        """True if all nodes of the patch lie on one face of the mesh bounding box (outer boundary of a rectangular domain)."""
        try:
            pts = self.mesh.points
            idx = np.unique(np.concatenate([b.conn.ravel() for b in patch.blocks]))
            lo, hi = pts.min(axis=0), pts.max(axis=0)
            tol = 1e-6 * max(float(np.max(hi - lo)), 1e-30)
            q = pts[idx]
            return any(np.all(np.abs(q[:, k] - lo[k]) < tol) or np.all(np.abs(q[:, k] - hi[k]) < tol) for k in range(self.mesh.dim))
        except Exception:
            return False

    def _bc_changed(self, patch: str, bc_type: str):
        if bc_type == "(seçiniz)":                      # unresolved: validation will flag it
            self.case.boundary_conditions.pop(patch, None)
            return
        old = self.case.boundary_conditions.get(patch, {})
        params = old.get("params", {}) if old.get("type") == bc_type else {}
        self.case.boundary_conditions[patch] = {"type": bc_type, "params": params}
        if not getattr(self, "_filling_bc", False):
            refresh_reference(self)
            from .solver_panel import refresh_init_from
            refresh_init_from(self)

    def _edit_bc_params(self, patch: str):
        bc = self.case.boundary_conditions.get(patch)
        if bc is None:
            QMessageBox.information(self, "BC", "Önce bu patch için bir BC tipi seçin.")
            return
        from .aero_panel import _material_props
        rho, mu, _ = _material_props(self)
        dlg = BCParamsDialog(patch, bc["type"], bc.get("params", {}), self.case.reference.operating_pressure, self,
                             turbulence=self.case.physics.turbulence, rho=rho, mu=mu)
        if dlg.exec() == QDialog.Accepted:
            bc["params"] = dlg.values_si()
            self._refresh_bc_buttons()
            refresh_reference(self)
            from .solver_panel import refresh_init_from
            refresh_init_from(self)

    def _refresh_bc_buttons(self):
        for r in range(self.bc_table.rowCount()):
            name = self.bc_table.item(r, 0).text()
            par = self.case.boundary_conditions.get(name, {}).get("params", {})
            w = self.bc_table.cellWidget(r, 2)
            if w is not None:
                w.setText(", ".join(f"{k}={v:g}" for k, v in par.items()) or "Düzenle…")

    def append_log(self, text: str):
        self.log_box.appendPlainText(text)

    def load_solution(self, path: str):
        """Load result.npz of a finished run and make the fields selectable in the Mesh view."""
        d = np.load(path)
        if len(d["u"]) != (self.mesh.n_cells if self.mesh else -1):
            self.append_log("Çözüm dosyası mevcut mesh ile uyuşmuyor; gösterilmedi.")
            return
        self.result = {k: d[k] for k in ("u", "v", "p", "speed")}
        try:
            from .aero_panel import _material_props
            rho_m, mu, _ = _material_props(self)
        except Exception:
            rho_m, mu = None, None
        for k in ("nuTilde", "k", "epsilon", "omega", "wall_distance"):
            if k in d.files:
                self.result[k] = d[k]
        if "mu_t" in d.files and mu:
            self.result["mu_t/mu"] = d["mu_t"] / mu
        if mu and rho_m and self.geo is not None and len(self.geo.cell_volumes) == len(d["u"]):
            from ..physics.reference import cell_reynolds
            self.result["cell_Re"] = cell_reynolds(d["speed"], self.geo.cell_volumes, rho_m, mu, self.mesh.dim)
        self.result_path = path
        keep = self.cb_field.currentText()
        self.cb_field.blockSignals(True)
        for i in reversed(range(self.cb_field.count())):
            if self.cb_field.itemText(i).startswith("solution: "):
                self.cb_field.removeItem(i)
        self.cb_field.addItems([f"solution: {k}" for k in self.result])
        self.cb_field.blockSignals(False)
        self.cb_field.setCurrentText("solution: speed")
        self._field_changed("solution: speed")
        self.surface_tab.load(os.path.dirname(path))
        try:                                             # Fluent-style flow visualisation (contours / streamlines / pathlines)
            raw = {k: d[k] for k in d.files}
            walls = [n for n, bc in self.case.boundary_conditions.items() if bc.get("type") == "wall_noslip"]
            u_ref = float(getattr(self.case.reference, "velocity", 0.0) or 0.0) or float(np.percentile(d["speed"], 99))
            self.results_tab.set_solution(self.mesh, raw, rho_m or 1.0, mu or 1.0, u_ref, walls)
            self.view_tabs.setCurrentWidget(self.results_tab)
        except Exception as exc:                          # never lose the run because of a drawing problem
            log.exception("results view failed")
            self.append_log(f"Akış görüntüleme hazırlanamadı: {type(exc).__name__}: {exc}")
            self.view_tabs.setCurrentWidget(self.surface_tab)

    def validate_case(self):
        names = [p.name for p in self.mesh.patches] if self.mesh else []
        iss = self.case.validate(names) + check_selection(self.mesh.dim if self.mesh else 2, self.case.physics.regime,
                                                          self.case.physics.time, self.case.physics.turbulence)
        txt = "\n".join(f"[{i.level.upper()}] {i.message}" for i in iss) or "Sorun bulunmadı."
        QMessageBox.information(self, "Case doğrulama", txt)

    # -- Bottom monitor ----------------------------------------------------
    def _build_monitor(self) -> QWidget:
        """Bottom panel with tabs: residual values | model constants | resources | log."""
        tabs = QTabWidget()
        self.res_panel = ResidualPanel(self.iterations)
        self.res_table = self.res_panel.targets_table
        tabs.addTab(self.res_panel, "Residual değerleri")
        self.const_table = ConstantsTable()
        tabs.addTab(self.const_table, "Türbülans model sabitleri")
        r = self.res
        box = QWidget()
        mid = QVBoxLayout(box)
        self.res_label = QLabel(f"CPU: {r.logical_cores} mantıksal / {r.physical_cores} fiziksel çekirdek\n"
                                f"RAM: {r.ram_available_gb:.1f} / {r.ram_total_gb:.1f} GB boş\nDisk boş: {r.disk_free_gb:.1f} GB")
        mid.addWidget(self.res_label)
        row = QHBoxLayout()
        row.addWidget(QLabel("Kullanılacak çekirdek:"))
        self.sp_cores = QSpinBox(); self.sp_cores.setRange(1, r.logical_cores); self.sp_cores.setValue(r.default_cores)
        self.sp_cores.valueChanged.connect(lambda v: self.case.resources.__setitem__("cores", v))
        row.addWidget(self.sp_cores)
        row.addStretch(1)
        mid.addLayout(row)
        self.mem_label = QLabel("Bellek tahmini: mesh yüklenince")
        self.mem_label.setWordWrap(True)
        mid.addWidget(self.mem_label)
        mid.addStretch(1)
        tabs.addTab(box, "Kaynaklar")
        self.log_box = QPlainTextEdit(); self.log_box.setReadOnly(True); self.log_box.setMaximumBlockCount(5000)
        tabs.addTab(self.log_box, "Log")
        return tabs

    def _refresh_monitor_vars(self):
        """Residual list and model constants follow the selected physics (never altered silently)."""
        p = self.case.physics
        dim = self.mesh.dim if self.mesh else 2
        names = residual_variables(dim, p.regime, p.energy, p.turbulence)
        self.res_panel.set_variables(names)
        self.iterations.set_variables(names)
        self.const_table.show_model(MODEL_CONSTANTS.get(p.turbulence, {}))

    def _attach_logging(self):
        self._bridge = _LogBridge(self.log_box)
        logging.getLogger("cfd").addHandler(self._bridge)
        logging.getLogger("cfd").setLevel(logging.INFO)

    # ------------------------------------------------------------- actions
    def _run_bg(self, fn, ok, label: str, *args):
        self.statusBar().showMessage(label + "…")
        t = TaskRunner(fn, *args, parent=self)
        t.succeeded.connect(ok)
        t.failed.connect(lambda msg, tb: self._on_fail(label, msg, tb))
        t.finished.connect(lambda: self._tasks.remove(t) if t in self._tasks else None)
        self._tasks.append(t)
        t.start()

    def _on_fail(self, label: str, msg: str, tb: str):
        log.error("%s failed: %s\n%s", label, msg, tb)
        self.statusBar().showMessage(f"{label} başarısız")
        QMessageBox.critical(self, label, msg)

    def open_mesh(self, path: str | None = None):
        if not path or not isinstance(path, str):
            path, _ = QFileDialog.getOpenFileName(self, "Mesh aç", "", "Mesh (*.su2 *.msh *.vtk *.vtu *.cgns);;Hepsi (*)")
        if not path:
            return
        log.info("Reading mesh %s", path)
        self._run_bg(read_mesh, lambda m: self._set_mesh(m, path), "Mesh okunuyor", path)

    def generate(self, kind: str):
        dlg = GenerateDialog(kind, self)
        if dlg.exec() == QDialog.Accepted:
            try:
                m = dlg.build()
            except Exception as exc:
                self._on_fail("Mesh üretimi", str(exc), "")
                return
            self._set_mesh(m, None)

    def _unscaled_view(self):
        """The current mesh with its original (file) coordinates - used to measure lengths in file units."""
        import copy as _copy
        m = _copy.copy(self.mesh)
        m.points = self._orig_points
        return m

    def apply_mesh_scale(self, factor: float):
        """x_real = factor * x_file. The file is never modified; the factor is stored in the case and applied by the solver."""
        if self.mesh is None or factor <= 0:
            return
        if self.solver_ctl.running():
            QMessageBox.information(self, "Ölçek", "Çözücü çalışırken ölçek değiştirilemez.")
            return
        self.mesh.points = self._orig_points * factor
        self.case.mesh.scale = float(factor)
        self.result = None
        self.viewer.set_mesh(self.mesh)
        lo, hi = self.mesh.bounding_box()
        self.scale_info.setText(f"Ölçek {factor:g} uygulandı. Sınırlar: x[{lo[0]:.6g}, {hi[0]:.6g}] y[{lo[1]:.6g}, {hi[1]:.6g}] m")
        refresh_reference(self)
        self.topo = self.geo = self.report = None          # the old quality report/geometry belong to the unscaled mesh
        self.run_quality()
        log.info("Mesh scale set to %g", factor)

    def _set_mesh(self, mesh, path):
        pending_scale = getattr(self, "_pending_scale", None)
        self._pending_scale = None
        self._orig_points = mesh.points.copy()
        if pending_scale and pending_scale != 1.0:
            mesh.points = mesh.points * pending_scale
        self.mesh = mesh
        self.topo = self.geo = self.report = None
        self.result = None
        ctl = getattr(self, "solver_ctl", None)
        if ctl is not None and not getattr(self, "_keep_restart", False):
            ctl.last_restart = None                  # a restart file belongs to the mesh it was computed on
            ctl._update_buttons(False)
        for i in reversed(range(self.cb_field.count())):
            if self.cb_field.itemText(i).startswith("solution: "):
                self.cb_field.removeItem(i)
        if path and os.path.exists(path):
            self.case.mesh = mesh_ref_from(mesh, path)
            self.case.mesh.scale = float(pending_scale or 1.0)
            if not getattr(self, "_snapshot_after_mesh", False):
                self.case.name = mesh.name
        else:
            self.case.mesh.patches = [p.name for p in mesh.patches]
            self.case.mesh.n_cells, self.case.mesh.n_points, self.case.mesh.dim = mesh.n_cells, mesh.n_points, mesh.dim
            self.case.mesh.scale = 1.0
        sc = self.case.mesh.scale
        self.cb_unit.blockSignals(True)
        name = next((k for k, v in {"m (dosya metre cinsinden)": 1.0, "mm": 1e-3, "cm": 1e-2, "inch": 0.0254, "ft": 0.3048}.items()
                     if abs(v - sc) < 1e-15), "özel ölçek faktörü")
        self.cb_unit.setCurrentText(name)
        self.cb_unit.blockSignals(False)
        self.sp_scale.setValue(sc)
        self.sp_scale.setEnabled(name == "özel ölçek faktörü")
        self.scale_info.setText(f"Ölçek faktörü: {sc:g}" + ("" if sc == 1.0 else " (dosya koordinatları çözücüde bu faktörle çarpılır)"))
        self.viewer.set_mesh(mesh)
        self.cb_field.setCurrentIndex(0)
        lo, hi = mesh.bounding_box()
        info = [f"<b>{mesh.name}</b> ({mesh.source_format})", f"{mesh.dim}-D, {mesh.n_points} nokta, {mesh.n_cells} hücre",
                f"Hücre tipleri: {mesh.cell_type_counts}", "Patch'ler: " + (", ".join(f"{p.name}({p.n_facets})" for p in mesh.patches) or "yok"),
                f"Sınırlar: x[{lo[0]:.4g}, {hi[0]:.4g}] y[{lo[1]:.4g}, {hi[1]:.4g}]" + (f" z[{lo[2]:.4g}, {hi[2]:.4g}]" if mesh.dim == 3 else "")]
        info += [f"Not: {n}" for n in mesh.notes]
        self.mesh_info.setText("<br>".join(info))
        direct = mesh.source_format in ("su2", "generated:hgrid", "generated:ogrid") or str(mesh.source_path).lower().endswith(".su2")
        neq = mesh.dim + 1 + (1 if self.case.physics.turbulence == "spalart_allmaras" else 0)
        w = memory_warning(mesh.n_cells, mesh.dim, neq, self.res, direct)
        est = estimate_solver_memory_gb(mesh.n_cells, mesh.dim, neq)
        self.mem_label.setText(f"Çözücü bellek tahmini (C++ çekirdek, ölçüme dayalı; bir sınır değildir, çözücü gerektiği kadar kullanır): ~{est:.2f} GB" + (" (.su2 mesh dosyası çözücü çekirdeği tarafından doğrudan okunur)" if direct else " (.su2 dışı format: Python ön-işleme ek bellek ister)") + (f"\nUYARI: {w}" if w else ""))
        self.cb_zoom.clear()
        self.cb_zoom.addItems(["(tümünü sığdır)"] + [p.name for p in mesh.patches])
        self._fill_bc_table()
        self._refresh_bc_buttons()
        self._models_changed()
        refresh_reference(self)
        self.statusBar().showMessage(f"Mesh yüklendi: {mesh.n_cells} hücre")
        log.info("Mesh ready: %d cells, %d points", mesh.n_cells, mesh.n_points)
        pend = getattr(self, "_pending_solution", None)
        self._pending_solution = None
        if pend:
            if os.path.exists(pend):
                try:
                    self.load_solution(pend)
                    self.append_log("Case ile kaydedilmiş çözüm yüklendi: " + pend)
                except Exception as exc:
                    self.append_log(f"Kaydedilmiş çözüm yüklenemedi: {exc}")
            else:
                self.append_log("Case'te kayıtlı çözüm dosyası bulunamadı: " + pend)
        self._snapshot_after_mesh = False
        prj_rf = getattr(self, "_project_restart", None)
        if prj_rf and getattr(self, "solver_ctl", None) is not None:
            self._project_restart = None
            self.solver_ctl.last_restart = prj_rf      # 'Devam' continues the stored run of the project
            self.solver_ctl._last_iters = int((self.case.results_meta or {}).get("iterations", 0) or 0)
            self.solver_ctl._update_buttons(False)
        self._take_snapshot()                  # opening a mesh / case is not a change worth asking about
        self.run_quality()

    def run_quality(self):
        if not self.mesh:
            QMessageBox.information(self, "Kalite", "Önce bir mesh açın veya üretin.")
            return

        def job(mesh):
            topo = build_topology(mesh)
            geo = compute_geometry(mesh, topo)
            return topo, geo, analyze_mesh(mesh, topo, geo)

        def done(res):
            self.topo, self.geo, self.report = res
            self.report_box.setPlainText(self.report.to_text())
            n_err = len(self.report.errors)
            self.statusBar().showMessage("Kalite kontrolü tamam: " + (f"{n_err} HATA" if n_err else "bloklayıcı hata yok"))
            log.info("Quality check done (%d errors)", n_err)
            self._field_changed(self.cb_field.currentText())

        self._run_bg(job, done, "Mesh kalite analizi", self.mesh)

    def _field_changed(self, name: str):
        if not self.mesh:
            return
        if name.startswith("solution: "):
            key = name.split(": ", 1)[1]
            if self.result is not None and key in self.result:
                self.viewer.set_field(key if key != "p" else "p [Pa gauge]", self.result[key])
            return
        if name == "Patches" or not self.report:
            self.viewer.set_field("", None)
        else:
            self.viewer.set_field(name, self.report.cell_fields[name])

    def _zoom_patch(self, idx: int):
        name = self.cb_zoom.itemText(idx)
        if name == "(tümünü sığdır)":
            self.viewer.fit()
        elif name:
            self.viewer.zoom_to_patch(name)

    def _clim_changed(self):
        try:
            lo, hi = float(self.clim_lo.text()), float(self.clim_hi.text())
            self.viewer.set_clim(lo, hi)
        except ValueError:
            self.viewer.set_clim(None, None)

    def export_mesh(self):
        if not self.mesh:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Mesh dışa aktar", self.mesh.name, "VTU (*.vtu);;SU2 (*.su2);;Gmsh (*.msh)")
        if path:
            try:
                write_mesh(self.mesh, path)
                self.statusBar().showMessage("Dışa aktarıldı: " + path)
            except Exception as exc:
                self._on_fail("Dışa aktarma", str(exc), "")

    def save_image(self):
        path, _ = QFileDialog.getSaveFileName(self, "Görüntüyü kaydet", "view.png", "PNG (*.png);;SVG (*.svg)")
        if path:
            if self.view_tabs.currentWidget() is self.results_tab:
                self.results_tab.save(path)
            else:
                self.viewer.screenshot(path)

    # ------------------------------------------------------------------ case / solution persistence
    def _take_snapshot(self):
        import json
        try:
            self._case_snapshot = json.dumps(self.case.to_dict(), sort_keys=True, default=str)
        except Exception:
            self._case_snapshot = None

    def has_unsaved_changes(self) -> bool:
        import json
        if getattr(self, "_unsaved_solution", False):
            return True
        if self.mesh is None:
            return False
        try:
            now = json.dumps(self.case.to_dict(), sort_keys=True, default=str)
        except Exception:
            return False
        return now != getattr(self, "_case_snapshot", None)

    def solution_finished(self, out_dir: str, done: dict | None = None):
        """Called when a run ends with a result: remember it in the case (saved with 'Save case')."""
        import time as _t
        meta = {"run_dir": os.path.abspath(out_dir), "result": os.path.join(os.path.abspath(out_dir), "result.npz"),
                "finished": _t.strftime("%Y-%m-%d %H:%M:%S")}
        if done:
            meta.update({k: done[k] for k in ("status", "iterations") if k in done})
            if done.get("coefficients"):
                meta["coefficients"] = {k: float(v) for k, v in done["coefficients"].items() if isinstance(v, (int, float))}
        self.case.results_meta = meta
        self._unsaved_solution = True

    def save_case(self) -> bool:
        import shutil
        path, _ = QFileDialog.getSaveFileName(self, "Case kaydet", self.case.name + ".cfdcase.json", "Case (*.json)")
        if not path:
            return False
        meta = dict(self.case.results_meta or {})
        rd = meta.get("run_dir")
        if rd and os.path.isdir(rd):
            # the solution is copied next to the case file, so the case folder is complete and portable
            base = os.path.basename(path)
            for suf in (".cfdcase.json", ".json"):
                if base.endswith(suf):
                    base = base[: -len(suf)]
                    break
            dest = os.path.join(os.path.dirname(os.path.abspath(path)), base + "_cozum")
            try:
                if os.path.abspath(rd) != os.path.abspath(dest):
                    self.statusBar().showMessage("Çözüm dosyaları case klasörüne kopyalanıyor…")
                    QApplication.processEvents()
                    shutil.copytree(rd, dest, dirs_exist_ok=True)
                meta["run_dir"] = os.path.basename(dest)                               # relative to the case file
                meta["result"] = os.path.join(os.path.basename(dest), "result.npz")
                self.case.results_meta = meta
            except OSError as exc:
                QMessageBox.warning(self, "Case kaydet", f"Çözüm dosyaları kopyalanamadı ({exc}). Case, çözümün bulunduğu "
                                                         f"klasörü gösterecek şekilde kaydediliyor:\n{rd}")
        self.case.save(path)
        self._case_path = path
        self._unsaved_solution = False
        self._take_snapshot()
        self.statusBar().showMessage("Case kaydedildi: " + path + ("  (çözüm dahil)" if meta.get("result") else ""))
        return True

    def open_case(self, path: str | None = None):
        if not path:
            path, _ = QFileDialog.getOpenFileName(self, "Case aç", "", "Case (*.json)")
        if not path:
            return
        if getattr(self, "_skip_discard_once", False):
            self._skip_discard_once = False
        elif not self._confirm_discard("Başka bir case açmadan önce"):
            return
        try:
            self.case = Case.load(path)
        except Exception as exc:
            self._on_fail("Case açma", str(exc), "")
            return
        self._case_path = path
        self._unsaved_solution = False
        self._pending_scale = float(self.case.mesh.scale or 1.0)
        res = (self.case.results_meta or {}).get("result")
        if res and not os.path.isabs(res):
            res = os.path.join(os.path.dirname(os.path.abspath(path)), res)
        self._pending_solution = res or None
        self._snapshot_after_mesh = True
        self._sync_widgets_from_case()
        mp = self.case.mesh.path
        if mp and not os.path.isabs(mp):
            mp = os.path.join(os.path.dirname(os.path.abspath(path)), mp)    # relative to the case file
        if mp and os.path.exists(mp):
            self.open_mesh(mp)
        else:
            QMessageBox.warning(self, "Case", f"Mesh dosyası bulunamadı: {mp}")

    # ------------------------------------------------------------------ project = one file with settings + mesh + solution
    def save_project(self, path: str | None = None) -> bool:
        """Write a .cfdproj file (ZIP): case.cfdcase.json (all settings, also the Solver/Initialization tabs), the mesh file and the
        current solution folder (result.npz, fields, surface data, restart file, log). 'Open project' restores everything and the
        run can be continued from the stored restart file."""
        import shutil
        import tempfile
        import zipfile
        if self.mesh is None:
            QMessageBox.information(self, "Save project", "Önce bir mesh veya case açın.")
            return False
        if not path:
            path, _ = QFileDialog.getSaveFileName(self, "Projeyi kaydet", self.case.name + ".cfdproj", "CFD projesi (*.cfdproj)")
        if not path:
            return False
        if not path.lower().endswith(".cfdproj"):
            path += ".cfdproj"
        from .solver_panel import current_solver_dict
        try:
            self.case.solver = current_solver_dict(self)
        except Exception:
            pass
        case = copy.deepcopy(self.case)
        mesh_src = self.case.mesh.path
        if mesh_src and not os.path.isabs(mesh_src) and getattr(self, "_case_path", None):
            mesh_src = os.path.join(os.path.dirname(os.path.abspath(self._case_path)), mesh_src)
        meta = dict(case.results_meta or {})
        rd = meta.get("run_dir")
        if rd and not os.path.isabs(rd) and getattr(self, "_case_path", None):
            rd = os.path.join(os.path.dirname(os.path.abspath(self._case_path)), rd)
        self.statusBar().showMessage("Proje kaydediliyor…")
        QApplication.processEvents()
        tmp = path + ".tmp"
        try:
            with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
                if mesh_src and os.path.exists(mesh_src):
                    arc = "mesh/" + os.path.basename(mesh_src)
                    z.write(mesh_src, arc)
                    case.mesh.path = arc
                else:                                      # generated / unsaved mesh: store it (already scaled)
                    with tempfile.TemporaryDirectory() as td:
                        mp = os.path.join(td, "mesh.su2")
                        write_mesh(self.mesh, mp)
                        z.write(mp, "mesh/mesh.su2")
                    case.mesh.path = "mesh/mesh.su2"
                    case.mesh.scale = 1.0
                if rd and os.path.isdir(rd):
                    for root, _dirs, files in os.walk(rd):
                        for fn in files:
                            full = os.path.join(root, fn)
                            z.write(full, "solution/" + os.path.relpath(full, rd).replace(os.sep, "/"))
                    meta["run_dir"] = "solution"
                    meta["result"] = "solution/result.npz"
                    case.results_meta = meta
                else:
                    case.results_meta = {}
                import json
                z.writestr("case.cfdcase.json", json.dumps(case.to_dict(), indent=2, ensure_ascii=False, default=str))
            os.replace(tmp, path)
        except Exception as exc:
            if os.path.exists(tmp):
                os.remove(tmp)
            QMessageBox.warning(self, "Save project", f"Proje kaydedilemedi: {exc}")
            return False
        self._unsaved_solution = False
        self._take_snapshot()
        self._project_path = path
        self.statusBar().showMessage("Proje kaydedildi: " + path + ("  (çözüm dahil)" if case.results_meta else "  (çözüm yok)"))
        return True

    def open_project(self, path: str | None = None):
        import zipfile
        if not path:
            path, _ = QFileDialog.getOpenFileName(self, "Proje aç", "", "CFD projesi (*.cfdproj)")
        if not path:
            return
        if not self._confirm_discard("Proje açmadan önce"):
            return
        base = os.path.splitext(os.path.basename(path))[0]
        dest = os.path.join(os.path.expanduser("~"), ".cfdplatform", "projects", f"{base}_{time.strftime('%Y%m%d_%H%M%S')}")
        try:
            os.makedirs(dest, exist_ok=True)
            with zipfile.ZipFile(path) as z:
                for n in z.namelist():
                    if n.startswith("/") or ".." in n.split("/"):
                        raise ValueError(f"geçersiz dosya adı: {n}")
                z.extractall(dest)
        except Exception as exc:
            QMessageBox.warning(self, "Proje aç", f"Proje açılamadı: {exc}")
            return
        self._unsaved_solution = False
        self._case_snapshot = None
        self._project_path = path
        cp = os.path.join(dest, "case.cfdcase.json")
        rf = os.path.join(dest, "solution", "cpp_restart.bin")
        if not os.path.exists(rf):
            rf = os.path.join(dest, "solution", "restart.npz")
        self._project_restart = rf if os.path.exists(rf) else None
        self._skip_discard_once = True
        self.open_case(cp)
        self.append_log(f"Proje açıldı: {path} (dosyalar: {dest})")

    def save_solution(self) -> bool:
        """Copy the current solution folder (result.npz, fields, surface data, restart, log) to a folder the user chooses."""
        import shutil
        meta = self.case.results_meta or {}
        rd = meta.get("run_dir")
        if rd and not os.path.isabs(rd) and getattr(self, "_case_path", None):
            rd = os.path.join(os.path.dirname(os.path.abspath(self._case_path)), rd)
        if not rd or not os.path.isdir(rd):
            QMessageBox.information(self, "Save solution", "Kaydedilecek bir çözüm yok. Önce bir çözüm çalıştırın veya "
                                                            "File > Load solution ile bir çözüm açın.")
            return False
        dest = QFileDialog.getExistingDirectory(self, "Çözümün kaydedileceği klasörü seçin", os.path.expanduser("~"))
        if not dest:
            return False
        target = os.path.join(dest, os.path.basename(os.path.normpath(rd)))
        try:
            self.statusBar().showMessage("Çözüm kopyalanıyor…")
            QApplication.processEvents()
            shutil.copytree(rd, target, dirs_exist_ok=True)
        except OSError as exc:
            QMessageBox.warning(self, "Save solution", f"Kopyalanamadı: {exc}")
            return False
        self.statusBar().showMessage("Çözüm kaydedildi: " + target)
        QMessageBox.information(self, "Save solution", f"Çözüm kaydedildi:\n{target}\n\nTekrar açmak için: önce mesh'i veya case'i "
                                                       "açın, sonra File > Load solution ile bu klasördeki result.npz'yi seçin.")
        return True

    def open_solution(self):
        if self.mesh is None:
            QMessageBox.information(self, "Çözüm", "Önce çözümün ait olduğu mesh'i (veya case'i) açın.")
            return
        start = os.path.join(os.path.expanduser("~"), ".cfdplatform", "runs")
        path, _ = QFileDialog.getOpenFileName(self, "Çözüm aç (result.npz)", start, "Çözüm (result.npz *.npz)")
        if not path:
            return
        try:
            self.load_solution(path)
        except Exception as exc:
            QMessageBox.warning(self, "Çözüm", f"Çözüm yüklenemedi: {exc}")
            return
        self.case.results_meta = {"run_dir": os.path.dirname(os.path.abspath(path)), "result": os.path.abspath(path)}
        self._unsaved_solution = True

    def _confirm_discard(self, what: str) -> bool:
        """Ask before throwing away an unsaved case / solution. True = go on."""
        if os.environ.get("CFD_NO_CLOSE_PROMPT") or not self.has_unsaved_changes():
            return True
        txt = ("Kaydedilmemiş bir çözüm var." if getattr(self, "_unsaved_solution", False) else "Case'te kaydedilmemiş değişiklikler var.")
        mb = QMessageBox(self)
        mb.setIcon(QMessageBox.Question)
        mb.setWindowTitle("Kaydedilmemiş değişiklikler")
        mb.setText(f"{what}: {txt}\nCase'i (çözümle birlikte) kaydetmek ister misiniz?")
        mb.setInformativeText("Kaydederseniz çözüm dosyaları case dosyasının yanına '<ad>_cozum' klasörüne kopyalanır; "
                              "File > Open case ile açınca çözüm de otomatik yüklenir.")
        b_save = mb.addButton("Kaydet", QMessageBox.AcceptRole)
        b_no = mb.addButton("Kaydetme", QMessageBox.DestructiveRole)
        b_cancel = mb.addButton("İptal", QMessageBox.RejectRole)
        mb.setDefaultButton(b_save)
        mb.exec()
        c = mb.clickedButton()
        if c is b_save:
            return self.save_case()
        return c is b_no

    def closeEvent(self, ev):
        ctl = getattr(self, "solver_ctl", None)
        if ctl is not None and ctl.running():
            r = QMessageBox.question(self, "Çözücü çalışıyor", "Çözücü hâlâ çalışıyor. Durdurup çıkmak istiyor musunuz?\n"
                                     "(Şu ana kadarki çözüm kaydedilmez.)", QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if r != QMessageBox.Yes:
                ev.ignore()
                return
            try:
                ctl.stop()
            except Exception:
                pass
        if not self._confirm_discard("Çıkmadan önce"):
            ev.ignore()
            return
        ev.accept()

    def _sync_widgets_from_case(self):
        """Make the Models/Materials/Solver/Initialization tabs show the values stored in the loaded case."""
        c = self.case
        ph, mat, sol = c.physics, dict(c.material), c.solver
        for cb, val in ((self.cb_time, ph.time), (self.cb_regime, ph.regime), (self.cb_turb, ph.turbulence)):
            cb.blockSignals(True); cb.setCurrentText(val); cb.blockSignals(False)
        self.ck_energy.blockSignals(True); self.ck_energy.setChecked(False); ph.energy = False; self.ck_energy.blockSignals(False)
        if mat.get("name") in self._materials:
            self.cb_mat.blockSignals(True); self.cb_mat.setCurrentText(mat["name"]); self.cb_mat.blockSignals(False)
            self._mat_changed(mat["name"])
            c.material = mat                                   # keep the stored (possibly edited) material
        if sol.get("engine") in ("auto", "cpp", "python"):
            self.cb_engine.setCurrentText(sol["engine"])
        inc = sol.get("incompressible", {})
        if inc:
            from .solver_panel import set_combo_data
            self.cb_coupling.blockSignals(True)
            set_combo_data(self.cb_coupling, inc.get("coupling", "simple"))
            self.cb_coupling.blockSignals(False)
            conv = {"first_order_upwind": "upwind", "second_order_upwind": "limited_linear_upwind"}.get(inc.get("convection", "limited_linear_upwind"),
                                                                                                       inc.get("convection", "limited_linear_upwind"))
            set_combo_data(self.cb_conv, conv)
            self.sp_au.setValue(inc.get("alpha_u", 0.7)); self.sp_ap.setValue(inc.get("alpha_p", 0.3))
            self.sp_maxit.setValue(int(inc.get("max_iterations", 2000)))
            self.res_table.targets = {k: float(v) for k, v in inc.get("residual_targets", {}).items()}
        init = sol.get("initialization", {})
        vel = init.get("velocity", [0.0, 0.0])
        self.sp_u0.setValue(vel[0]); self.sp_v0.setValue(vel[1]); self.sp_p0.setValue(init.get("pressure", 0.0))
        tsd = sol.get("turbulence", {})
        for key, sp in (("alpha_nt", self.sp_ant), ("alpha_k", self.sp_ak), ("alpha_e", self.sp_ae), ("alpha_mut", self.sp_amut)):
            if key in tsd:
                sp.setValue(float(tsd[key]))
        if "scheme" in tsd:
            from .solver_panel import set_combo_data
            set_combo_data(self.cb_conv_t, {"first_order_upwind": "upwind", "second_order_upwind": "limited_linear_upwind"}.get(tsd["scheme"], tsd["scheme"]))
        fc = sol.get("force_convergence")
        if fc is not None and hasattr(self, "ck_fconv"):
            self.ck_fconv.setChecked(bool(fc.get("enabled", True)))
            self.sp_fconv_tol.setValue(float(fc.get("tol", 1e-4)))
            self.sp_fconv_win.setValue(int(fc.get("window", 200)))
        sync_reference_widgets(self)
        self._models_changed()

    def about(self):
        rows = "\n".join(f"  {k:<9s} [{v['status']}]  {v['note']}" for k, v in SUPPORT.items())
        QMessageBox.information(self, "CFD Platform", f"CFD Platform {__version__}\n{BRAND}\n\nMesh format desteği (gerçek durum):\n{rows}")


def run() -> int:
    from ..core.logging_setup import setup_logging
    setup_logging()
    app = QApplication.instance() or QApplication([])
    win = MainWindow()
    win.show()
    return app.exec()
