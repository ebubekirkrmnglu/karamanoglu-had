"""Aerodynamics GUI: reference values (Monitors tab), mesh scale (Mesh tab), force-coefficient history and surface plots.

Everything shown here comes from real data: reference values are derived from the mesh and the BCs (and are editable),
coefficients come from the solver's @ITER records / forces.json, surface plots from surface_distribution.csv.
"""
from __future__ import annotations

import json
import math
import os

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QGroupBox, QHBoxLayout, QInputDialog, QLabel,
                               QListWidget, QListWidgetItem, QPlainTextEdit, QPushButton, QVBoxLayout, QWidget)

from ..physics.reference import BODY_WALLS, guess_reference

UNITS = {"m (dosya metre cinsinden)": 1.0, "mm": 1e-3, "cm": 1e-2, "inch": 0.0254, "ft": 0.3048}


def _spin(lo, hi, dec, val=0.0, suffix=""):
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(dec)
    s.setValue(val)
    if suffix:
        s.setSuffix(suffix)
    return s


# ---------------------------------------------------------------------------------------------- mesh scale (Mesh tab)
def build_scale_box(win) -> QGroupBox:
    box = QGroupBox("Mesh birimi / ölçek")
    lay = QVBoxLayout(box)
    form = QFormLayout()
    win.cb_unit = QComboBox()
    win.cb_unit.addItems(list(UNITS) + ["özel ölçek faktörü"])
    win.sp_scale = _spin(1e-9, 1e9, 9, 1.0)
    win.sp_scale.setEnabled(False)
    form.addRow("Dosyadaki koordinat birimi", win.cb_unit)
    form.addRow("Ölçek faktörü (x_gerçek = faktör × x_dosya)", win.sp_scale)
    lay.addLayout(form)
    row = QHBoxLayout()
    b_apply = QPushButton("Ölçeği uygula")
    b_chord = QPushButton("Referans uzunluğunu (chord) belirle…")
    row.addWidget(b_apply)
    row.addWidget(b_chord)
    lay.addLayout(row)
    win.scale_info = QLabel("")
    win.scale_info.setWordWrap(True)
    lay.addWidget(win.scale_info)
    note = QLabel("Pointwise / XFLR5 / Selig airfoil dosyaları genellikle chord = 1 olarak normalize edilmiştir ve mesh dosyasında birim "
                  "bilgisi yoktur; çözücü koordinatları metre kabul eder. Gerçek chord'unuz farklıysa ya mesh'i burada ölçekleyin ya da "
                  "chord = 1 m bırakıp Reynolds sayısını hız/viskozite ile eşleyin (benzerlik: aynı Re ve Mach → aynı CL, CD, Cp). "
                  "Dosya hiçbir zaman değiştirilmez; ölçek case dosyasına yazılır ve çözücü okurken uygular.")
    note.setWordWrap(True)
    note.setStyleSheet("color: #555;")
    lay.addWidget(note)

    def unit_changed(t):
        if t in UNITS:
            win.sp_scale.setValue(UNITS[t])
            win.sp_scale.setEnabled(False)
        else:
            win.sp_scale.setEnabled(True)
    win.cb_unit.currentTextChanged.connect(unit_changed)
    b_apply.clicked.connect(lambda: win.apply_mesh_scale(win.sp_scale.value()))

    def by_chord():
        if win.mesh is None:
            return
        g = guess_reference(win._unscaled_view(), win.case.boundary_conditions)
        if not g.length:
            win.statusBar().showMessage("Chord ölçmek için önce airfoil patch'ine wall_noslip atayın.")
            return
        cur = g.length
        val, ok = QInputDialog.getDouble(win, "Chord'a göre ölçekle", f"Dosyadaki chord (LE→TE) = {cur:.6g} birim.\nGerçek chord [m]:",
                                         cur * win.case.mesh.scale, 1e-9, 1e9, 6)
        if ok and val > 0:
            win.cb_unit.setCurrentText("özel ölçek faktörü")
            win.sp_scale.setValue(val / cur)
            win.apply_mesh_scale(val / cur)
    b_chord.clicked.connect(by_chord)
    return box


# ---------------------------------------------------------------------------------------------- reference values (Monitors tab)
def build_reference_tab(win) -> None:
    lay = win._tab_widgets["Monitors"].layout()
    while lay.count():
        it = lay.takeAt(0)
        if it.widget():
            it.widget().deleteLater()
    box = QGroupBox("Referans değerleri (kuvvet katsayıları, Reynolds, Cp/Cf)")
    form = QFormLayout(box)
    win.ck_ref_auto = QCheckBox("Mesh ve sınır koşullarından otomatik doldur")
    win.ck_ref_auto.setChecked(True)
    form.addRow(win.ck_ref_auto)
    win.sp_ref_L = _spin(1e-12, 1e9, 6, 1.0, " m")
    win.sp_ref_A = _spin(1e-12, 1e12, 6, 1.0, " m²")
    win.sp_ref_U = _spin(1e-12, 1e6, 6, 1.0, " m/s")
    win.sp_ref_rho = _spin(1e-9, 1e5, 6, 1.225, " kg/m³")
    win.sp_ref_ang = _spin(-180, 180, 4, 0.0, " °")
    win.sp_mx, win.sp_my, win.sp_mz = (_spin(-1e9, 1e9, 6) for _ in range(3))
    form.addRow("Referans uzunluğu L (chord)", win.sp_ref_L)
    form.addRow("Referans alanı A (2B: L × 1 m)", win.sp_ref_A)
    form.addRow("Referans hız U∞", win.sp_ref_U)
    form.addRow("Referans yoğunluk ρ∞", win.sp_ref_rho)
    form.addRow("Serbest akım açısı (hücum açısı)", win.sp_ref_ang)
    mrow = QHBoxLayout()
    for s in (win.sp_mx, win.sp_my, win.sp_mz):
        s.setDecimals(4)
        s.setMinimumWidth(60)
        mrow.addWidget(s, 1)
    form.addRow("Moment noktası x, y, z [m]", mrow)
    lay.addWidget(box)
    win.lst_force = QListWidget()
    win.lst_force.setMaximumHeight(110)
    g2 = QGroupBox("Kuvvet entegrasyonuna katılan duvarlar (no-slip)")
    QVBoxLayout(g2).addWidget(win.lst_force)
    lay.addWidget(g2)
    win.ref_info = QPlainTextEdit()
    win.ref_info.setReadOnly(True)
    win.ref_info.setLineWrapMode(QPlainTextEdit.WidgetWidth)
    win.ref_info.setMinimumHeight(190)
    lay.addWidget(win.ref_info, 1)
    b = QPushButton("Yeniden hesapla")
    lay.addWidget(b)

    manual = (win.sp_ref_L, win.sp_ref_A, win.sp_ref_U, win.sp_ref_rho, win.sp_ref_ang, win.sp_mx, win.sp_my, win.sp_mz)

    def auto_toggled(on):
        for s in manual:
            s.setEnabled(not on)
        if on:
            refresh_reference(win)
    win.ck_ref_auto.toggled.connect(auto_toggled)
    for s in manual:
        s.valueChanged.connect(lambda *_: (store_reference(win), update_reference_text(win)))
    win.lst_force.itemChanged.connect(lambda *_: store_reference(win))
    b.clicked.connect(lambda: refresh_reference(win))
    auto_toggled(True)


def _material_props(win):
    from ..physics.materials import Material
    try:
        mat = Material.from_dict(win.case.material)
        T = win.case.solver.get("reference_temperature", 288.15) if isinstance(win.case.solver, dict) else 288.15
        rho = float(mat.rho(win.case.reference.operating_pressure, T)) if mat.eos != "user" else mat.density
        a = float(mat.speed_of_sound(T)) if mat.kind == "gas" else None
        return rho, float(mat.mu(T)), a
    except Exception:
        return None, None, None


def refresh_reference(win) -> None:
    """Recompute the automatic reference values from the current mesh / BCs (only if 'auto' is ticked)."""
    if not hasattr(win, "sp_ref_L"):
        return
    rho, mu, _ = _material_props(win)
    win._ref_guess = None
    if win.mesh is not None:
        win._ref_guess = g = guess_reference(win.mesh, win.case.boundary_conditions, rho, mu)
        # force-patch list = body walls
        win.lst_force.blockSignals(True)
        keep = set(win.case.reference.force_patches)
        win.lst_force.clear()
        for name in g.body_patches:
            it = QListWidgetItem(name)
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Checked if (not keep or name in keep) else Qt.Unchecked)
            win.lst_force.addItem(it)
        win.lst_force.blockSignals(False)
        if win.ck_ref_auto.isChecked():
            vals = [(win.sp_ref_L, g.length), (win.sp_ref_A, g.area), (win.sp_ref_U, g.velocity), (win.sp_ref_rho, rho),
                    (win.sp_ref_ang, g.flow_angle_deg), (win.sp_mx, g.moment_point[0]), (win.sp_my, g.moment_point[1]), (win.sp_mz, g.moment_point[2])]
            for s, v in vals:
                if v is not None:
                    s.blockSignals(True)
                    s.setValue(float(v))
                    s.blockSignals(False)
    store_reference(win)
    update_reference_text(win)


def store_reference(win) -> None:
    r = win.case.reference
    r.length, r.area, r.velocity, r.density = win.sp_ref_L.value(), win.sp_ref_A.value(), win.sp_ref_U.value(), win.sp_ref_rho.value()
    r.flow_angle_deg = win.sp_ref_ang.value()
    r.moment_point = (win.sp_mx.value(), win.sp_my.value(), win.sp_mz.value())
    r.auto = win.ck_ref_auto.isChecked()
    sel = [win.lst_force.item(i).text() for i in range(win.lst_force.count()) if win.lst_force.item(i).checkState() == Qt.Checked]
    r.force_patches = sel if len(sel) < win.lst_force.count() else []       # empty = all body walls


def reference_summary(win) -> dict:
    r = win.case.reference
    rho, mu, a = _material_props(win)
    Re = r.density * r.velocity * r.length / mu if mu else None
    return {"Re": Re, "Mach": (r.velocity / a) if a else None, "mu": mu, "nu": (mu / rho) if (mu and rho) else None}


def update_reference_text(win) -> None:
    r = win.case.reference
    s = reference_summary(win)
    g = getattr(win, "_ref_guess", None)
    lines = [f"Reynolds sayısı  Re = ρ∞ U∞ L / μ = {s['Re']:.6g}" if s["Re"] else "Reynolds sayısı: malzeme/hız eksik"]
    if s["Mach"] is not None:
        lines.append(f"Mach sayısı      M = U∞ / a = {s['Mach']:.4f}" + ("   (M > 0.3: sıkıştırılamaz varsayım geçersizleşiyor)" if s["Mach"] > 0.3 else ""))
    lines.append(f"Dinamik basınç   q = ½ρU² = {0.5 * r.density * r.velocity ** 2:.6g} Pa")
    if s["Re"]:
        Re = s["Re"]
        regime = ("laminar (türbülans modeli gerekmez)" if Re < 5e4 else
                  "geçiş bölgesi: laminer ayrılma kabarcıkları / transition önemli; tam türbülanslı SA sonuçları dikkatle yorumlanmalı" if Re < 5e5 else
                  "türbülanslı (RANS: Spalart-Allmaras uygun)")
        lines.append(f"Rejim tahmini: {regime}")
        cf = 0.026 * Re ** (-1 / 7)
        ut = r.velocity * math.sqrt(cf / 2)
        if s["nu"]:
            lines.append(f"y+ = 1 için ilk hücre merkez mesafesi ≈ {s['nu'] / ut:.3g} m  (ilk hücre yüksekliği ≈ {2 * s['nu'] / ut:.3g} m; düz levha korelasyonu)")
    if g is not None:
        if g.body_patches:
            lines.append("Cisim (no-slip) duvarlar: " + ", ".join(g.body_patches) + (f";  LE {np.round(g.leading_edge[:2], 6)}  TE {np.round(g.trailing_edge[:2], 6)}"
                                                                                    if g.leading_edge is not None else ""))
        lines += g.notes
    lines += ["", "Not: Reynolds sayısı hücre hücre hesaplanıp çözücüye verilmez. Çözücü her hücrede Navier-Stokes denklemlerini ρ ve μ ile "
                  "çözer; Re yalnızca benzerlik parametresidir (rejim seçimi, y+ tahmini, sonuçların normalizasyonu). Hücre bazlı değerler "
                  "(hücre Reynolds sayısı 'cell_Re', duvar y+) çözümden sonra gösterilir."]
    win.ref_info.setPlainText("\n".join(lines))


def sync_reference_widgets(win) -> None:
    """Show the values stored in a loaded case."""
    r = win.case.reference
    win.ck_ref_auto.blockSignals(True)
    win.ck_ref_auto.setChecked(bool(getattr(r, "auto", True)))
    win.ck_ref_auto.blockSignals(False)
    for s, v in ((win.sp_ref_L, r.length), (win.sp_ref_A, r.area), (win.sp_ref_U, r.velocity), (win.sp_ref_rho, r.density),
                 (win.sp_ref_ang, r.flow_angle_deg or 0.0), (win.sp_mx, r.moment_point[0]), (win.sp_my, r.moment_point[1]), (win.sp_mz, r.moment_point[2])):
        s.blockSignals(True)
        s.setValue(float(v))
        s.blockSignals(False)
    for s in (win.sp_ref_L, win.sp_ref_A, win.sp_ref_U, win.sp_ref_rho, win.sp_ref_ang, win.sp_mx, win.sp_my, win.sp_mz):
        s.setEnabled(not win.ck_ref_auto.isChecked())


# ---------------------------------------------------------------------------------------------- force history (view tab)
class ForcesTab(QWidget):
    """Live CL / CD / CM history from the solver's @ITER records (pressure + viscous)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
        from matplotlib.figure import Figure
        lay = QVBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        self.fig = Figure(figsize=(6, 4))
        self.ax = self.fig.subplots(3, 1, sharex=True)
        self.canvas = FigureCanvasQTAgg(self.fig)
        lay.addWidget(NavigationToolbar2QT(self.canvas, self))
        lay.addWidget(self.canvas, 1)
        self.label = QLabel("Kuvvet katsayıları: çözüm sırasında burada çizilir (no-slip duvar gerekir).")
        self.label.setWordWrap(True)
        self.label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        lay.addWidget(self.label)
        self.clear()

    def clear(self):
        self.it, self.data = [], {k: [] for k in ("CL", "CD", "CM")}
        self._draw()

    def push(self, iteration: int, coef: dict | None, redraw: bool = False):
        if not coef:
            return
        self.it.append(iteration)
        for k in self.data:
            self.data[k].append(coef.get(k, np.nan))
        if redraw:
            self.redraw()

    def redraw(self):
        self._draw()
        if self.it:
            c = {k: v[-1] for k, v in self.data.items()}
            txt = f"iterasyon {self.it[-1]}:  CL = {c['CL']:.6f}   CD = {c['CD']:.6f}   CM = {c['CM']:.6f}  (CM: burun-yukarı pozitif)"
            n = min(100, len(self.it) - 1)
            if n >= 10:
                dcl = abs(self.data["CL"][-1] - self.data["CL"][-1 - n])
                dcd = abs(self.data["CD"][-1] - self.data["CD"][-1 - n])
                txt += f"\nson {n} iterasyonda değişim: ΔCL = {dcl:.2e}, ΔCD = {dcd:.2e}" + (
                    "  → katsayılar sabitlendi" if dcl < 1e-4 * max(abs(c["CL"]), 0.1) and dcd < 1e-4 * max(abs(c["CD"]), 0.01) else "")
            if not all(np.isfinite(v) and abs(v) < 1e3 for v in c.values()):
                txt += "\nUYARI: katsayılar fiziksel değil (|C| > 1000): çözüm ıraksıyor. Iterations sekmesindeki residual'lara bakın."
            self.label.setText(txt)

    def _draw(self):
        """CL/CD/CM are evaluated every iteration. The y-range follows the second half of the history (the first iterations
        start from a uniform field and are not physical), so the converging part stays readable."""
        for a, k in zip(self.ax, ("CL", "CD", "CM")):
            a.clear()
            a.set_ylabel(k)
            a.grid(True, alpha=0.3)
            if self.it:
                y = np.asarray(self.data[k], float)
                a.plot(self.it, y, lw=1.2)
                tail = y[len(y) // 2:]
                tail = tail[np.isfinite(tail)]
                if len(tail) > 3 and np.all(np.abs(tail) < 1e6):
                    lo, hi = float(tail.min()), float(tail.max())
                    pad = max(0.1 * (hi - lo), 1e-3 * max(abs(hi), abs(lo), 1e-6))
                    a.set_ylim(lo - pad, hi + pad)
        self.ax[-1].set_xlabel("iteration")
        self.canvas.draw_idle()


class SurfaceTab(QWidget):
    """Cp, Cf and y+ along the body after a run (surface_distribution.csv) + coefficient summary (forces.json)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
        from matplotlib.figure import Figure
        lay = QVBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        self.fig = Figure(figsize=(6, 6))
        self.ax = self.fig.subplots(3, 1, sharex=True)
        self.canvas = FigureCanvasQTAgg(self.fig)
        lay.addWidget(NavigationToolbar2QT(self.canvas, self))
        lay.addWidget(self.canvas, 1)
        self.text = QPlainTextEdit()
        self.text.setReadOnly(True)
        self.text.setMaximumHeight(170)
        lay.addWidget(self.text)
        self.show_empty()

    def show_empty(self):
        for a in self.ax:
            a.clear()
        self.ax[0].text(0.5, 0.5, "Çözüm sonrası Cp, Cf ve y+ dağılımları burada", ha="center", va="center", transform=self.ax[0].transAxes, color="gray")
        self.canvas.draw_idle()
        self.text.setPlainText("")

    def load(self, run_dir: str) -> bool:
        p = os.path.join(run_dir, "surface_distribution.csv")
        if not os.path.exists(p):
            self.show_empty()
            return False
        import csv
        rows = list(csv.DictReader(open(p, encoding="utf-8")))
        if not rows:
            self.show_empty()
            return False
        xc = np.array([float(r["x_c"]) for r in rows])
        side = np.array([r["side"] for r in rows])
        vals = {k: np.array([float(r[k]) for r in rows]) for k in ("Cp", "Cf", "yplus")}
        for a, k, lab in zip(self.ax, ("Cp", "Cf", "yplus"), ("Cp", "Cf", "y+")):
            a.clear()
            a.grid(True, alpha=0.3)
            a.set_ylabel(lab)
            for sd, mk in (("upper", "-"), ("lower", "--")):
                m = side == sd
                o = np.argsort(xc[m])
                a.plot(xc[m][o], vals[k][m][o], mk, lw=1.2, label=sd)
            if k == "Cp":
                a.invert_yaxis()
                a.legend(fontsize=7)
        self.ax[-1].set_xlabel("x / L")
        self.canvas.draw_idle()
        fj = os.path.join(run_dir, "forces.json")
        if os.path.exists(fj):
            d = json.load(open(fj, encoding="utf-8"))
            c, y, ref = d["coefficients_python"], d["yplus"], d["reference"]
            self.text.setPlainText(
                f"CL = {c['CL']:.6f}  (basınç {c['CL_p']:.6f}, viskoz {c['CL_v']:.6f})\n"
                f"CD = {c['CD']:.6f}  (basınç {c['CD_p']:.6f}, viskoz {c['CD_v']:.6f})\n"
                f"CM = {c['CM']:.6f}  (burun-yukarı pozitif, referans noktası {tuple(round(v, 6) for v in ref['moment_point'])})\n"
                f"Re = {d['reynolds']:.6g},  U∞ = {ref['U']:g} m/s,  L = {ref['L']:g} m,  A = {ref['A']:g} m²,  ρ = {ref['rho']:g} kg/m³,  α = {d.get('flow_angle_deg', 0):g}°\n"
                f"y+: min {y['min']:.3g}, ortalama {y['mean']:.3g}, maks {y['max']:.3g};  y+ > 1 olan yüzey oranı %{100 * y['frac_gt_1']:.1f}\n"
                f"Tanımlar: Cp = (p − p∞)/q, Cf = τw·e_drag/q, q = ½ρU².  Kuvvetler yüzey integrali (basınç + viskoz ayrı).")
        return True
