"""GUI side of the solver: BC parameter dialog, Solver/Initialization/Convergence tabs and the process controller.

The solver always runs in a separate process (cfd.solver.run); the GUI only parses its stdout.
"""
from __future__ import annotations

import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, QProcess, QTimer, Qt, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QGroupBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout, QHBoxLayout, QLabel, QLineEdit,
                               QMessageBox, QPushButton, QSpinBox, QVBoxLayout, QWidget)

from ..core import units
from ..core.case import (BC_REGISTRY, DEFAULT_NUTILDA_RATIO, FARFIELD_OPTIONAL, OPTIONAL_BC_PARAMS, TURB_INFLOW_BCS, TURB_INFLOW_PARAMS)
from ..mesh.io import write_mesh
from ..physics.capabilities import check_selection
from .brand import branded_dialog_layout

ROOT = Path(__file__).resolve().parents[2]


def BCParamsDialog(patch: str, bc_type: str, params: dict, p_operating: float, parent=None, turbulence: str | None = None,
                   rho: float | None = None, mu: float | None = None):
    """Boundary-condition editor: Fluent-style dialogs for velocity inlet, pressure outlet and far-field, generic otherwise."""
    if bc_type in ("velocity_inlet", "pressure_outlet", "farfield"):
        return FluentBCDialog(patch, bc_type, params, p_operating, parent, turbulence, rho, mu)
    return GenericBCDialog(patch, bc_type, params, p_operating, parent)


class FluentBCDialog(QDialog):
    """Velocity Inlet / Pressure Outlet / Far-field with the input fields and names used by ANSYS Fluent (values stored in SI)."""
    VSPEC = [("Magnitude and Direction", "mag_dir"), ("Components", "components"), ("Magnitude, Normal to Boundary", "normal")]

    def __init__(self, patch, bc_type, params, p_operating, parent=None, turbulence=None, rho=None, mu=None):
        super().__init__(parent)
        import math
        from PySide6.QtWidgets import QGroupBox
        from ..physics.turbulence_bc import DEFAULTS, METHOD_LABELS
        title = {"velocity_inlet": "Velocity Inlet", "pressure_outlet": "Pressure Outlet", "farfield": "Velocity Far-Field (dış sınır)"}[bc_type]
        self.setWindowTitle(f"{title} - {patch}")
        lay = branded_dialog_layout(self, f"{patch}: {title}")
        self.bc_type, self.p_op, self.params0 = bc_type, p_operating, dict(params)
        self.turbulence = turbulence or getattr(getattr(getattr(parent, "case", None), "physics", None), "turbulence", "laminar")
        self.rho, self.mu = rho, mu
        intro = {"velocity_inlet": "Bu sınırdan akış içeri girer: hızın büyüklüğünü ve yönünü, türbülanslı akışta ayrıca gelen akışın türbülans "
                                   "seviyesini verirsiniz.",
                 "pressure_outlet": "Bu sınırdan akış çıkar: yalnızca statik basınç (gauge) verilir. Türbülans değerleri yalnızca bir yerde akış "
                                    "dışarıdan geri girerse (backflow) kullanılır; varsayılan değerler genellikle yeterlidir.",
                 "farfield": "Kanadı çevreleyen dış sınır: serbest akım hızı ve hücum açısı verilir. Akışın girdiği kısım otomatik olarak "
                             "hız girişi, çıktığı kısım basınç çıkışı gibi davranır (u∞·n işaretine göre)."}[bc_type]
        lb = QLabel(intro); lb.setWordWrap(True); lay.addWidget(lb)
        # ---------------- Momentum
        gm = QGroupBox("Momentum")
        fm = QFormLayout(gm)
        self.vspec = self.vel = self.angle = self.vx = self.vy = None
        if bc_type in ("velocity_inlet", "farfield"):
            self.vel = QDoubleSpinBox(); self.vel.setRange(0.0, 1e6); self.vel.setDecimals(6)
            self.vel.setValue(float(params.get("velocity_magnitude", 0.0)))
            self.angle = QDoubleSpinBox(); self.angle.setRange(-180, 180); self.angle.setDecimals(4); self.angle.setSuffix(" °")
            if bc_type == "farfield":
                self.angle.setValue(math.degrees(float(params.get("aoa", 0.0))))
                fm.addRow("Velocity Magnitude [m/s]", self.vel)
                fm.addRow("Angle of Attack (hücum açısı, x ekseninden)", self.angle)
            else:
                self.vspec = QComboBox()
                for lab, key in self.VSPEC:
                    self.vspec.addItem(lab, key)
                has_dir = "direction_x" in params or "direction_y" in params
                dx, dy = float(params.get("direction_x", 1.0)), float(params.get("direction_y", 0.0))
                self.angle.setValue(math.degrees(math.atan2(dy, dx)))
                self.vx = QDoubleSpinBox(); self.vy = QDoubleSpinBox()
                for sp in (self.vx, self.vy):
                    sp.setRange(-1e6, 1e6); sp.setDecimals(6)
                U = float(params.get("velocity_magnitude", 0.0))
                nrm = math.hypot(dx, dy) or 1.0
                self.vx.setValue(U * dx / nrm); self.vy.setValue(U * dy / nrm)
                self.vspec.setCurrentIndex(0 if (has_dir or "velocity_magnitude" not in params) else 2)
                fm.addRow("Velocity Specification Method", self.vspec)
                fm.addRow("Velocity Magnitude [m/s]", self.vel)
                fm.addRow("Flow Direction: angle (x ekseninden)", self.angle)
                fm.addRow("X-Velocity [m/s]", self.vx)
                fm.addRow("Y-Velocity [m/s]", self.vy)
                self.vspec.currentIndexChanged.connect(self._vspec_changed)
                self._vspec_changed()
        self.gauge = None
        if bc_type in ("pressure_outlet", "farfield"):
            self.gauge = QDoubleSpinBox(); self.gauge.setRange(-1e9, 1e9); self.gauge.setDecimals(4)
            self.gauge.setValue(float(params.get("static_pressure_abs", p_operating)) - p_operating)
            fm.addRow("Gauge Pressure [Pa]", self.gauge)
            fm.addRow(QLabel(f"(gauge = mutlak basınç − operating basınç {p_operating:g} Pa; dış akışta 0 bırakın)"))
        lay.addWidget(gm)
        # ---------------- Turbulence
        gt = QGroupBox("Turbulence" + (" (backflow / geri akış)" if bc_type == "pressure_outlet" else ""))
        ft = QFormLayout(gt)
        self.t_method = QComboBox()
        sa = self.turbulence == "spalart_allmaras"
        methods = ["intensity_viscosity_ratio", "intensity_length_scale"] + (["viscosity_ratio", "modified_turbulent_viscosity"] if sa else [])
        for m in methods:
            self.t_method.addItem(METHOD_LABELS[m], m)
        cur = params.get("turb_method", DEFAULTS["turb_method"])
        self.legacy_nt = "nutilda_ratio" in params and "turb_method" not in params
        if self.legacy_nt and sa:
            cur = "modified_turbulent_viscosity"
        self.t_method.setCurrentIndex(max(0, self.t_method.findData(cur)))
        self.t_int = QDoubleSpinBox(); self.t_int.setRange(0.0, 100.0); self.t_int.setDecimals(4); self.t_int.setSuffix(" %")
        self.t_int.setValue(100.0 * float(params.get("turb_intensity", DEFAULTS["turb_intensity"])))
        self.t_ratio = QDoubleSpinBox(); self.t_ratio.setRange(0.0, 1e6); self.t_ratio.setDecimals(4)
        self.t_ratio.setValue(float(params.get("turb_viscosity_ratio", DEFAULTS["turb_viscosity_ratio"])))
        self.t_len = QDoubleSpinBox(); self.t_len.setRange(1e-9, 1e6); self.t_len.setDecimals(6); self.t_len.setSuffix(" m")
        self.t_len.setValue(float(params.get("turb_length_scale", DEFAULTS["turb_length_scale"])))
        self.t_nt = QDoubleSpinBox(); self.t_nt.setRange(0.0, 1e3); self.t_nt.setDecimals(10); self.t_nt.setSuffix(" m²/s")
        nu = (mu / rho) if (mu and rho) else 1.5e-5
        self.t_nt.setValue(float(params.get("nutilda", float(params.get("nutilda_ratio", 3.0)) * nu)))
        ft.addRow("Specification Method", self.t_method)
        self.t_rows = {}
        for key, lab, wdg in (("int", "Turbulent Intensity", self.t_int), ("ratio", "Turbulent Viscosity Ratio (μt/μ)", self.t_ratio),
                              ("len", "Turbulent Length Scale", self.t_len), ("nt", "Modified Turbulent Viscosity ν̃", self.t_nt)):
            lbw = QLabel(lab)
            ft.addRow(lbw, wdg)
            self.t_rows[key] = (lbw, wdg)
        self.t_preview = QLabel(""); self.t_preview.setWordWrap(True)
        ft.addRow(self.t_preview)
        help_txt = ("Türbülans neden girilir? Türbülans modeli, sınırdan içeri giren akışın ne kadar 'çalkantılı' olduğunu bilmek zorundadır "
                    "(k: türbülans kinetik enerjisi, ε/ω: sönüm hızı). Fluent'teki gibi bunları doğrudan değil, iki sezgisel sayıyla verirsiniz: "
                    "Turbulent Intensity = hız dalgalanmasının ortalama hıza oranı; Turbulent Viscosity Ratio = türbülans viskozitesinin "
                    "moleküler viskoziteye oranı. Fluent varsayılanı %5 ve 10'dur. Rüzgâr tüneli / serbest uçuş (airfoil) için tipik: %0.05-%1 ve 1-10.")
        if self.turbulence == "laminar":
            help_txt = "Laminar model seçili: bu değerler kullanılmaz. " + help_txt
        hl = QLabel(help_txt); hl.setWordWrap(True); hl.setStyleSheet("color: #555; font-size: 11px;")
        ft.addRow(hl)
        lay.addWidget(gt)
        if bc_type == "pressure_outlet":
            note = QLabel("Sıcaklık: yalnızca enerji denklemi açık olduğunda gerekir. Sıkıştırılamaz akışta sıcaklık akışı etkilemediği için "
                          "bu sürümde sorulmaz.")
            note.setWordWrap(True); note.setStyleSheet("color: #555; font-size: 11px;")
            lay.addWidget(note)
        for wdg in (self.t_int, self.t_ratio, self.t_len, self.t_nt):
            wdg.valueChanged.connect(self._update_turb)
        self.t_method.currentIndexChanged.connect(self._update_turb)
        if self.vel is not None:
            self.vel.valueChanged.connect(self._update_turb)
        self._update_turb()
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)

    def _vspec_changed(self, *_):
        m = self.vspec.currentData()
        self.vel.setEnabled(m != "components")
        self.angle.setEnabled(m == "mag_dir")
        self.vx.setEnabled(m == "components")
        self.vy.setEnabled(m == "components")

    def _update_turb(self, *_):
        m = self.t_method.currentData()
        show = {"intensity_viscosity_ratio": ("int", "ratio"), "intensity_length_scale": ("int", "len"), "viscosity_ratio": ("ratio",),
                "modified_turbulent_viscosity": ("nt",)}[m]
        for key, (lbw, wdg) in self.t_rows.items():
            lbw.setVisible(key in show)
            wdg.setVisible(key in show)
        if self.rho and self.mu:
            try:
                from ..physics.turbulence_bc import inflow_values
                p = self._turb_params()
                U = self.vel.value() if self.vel is not None else float(self.params0.get("velocity_magnitude", 1.0))
                v = inflow_values(p, max(U, 1e-9), self.rho, self.mu)
                self.t_preview.setText(f"Hesaplanan: k = {v['k']:.4g} m²/s², ε = {v['eps']:.4g} m²/s³, ω = {v['omega']:.4g} 1/s, "
                                       f"ν̃ = {v['nt']:.4g} m²/s, μt/μ = {v['mut_ratio']:.4g}")
            except Exception as exc:
                self.t_preview.setText(str(exc))

    def _turb_params(self) -> dict:
        m = self.t_method.currentData()
        p = {"turb_method": m, "turb_intensity": self.t_int.value() / 100.0, "turb_viscosity_ratio": self.t_ratio.value(),
             "turb_length_scale": self.t_len.value()}
        if m == "modified_turbulent_viscosity":
            p["nutilda"] = self.t_nt.value()
        return p

    def values_si(self) -> dict:
        import math
        out = {}
        if self.bc_type == "farfield":
            out["velocity_magnitude"] = self.vel.value()
            out["aoa"] = math.radians(self.angle.value())
        elif self.bc_type == "velocity_inlet":
            m = self.vspec.currentData()
            if m == "components":
                vx, vy = self.vx.value(), self.vy.value()
                U = math.hypot(vx, vy)
                out.update(velocity_magnitude=U, direction_x=(vx / U if U else 1.0), direction_y=(vy / U if U else 0.0))
            elif m == "mag_dir":
                a = math.radians(self.angle.value())
                out.update(velocity_magnitude=self.vel.value(), direction_x=math.cos(a), direction_y=math.sin(a))
            else:
                out["velocity_magnitude"] = self.vel.value()
        if self.gauge is not None:
            out["static_pressure_abs"] = units.gauge_to_absolute(self.gauge.value(), self.p_op)
        out.update(self._turb_params())
        return out


class GenericBCDialog(QDialog):
    """Edit the parameters of one patch's boundary condition (values stored in SI)."""

    def __init__(self, patch: str, bc_type: str, params: dict, p_operating: float, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"BC parametreleri - {patch}")
        lay = branded_dialog_layout(self, f"{patch}: {bc_type}")
        self.p_op = p_operating
        self.rows: dict[str, tuple] = {}
        form = QFormLayout()
        lay.addLayout(form)
        spec = BC_REGISTRY.get(bc_type, {})
        if not spec:
            lay.addWidget(QLabel("Bu BC tipi için parametre yok."))
        for name, (quantity, desc) in spec.items():
            row = QHBoxLayout()
            sp = QDoubleSpinBox()
            sp.setRange(-1e12, 1e12)
            sp.setDecimals(6)
            sp.setSingleStep(0.1)
            cu = QComboBox()
            cu.addItems(units.units_for(quantity))
            si_unit = {"velocity": "m/s", "pressure": "Pa", "temperature": "K", "mass_flow": "kg/s", "angle": "rad",
                       "dimensionless": "-", "heat_flux": "W/m2"}.get(quantity, units.units_for(quantity)[0])
            cu.setCurrentText(si_unit)
            gauge = None
            cur = params.get(name)
            if quantity == "angle":                         # engineers enter angles in degrees; stored in rad
                cu.setCurrentText("deg")
                if cur is not None:
                    cur = float(cur) * 180.0 / np.pi
            if name.endswith("pressure_abs"):
                gauge = QComboBox()
                gauge.addItems(["gauge", "absolute"])
                gauge.setCurrentText("gauge")                 # engineers normally think "0 gauge at the outlet"; absolute 0 would be a vacuum
                if cur is not None:
                    cur = float(cur) - p_operating            # show the stored absolute value as gauge
            if cur is not None:
                sp.setValue(float(cur))
            row.addWidget(sp, 2)
            row.addWidget(cu, 1)
            if gauge is not None:
                row.addWidget(gauge, 1)
            form.addRow(desc + f"  [{name}]", row)
            self.rows[name] = (quantity, sp, cu, gauge)
        # optional parameters (e.g. inlet flow direction): used only when the box is ticked
        self.opt_rows: dict[str, QDoubleSpinBox] = {}
        opt = OPTIONAL_BC_PARAMS.get(bc_type, {})
        self.use_opt = None
        if opt:
            from PySide6.QtWidgets import QCheckBox
            self.use_opt = QCheckBox("Akış yönünü vektörle belirt (aksi halde sınıra dik, içeri doğru)")
            self.use_opt.setChecked(any(k in params for k in opt))
            lay.addWidget(self.use_opt)
            self.aoa = QDoubleSpinBox(); self.aoa.setRange(-180, 180); self.aoa.setDecimals(3); self.aoa.setSuffix(" °")
            of = QFormLayout()
            of.addRow("Hücum açısı (x-y düzleminde; vektörü doldurur)", self.aoa)
            for name, (quantity, desc) in opt.items():
                sp = QDoubleSpinBox(); sp.setRange(-1e6, 1e6); sp.setDecimals(10)
                sp.setValue(float(params.get(name, 1.0 if name == "direction_x" else 0.0)))
                of.addRow(desc + f"  [{name}]", sp)
                self.opt_rows[name] = sp
            lay.addLayout(of)

            def from_aoa(deg):
                import math
                self.opt_rows["direction_x"].setValue(math.cos(math.radians(deg)))
                self.opt_rows["direction_y"].setValue(math.sin(math.radians(deg)))
            self.aoa.valueChanged.connect(from_aoa)
            lay.addWidget(QLabel("Vektör normalize edilir; büyüklük 'velocity_magnitude' ile verilir. Dış akışta (kanat) serbest akım yönü burada girilir."))
        # farfield: optional freestream pressure (gauge), default = operating pressure
        self.ff_p = None
        if bc_type == "farfield":
            ff = QFormLayout()
            self.ff_p = QDoubleSpinBox(); self.ff_p.setRange(-1e9, 1e9); self.ff_p.setDecimals(4); self.ff_p.setSuffix(" Pa (gauge)")
            self.ff_p.setValue(float(params.get("static_pressure_abs", p_operating)) - p_operating)
            ff.addRow("Serbest akım statik basıncı", self.ff_p)
            lay.addLayout(ff)
            lay.addWidget(QLabel("Farfield: u∞·n < 0 olan yüzler hız girişi (u = u∞), diğerleri basınç çıkışı (p = p∞) olarak çalışır.\n"
                                 "Sınıflandırma çözüm başında yapılır ve sabit kalır. Hücum açısı x-y düzleminde, x ekseninden ölçülür."))
        # turbulence inflow value (Spalart-Allmaras)
        self.nt_ratio = None
        if bc_type in TURB_INFLOW_BCS:
            tf = QFormLayout()
            self.nt_ratio = QDoubleSpinBox(); self.nt_ratio.setRange(0.0, 1e6); self.nt_ratio.setDecimals(4)
            self.nt_ratio.setValue(float(params.get("nutilda_ratio", DEFAULT_NUTILDA_RATIO)))
            tf.addRow(TURB_INFLOW_PARAMS["nutilda_ratio"][1] + ("  [geri akışta]" if bc_type == "pressure_outlet" else ""), self.nt_ratio)
            lay.addLayout(tf)
            lay.addWidget(QLabel("Yalnız Spalart-Allmaras'ta kullanılır. ν̃/ν = 3 → μt/μ ≈ 0.21 (NASA TMR önerisi; 3-5 aralığı olağandır)."))
        if any(r[3] is not None for r in self.rows.values()):
            lay.addWidget(QLabel(f"Operating (referans) basınç = {p_operating:g} Pa. 'gauge' seçilirse absolute = gauge + operating."))
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)

    def values_si(self) -> dict:
        out = {}
        for name, (quantity, sp, cu, gauge) in self.rows.items():
            v = float(units.to_si(sp.value(), quantity, cu.currentText()))
            if gauge is not None and gauge.currentText() == "gauge":
                v = units.gauge_to_absolute(v, self.p_op)
            out[name] = v
        if self.use_opt is not None and self.use_opt.isChecked():
            for name, sp in self.opt_rows.items():
                out[name] = sp.value()
        if self.ff_p is not None:
            out["static_pressure_abs"] = units.gauge_to_absolute(self.ff_p.value(), self.p_op)
        if self.nt_ratio is not None:
            out["nutilda_ratio"] = self.nt_ratio.value()
        return out


def _update_turb_controls(win) -> None:
    """Show only the relaxation factors / scheme rows of the selected turbulence model (Fluent shows the same)."""
    if not hasattr(win, "sp_ak"):
        return
    t = win.case.physics.turbulence
    two = t in ("k_epsilon", "rng_k_epsilon", "realizable_k_epsilon", "k_omega", "sst_k_omega")
    sa = t == "spalart_allmaras"
    win.lbl_ae.setText("Specific Dissipation Rate (ω)" if t in ("k_omega", "sst_k_omega") else "Turbulent Dissipation Rate (ε)")
    for wdg, on in ((win.sp_ak, two), (win.lbl_ak, two), (win.sp_ae, two), (win.lbl_ae, two), (win.sp_ant, sa), (win.lbl_ant, sa),
                    (win.sp_amut, two or sa), (win.lbl_amut, two or sa), (win.cb_conv_t, two or sa), (win.lbl_conv_t, two or sa)):
        wdg.setVisible(on)
    win.lbl_conv_t.setText({"spalart_allmaras": "Modified Turbulent Viscosity (ν̃)"}.get(
        t, "Turbulent Kinetic Energy / " + ("Specific Dissipation Rate (k, ω)" if t in ("k_omega", "sst_k_omega") else "Dissipation Rate (k, ε)")))


def current_solver_dict(w) -> dict:
    """Solver / initialisation / convergence settings as shown in the GUI (stored in the case)."""
    tg = {n: t for n, t in w.res_table.targets.items()}
    init = {"velocity": [w.sp_u0.value(), w.sp_v0.value()], "pressure": w.sp_p0.value()}
    cf = w.cb_init_from.currentData() if hasattr(w, "cb_init_from") else None
    if cf:
        init["compute_from"] = cf
    return {"engine": w.cb_engine.currentText(),
            "incompressible": dict(coupling=w.cb_coupling.currentData(), convection=w.cb_conv.currentData(), alpha_u=w.sp_au.value(),
                                   alpha_p=w.sp_ap.value(), max_iterations=w.sp_maxit.value(), residual_targets=tg),
            "initialization": init,
            "turbulence": {"alpha_nt": w.sp_ant.value(), "alpha_k": w.sp_ak.value(), "alpha_e": w.sp_ae.value(),
                           "alpha_mut": w.sp_amut.value(), "scheme": w.cb_conv_t.currentData()},
            "force_every": 1, "reference_temperature": 288.15,
            "force_convergence": {"enabled": w.ck_fconv.isChecked(), "tol": w.sp_fconv_tol.value(), "window": w.sp_fconv_win.value()}}


def refresh_init_from(win) -> None:
    """Fill the 'Compute from' list with the inflow boundaries and show the turbulence values that the initialisation will use."""
    if not hasattr(win, "cb_init_from"):
        return
    win._initialized = False          # boundary conditions / model changed: the next run initialises again unless the user does
    cur = win.cb_init_from.currentData()
    names = [n for n, bc in win.case.boundary_conditions.items() if bc.get("type") in ("farfield", "velocity_inlet")]
    win.cb_init_from.blockSignals(True)
    win.cb_init_from.clear()
    for n in names:
        win.cb_init_from.addItem(f"{n} ({win.case.boundary_conditions[n]['type']})", n)
    if cur in names:
        win.cb_init_from.setCurrentIndex(names.index(cur))
    else:
        ff = [i for i, n in enumerate(names) if win.case.boundary_conditions[n]["type"] == "farfield"]
        if ff:
            win.cb_init_from.setCurrentIndex(ff[0])
    win.cb_init_from.blockSignals(False)
    n = win.cb_init_from.currentData()
    t = win.case.physics.turbulence
    if not n or t == "laminar":
        win.init_turb_label.setText("")
        return
    try:
        from ..physics.turbulence_bc import inflow_values
        from .aero_panel import _material_props
        rho, mu, _ = _material_props(win)
        par = win.case.boundary_conditions[n].get("params", {})
        v = inflow_values(par, float(par.get("velocity_magnitude", 1.0)), rho, mu)
        if t == "spalart_allmaras":
            txt = f"ν̃ = {v['nt']:.4g} m²/s"
        elif t in ("k_omega", "sst_k_omega"):
            txt = f"k = {v['k']:.4g} m²/s², ω = {v['omega']:.4g} 1/s"
        else:
            txt = f"k = {v['k']:.4g} m²/s², ε = {v['eps']:.4g} m²/s³"
        win.init_turb_label.setText(f"Türbülans başlangıcı ('{n}' sınırından): {txt}  (μt/μ = {v['mut_ratio']:.3g})")
    except Exception as exc:
        win.init_turb_label.setText(f"Türbülans başlangıcı hesaplanamadı: {exc}")


def set_combo_data(cb, value) -> None:
    """Select the item whose data is ``value`` (adds an 'advanced' entry for legacy values not offered in the list)."""
    i = cb.findData(value)
    if i < 0:
        cb.addItem(f"{value} (gelişmiş)", value)
        i = cb.count() - 1
    cb.setCurrentIndex(i)


def build_solver_tabs(win) -> None:
    """Fill the Solver / Initialization / Convergence tabs of ``win`` with real controls."""
    # ---- Solver
    lay = win._tab_widgets["Solver"].layout()
    while lay.count():
        item = lay.takeAt(0)
        if item.widget():
            item.widget().deleteLater()
    from PySide6.QtWidgets import QGroupBox
    from PySide6.QtCore import Qt as _Qt

    def help_label(text):
        lb = QLabel(text)
        lb.setWordWrap(True)
        lb.setStyleSheet("color: #555; font-size: 11px;")
        return lb

    # ---------------- Solution Methods (Çözüm Yöntemleri)
    gm = QGroupBox("Solution Methods (Çözüm Yöntemleri)")
    fm = QFormLayout(gm)
    win.cb_coupling = QComboBox()
    win.cb_coupling.addItem("SIMPLE", "simple")
    win.cb_coupling.addItem("SIMPLEC", "simplec")
    win.cb_coupling.setToolTip("Pressure-Velocity Coupling Scheme: basınç ve hızı her iterasyonda birbirine uyduran algoritma.\n"
                               "SIMPLE: en sağlam; SIMPLEC: daha hızlı yakınsar, basınç gevşetmesi 1'e yakın kullanılabilir.")
    fm.addRow("Pressure-Velocity Coupling (basınç-hız bağlaşımı)", win.cb_coupling)
    fm.addRow("Gradient (gradyan)", QLabel("Green-Gauss Cell Based"))
    fm.addRow("Pressure (basınç)", QLabel("Standard (Rhie-Chow enterpolasyonu)"))
    win.cb_conv = QComboBox()
    win.cb_conv.addItem("Second Order Upwind", "limited_linear_upwind")
    win.cb_conv.addItem("First Order Upwind", "upwind")
    win.cb_conv.setToolTip("Momentum denkleminde hücre yüzündeki hızın nasıl tahmin edileceği.\n"
                           "First Order Upwind: akış yönündeki komşu hücrenin değeri alınır; çok sağlam ama sayısal difüzyonu yüksek "
                           "(direnç biraz fazla çıkar). Başlangıçta veya ıraksayan durumlarda kullanılır.\n"
                           "Second Order Upwind: komşu hücre + gradyan düzeltmesi (sınırlayıcılı); doğru sonuç için standart seçim.")
    fm.addRow("Momentum", win.cb_conv)
    win.cb_conv_t = QComboBox()
    win.cb_conv_t.addItem("First Order Upwind", "upwind")
    win.cb_conv_t.addItem("Second Order Upwind", "limited_linear_upwind")
    win.cb_conv_t.setToolTip("Türbülans denklemleri (k, ε/ω veya ν̃) için aynı seçim. Fluent'te de türbülans için çoğunlukla önce "
                             "First Order ile başlanır, gerekirse Second Order'a geçilir.")
    win.lbl_conv_t = QLabel("Turbulence (k, ε, ω, ν̃)")
    fm.addRow(win.lbl_conv_t, win.cb_conv_t)
    win.cb_engine = QComboBox(); win.cb_engine.addItems(["auto", "cpp", "python"])
    win.cb_engine.setVisible(False)            # kept for scripted cases; the C++ core is always used for turbulent flow
    lay.addWidget(gm)

    # ---------------- Solution Controls (Under-Relaxation Factors)
    gc = QGroupBox("Solution Controls - Under-Relaxation Factors (gevşetme katsayıları)")
    fc = QFormLayout(gc)

    def urf(val, tip):
        sp = QDoubleSpinBox(); sp.setRange(0.05, 1.0); sp.setSingleStep(0.05); sp.setDecimals(2); sp.setValue(val); sp.setToolTip(tip)
        return sp
    win.sp_ap = urf(0.3, "Pressure: her iterasyonda basınç düzeltmesinin ne kadarının uygulanacağı (SIMPLE için tipik 0.3).")
    win.sp_au = urf(0.7, "Momentum: yeni hız çözümünün ne kadarının alınacağı (tipik 0.7).")
    win.sp_ak = urf(0.8, "Turbulent Kinetic Energy (k) denklemi için (tipik 0.8).")
    win.sp_ae = urf(0.8, "Turbulent Dissipation Rate (ε) / Specific Dissipation Rate (ω) denklemi için (tipik 0.8).")
    win.sp_ant = urf(0.8, "Modified Turbulent Viscosity (ν̃, Spalart-Allmaras) denklemi için (tipik 0.8).")
    win.sp_amut = urf(0.6, "Turbulent Viscosity (μt): türbülans viskozitesinin her iterasyonda ne kadar güncelleneceği. Fluent varsayılanı 1; "
                           "bu çözücüde 0.6 RNG/Realizable k-ε'nin tam yakınsamasını sağlar.")
    fc.addRow("Pressure (basınç)", win.sp_ap)
    fc.addRow("Momentum", win.sp_au)
    win.lbl_ak, win.lbl_ae, win.lbl_ant, win.lbl_amut = (QLabel(t) for t in ("Turbulent Kinetic Energy (k)", "Turbulent Dissipation Rate (ε)",
                                                                           "Modified Turbulent Viscosity (ν̃)", "Turbulent Viscosity (μt)"))
    fc.addRow(win.lbl_ak, win.sp_ak)
    fc.addRow(win.lbl_ae, win.sp_ae)
    fc.addRow(win.lbl_ant, win.sp_ant)
    fc.addRow(win.lbl_amut, win.sp_amut)
    gcl = gc.layout()
    gcl.addRow(help_label("Under-relaxation nedir? Çözücü her iterasyonda yeni bir çözüm hesaplar ama eski çözümün yerine doğrudan koymaz: "
                          "yeni = eski + α·(hesaplanan − eski). α = 1 tam adım (hızlı ama ıraksayabilir), α küçüldükçe daha küçük ve daha "
                          "güvenli adımlar atılır (yavaş ama kararlı). Nihai sonucu değiştirmez, yalnızca oraya nasıl gidildiğini değiştirir. "
                          "Çözüm ıraksarsa önce Pressure 0.2, Momentum 0.5'e düşürün."))
    lay.addWidget(gc)

    def coupling_changed(*_):
        if win.cb_coupling.currentData() == "simplec":
            win.sp_au.setValue(0.9); win.sp_ap.setValue(0.9)
        else:
            win.sp_au.setValue(0.7); win.sp_ap.setValue(0.3)
    win.cb_coupling.currentIndexChanged.connect(coupling_changed)

    # ---------------- Run Calculation
    gr = QGroupBox("Run Calculation (hesaplama)")
    fr = QFormLayout(gr)
    win.sp_maxit = QSpinBox(); win.sp_maxit.setRange(1, 1_000_000); win.sp_maxit.setValue(3000)
    win.sp_maxit.setToolTip("Number of Iterations: en fazla bu kadar iterasyon yapılır; residual hedeflerine ulaşılırsa daha önce durur.")
    fr.addRow("Number of Iterations (iterasyon sayısı)", win.sp_maxit)
    lay.addWidget(gr)
    row = QHBoxLayout()
    win.btn_run, win.btn_pause, win.btn_resume, win.btn_stop = (QPushButton(t) for t in ("Çalıştır", "Duraklat", "Devam", "Durdur"))
    for b in (win.btn_run, win.btn_pause, win.btn_resume, win.btn_stop):
        row.addWidget(b)
    lay.addLayout(row)
    win.solver_state = QLabel("Durum: hazır")
    win.solver_state.setWordWrap(True)
    win.solver_state.setTextInteractionFlags(_Qt.TextSelectableByMouse)
    lay.addWidget(win.solver_state)
    lay.addWidget(help_label("Kararlı (steady), sıkıştırılamaz akış. CL, CD ve CM her iterasyonda hesaplanır (Kuvvetler sekmesi). "
                             "Kullanılacak çekirdek sayısı alt paneldeki 'Kaynaklar' sekmesinden seçilir."))
    lay.addStretch(1)
    win.update_turb_controls = lambda: _update_turb_controls(win)
    _update_turb_controls(win)
    # ---- Initialization
    lay = win._tab_widgets["Initialization"].layout()
    while lay.count():
        item = lay.takeAt(0)
        if item.widget():
            item.widget().deleteLater()
    gi = QGroupBox("Standard Initialization (başlangıç değerleri)")
    f2 = QFormLayout(gi)
    win.cb_init_from = QComboBox()
    win.cb_init_from.setToolTip("Compute from: başlangıç hızı, basıncı ve türbülans değerleri seçilen sınırdan (ör. farfield veya inlet) "
                                "alınır. Dış akışta her zaman serbest akım sınırını seçin.")
    f2.addRow("Compute from (şuradan hesapla)", win.cb_init_from)
    win.sp_u0, win.sp_v0, win.sp_p0 = (QDoubleSpinBox() for _ in range(3))
    for sp in (win.sp_u0, win.sp_v0, win.sp_p0):
        sp.setRange(-1e9, 1e9); sp.setDecimals(6)
    f2.addRow("X Velocity [m/s]", win.sp_u0)
    f2.addRow("Y Velocity [m/s]", win.sp_v0)
    f2.addRow("Gauge Pressure [Pa]", win.sp_p0)
    win.init_turb_label = QLabel("")
    win.init_turb_label.setWordWrap(True)
    f2.addRow(win.init_turb_label)
    lay.addWidget(gi)
    b_free = QPushButton("Initialize (seçilen sınırdan değerleri al)")

    def from_freestream(quiet: bool = False) -> bool:
        import math
        name = win.cb_init_from.currentData()
        bc = win.case.boundary_conditions.get(name or "", {})
        par = bc.get("params", {})
        U = par.get("velocity_magnitude")
        if U is None:
            if not quiet:
                QMessageBox.information(win, "Başlatma", "Farfield veya velocity inlet sınırı (hız büyüklüğü girilmiş) seçin.")
            return False
        if bc.get("type") == "farfield":
            a = float(par.get("aoa", 0.0))
        elif "direction_x" in par or "direction_y" in par:
            a = math.atan2(par.get("direction_y", 0.0), par.get("direction_x", 0.0))
        else:
            a = 0.0
        win.sp_u0.setValue(U * math.cos(a)); win.sp_v0.setValue(U * math.sin(a))
        pa = par.get("static_pressure_abs")
        win.sp_p0.setValue((pa - win.case.reference.operating_pressure) if pa is not None else 0.0)
        refresh_init_from(win)
        win._initialized = True
        return True
    b_free.clicked.connect(lambda: from_freestream())
    win.init_from_freestream = from_freestream
    lay.addWidget(b_free)
    win.ck_restart = QPushButton("Önceki çözümden devam (restart.npz seç)…")
    win.restart_path = ""
    lay.addWidget(win.ck_restart)
    win.restart_label = QLabel("Restart: yok (standart başlatma)")
    lay.addWidget(win.restart_label)
    lay.addWidget(QLabel("Uygulanan: Standard Initialization ve restart. Hybrid/patch başlatma henüz yok."))
    lay.addStretch(1)
    # ---- Convergence
    lay = win._tab_widgets["Convergence"].layout()
    while lay.count():
        item = lay.takeAt(0)
        if item.widget():
            item.widget().deleteLater()
    lay.addWidget(QLabel("Yakınsama hedefleri alt paneldeki 'Residual değerleri' tablosunda denklem başına düzenlenir.\n"
                         "Çözüm, tüm residual'lar hedeflerinin altına inince (ve açıksa CL/CD de sabitlenince) durur."))
    row = QHBoxLayout()
    win.ed_all_target = QLineEdit("1e-6")
    b = QPushButton("Hepsine uygula")
    row.addWidget(QLabel("Tüm denklemler:")); row.addWidget(win.ed_all_target); row.addWidget(b)
    lay.addLayout(row)

    def apply_all():
        try:
            v = float(win.ed_all_target.text())
        except ValueError:
            return
        t = win.res_table
        for r in range(t.rowCount()):
            t.item(r, 2).setText(f"{v:.1e}")
    b.clicked.connect(apply_all)
    box = QGroupBox("Kuvvet katsayısı kriteri (Fluent: Report Definition - Convergence Conditions)")
    fl = QFormLayout(box)
    win.ck_fconv = QCheckBox("CL ve CD de sabitlenmeden durma")
    win.ck_fconv.setChecked(True)
    win.sp_fconv_tol = QDoubleSpinBox()
    win.sp_fconv_tol.setDecimals(6)
    win.sp_fconv_tol.setRange(1e-6, 0.1)
    win.sp_fconv_tol.setSingleStep(1e-4)
    win.sp_fconv_tol.setValue(1e-4)
    win.sp_fconv_win = QSpinBox()
    win.sp_fconv_win.setRange(20, 100000)
    win.sp_fconv_win.setValue(200)
    fl.addRow(win.ck_fconv)
    fl.addRow("Stop Criterion (göreli değişim)", win.sp_fconv_tol)
    fl.addRow("Previous Values to Consider (iterasyon)", win.sp_fconv_win)
    expl = QLabel("Residual'lar hedefin altına indiği halde kaldırma kuvveti hâlâ yavaşça değişebilir (kanat etrafındaki dolaşımın "
                  "oturması uzun sürer). Bu kriter açıkken çözüm, son N iterasyonda CL ve CD'nin değişimi (maks − min) "
                  "tol × max(|C|, 0.1 / 0.01) altına inmeden durmaz. Örnek: tol 1e-4, CL ≈ 0.44 → ΔCL < 4.4e-5.")
    expl.setWordWrap(True)
    fl.addRow(expl)
    lay.addWidget(box)
    lay.addWidget(QLabel("Not: yalnızca residual eğrisinin düşmesi doğruluk garantisi değildir; kütle dengesi, mesh bağımsızlığı ve "
                         "benchmark doğrulaması (docs/VALIDATION.md) ayrıca kontrol edilmelidir."))
    lay.addStretch(1)


class SolverController(QObject):
    """Owns the solver QProcess and streams its output into the monitor widgets."""
    finished_ok = Signal(dict)

    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self.proc: QProcess | None = None
        self._buf = ""
        self._pending: list[dict] = []
        self.out_dir = ""
        self._got_iter = False
        self.control_file = ""
        self._t_start = 0.0
        self._stage = "çözücü süreci başlatılıyor"
        self.timer = QTimer(self)
        self.timer.setInterval(100)
        self.timer.timeout.connect(self.flush)
        w = win
        self.last_restart = None                 # restart file of the last run (stopped / finished): "Devam" continues from it
        w.btn_run.clicked.connect(self._run_clicked)
        w.btn_pause.clicked.connect(lambda: self._send("pause"))
        w.btn_resume.clicked.connect(self._resume_clicked)
        w.btn_stop.clicked.connect(self.stop)
        w.ck_restart.clicked.connect(self._pick_restart)
        self._update_buttons(False)

    # -------------------------------------------------------------- helpers
    def running(self) -> bool:
        return self.proc is not None and self.proc.state() != QProcess.NotRunning

    def _update_buttons(self, running: bool, paused: bool = False):
        w = self.win
        w.btn_run.setEnabled(not running)
        w.btn_pause.setEnabled(running and not paused)
        # "Devam": after "Duraklat" it resumes the paused process; after "Durdur" it continues the stopped run from its restart file
        w.btn_resume.setEnabled((running and paused) or (not running and bool(getattr(self, "last_restart", None))))
        w.btn_stop.setEnabled(running)

    def _resume_clicked(self):
        if self.running():
            self._send("resume")
        else:
            self.continue_last()

    def continue_last(self):
        """Start a new solver process from the restart file of the previous (stopped) run: iterations go on where they stopped."""
        w = self.win
        rf = self.last_restart
        if not rf or not os.path.exists(rf):
            QMessageBox.information(w, "Devam", "Devam edilecek bir çözüm yok (restart dosyası bulunamadı). Çalıştır ile yeni çözüm başlatın.")
            self.last_restart = None
            self._update_buttons(False)
            return
        last = int(getattr(self, "_last_iters", 0) or 0)
        if last and w.sp_maxit.value() <= last:
            # 'Number of Iterations' is the TOTAL count (the restart keeps the iteration counter): give room to continue
            w.sp_maxit.setValue(last + max(1000, w.sp_maxit.value()))
            w.append_log(f"Iterasyon sayısı toplam sayıdır; devam için {w.sp_maxit.value()} yapıldı.")
        old = w.restart_path
        w.restart_path = rf
        try:
            self.start()
            w.append_log(f"Önceki çözümden devam ediliyor: {rf}")
        finally:
            w.restart_path = old

    def _run_clicked(self):
        """'Çalıştır' after a stopped run: ask, because it restarts from iteration 0."""
        w = self.win
        if self.last_restart and os.path.exists(self.last_restart) and not w.restart_path:
            mb = QMessageBox(w)
            mb.setIcon(QMessageBox.Warning)
            mb.setWindowTitle("Analiz sıfırdan başlayacak")
            mb.setText("Çalıştır'a basarsanız analiz 0. iterasyondan (sıfırdan) başlar; durdurduğunuz çözümdeki ilerleme kullanılmaz.\n\n"
                       "Kaldığı yerden devam etmek için 'Kaldığı yerden devam et'i seçin (Solver sekmesindeki 'Devam' düğmesi de aynı işi yapar).")
            b_cont = mb.addButton("Kaldığı yerden devam et", QMessageBox.AcceptRole)
            b_new = mb.addButton("Sıfırdan başlat", QMessageBox.DestructiveRole)
            mb.addButton("İptal", QMessageBox.RejectRole)
            mb.setDefaultButton(b_cont)
            mb.exec()
            c = mb.clickedButton()
            if c is b_cont:
                self.continue_last()
                return
            if c is not b_new:
                return
        self.start()

    def _pick_restart(self):
        from PySide6.QtWidgets import QFileDialog
        p, _ = QFileDialog.getOpenFileName(self.win, "Restart dosyası", "", "Restart (restart.npz cpp_restart.bin);;Hepsi (*)")
        self.win.restart_path = p
        self.win.restart_label.setText("Restart: " + (p or "yok (standart başlatma)"))

    def _send(self, word: str):
        if self.running():
            from ..solver.cpp_backend import write_control
            write_control(self.control_file, {"resume": "run"}.get(word, word))
            if word == "pause":
                self._update_buttons(True, paused=True)
                self.win.solver_state.setText("Durum: duraklatıldı")
            elif word == "resume":
                self._update_buttons(True, paused=False)
                self.win.solver_state.setText("Durum: çalışıyor")

    def stop(self):
        if self.running():
            self._send("stop")
            QTimer.singleShot(5000, lambda: self.proc.kill() if self.running() else None)

    def _estimate_reynolds(self):
        """Re = rho U L / mu from the REFERENCE values (Monitors tab): L = chord of the no-slip body walls, U = freestream.
        (v0.4 used the bounding box of every patch whose BC name started with 'wall', so slip walls on the outer boundary gave
        the domain size, e.g. 28 m, instead of the chord.) Returns (Re, U, L, rho) or None."""
        w = self.win
        try:
            from .aero_panel import _material_props, refresh_reference
            refresh_reference(w)
            r = w.case.reference
            rho, mu, _ = _material_props(w)
            if mu and r.velocity > 0 and r.length > 0:
                return r.density * r.velocity * r.length / mu, r.velocity, r.length, r.density
        except Exception:
            pass
        return None

    def _offer_supported_setup(self, ph):
        w = self.win
        dim_ok = w.mesh is not None and w.mesh.dim == 2
        txt = (f"Seçili model kombinasyonu henüz uygulanmadı:\n   {ph.time} / {ph.regime} / {ph.turbulence}"
               f"{' / enerji denklemi' if ph.energy else ''}\n\n"
               "Şu an çalışan kombinasyonlar: steady, incompressible, laminar veya Spalart-Allmaras (sabit yoğunluk ve viskozite; "
               "2B doğrulandı, 3B deneysel).\n"
               "k-ε / SST, sıkıştırılabilir akış, enerji denklemi ve geçici akış sonraki aşamalarda gelecek.\n\n")
        if not dim_ok:
            QMessageBox.critical(w, "Çözücü", txt + "Bu mesh 2B değil; çözücü şu an yalnızca 2B meshleri çözer.")
            return
        target = "laminar" if ph.turbulence in ("laminar", "les") else "spalart_allmaras"
        txt += (f"Modeller sekmesini çalışan kombinasyona (steady / incompressible / {target}) ayarlayayım mı?\n"
                + ("(Laminar çözüm yalnızca düşük Reynolds sayılarında anlamlıdır.)" if target == "laminar" else
                   "(Seçtiğiniz türbülans modeli henüz yok; en yakın çalışan RANS modeli Spalart-Allmaras'tır.)"))
        if QMessageBox.question(w, "Çözücü", txt, QMessageBox.Yes | QMessageBox.No, QMessageBox.No) == QMessageBox.Yes:
            w.cb_time.setCurrentText("steady")
            w.cb_regime.setCurrentText("incompressible")
            w.cb_turb.setCurrentText(target)
            w.ck_energy.setChecked(False)
            w.statusBar().showMessage(f"Modeller steady / incompressible / {target} olarak ayarlandı. Sınır koşullarını kontrol edip tekrar çalıştırın.")

    # ---------------------------------------------------------------- start
    def start(self):
        self._error = None
        w = self.win
        if self.running():
            return
        if w.mesh is None:
            QMessageBox.information(w, "Çözücü", "Önce bir mesh açın veya üretin.")
            return
        if w.report is None:
            QMessageBox.information(w, "Çözücü", "Mesh kalite analizi henüz bitmedi; birkaç saniye bekleyin.")
            return
        if not w.report.ok:
            QMessageBox.critical(w, "Çözücü", "Mesh kalite raporunda HATA var; önce düzeltin:\n" + "\n".join(i.message for i in w.report.errors))
            return
        names = [p.name for p in w.mesh.patches]
        ph = w.case.physics
        # 1) model combination the solver cannot run: explain and OFFER (never silently apply) the supported setup
        cap = [i for i in check_selection(w.mesh.dim, ph.regime, ph.time, ph.turbulence) if i.level in ("error", "warning")]
        if cap:
            self._offer_supported_setup(ph)
            return
        # 2) boundary conditions the incompressible solver does not support
        from ..solver.incompressible import SUPPORTED_BC
        bad = [f"  - {n}: {bc['type']}" for n, bc in w.case.boundary_conditions.items() if bc.get("type") not in SUPPORTED_BC]
        if bad:
            QMessageBox.critical(w, "Çözücü", "Şu patch'lerin sınır koşulu bu çözücüde desteklenmiyor:\n" + "\n".join(bad) +
                                 "\n\nDesteklenenler: " + ", ".join(sorted(SUPPORTED_BC)) +
                                 "\n\nBoundary Conditions sekmesinden değiştirin (örn. dış sınırı velocity_inlet + pressure_outlet olarak ayrı patch'lere bölün).")
            return
        # 3b) pressure-outlet sanity check: a gauge pressure far above the dynamic pressure usually means absolute and gauge were mixed up
        ri = self._estimate_reynolds()
        pop = w.case.reference.operating_pressure
        for pn, bc in w.case.boundary_conditions.items():
            if bc.get("type") == "pressure_outlet" and ri:
                pg = bc.get("params", {}).get("static_pressure_abs", pop) - pop
                rho_ref = ri[3]
                dyn = 0.5 * rho_ref * ri[1] ** 2
                if abs(pg) > max(1e3, 100.0 * dyn):
                    if QMessageBox.question(w, "Çözücü", f"'{pn}' çıkış basıncı (gauge) = {pg:.6g} Pa; operating basınç = {pop:.6g} Pa.\n"
                                            f"Bu değer dinamik basınca (ρU²/2 ≈ {dyn:.4g} Pa) göre çok büyük: mutlak ve gauge basıncı karıştırılmış olabilir "
                                            "(çıkışta gauge 0 Pa genellikle doğrudur).\n\nYine de çalıştırılsın mı?",
                                            QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
                        return
        # 3a) Reynolds-number sanity check, based on the reference values (Monitors tab)
        re_info = ri
        bodies = [n for n, bc in w.case.boundary_conditions.items() if bc.get("type") in ("wall_noslip", "wall_moving")]
        if re_info and ph.turbulence == "laminar" and re_info[0] > 2000 and bodies:
            Re, U, L = re_info[:3]
            ans = QMessageBox.question(w, "Çözücü", f"Reynolds sayısı Re = ρUL/μ ≈ {Re:.4g}  (U∞ = {U:.4g} m/s, referans uzunluğu L = {L:.4g} m; "
                                       "Monitors sekmesinden kontrol edin).\n\n"
                                       "Laminar model seçili. Bu Re'de sınır tabakası büyük olasılıkla türbülanslıdır; kararlı laminar çözüm "
                                       "ıraksayabilir veya fiziksel olarak yanlış olur.\n\n"
                                       "Evet (Yes): Spalart-Allmaras'a geç ve çalıştır\nYoksay (Ignore): yine de laminar çalıştır\nHayır (No): vazgeç",
                                       QMessageBox.Yes | QMessageBox.Ignore | QMessageBox.No, QMessageBox.Yes)
            if ans not in (QMessageBox.Yes, QMessageBox.Ignore):
                return
            if ans == QMessageBox.Yes:
                w.cb_turb.setCurrentText("spalart_allmaras")
                ph = w.case.physics
        if ph.turbulence == "spalart_allmaras":
            if not bodies:
                if QMessageBox.question(w, "Çözücü", "Spalart-Allmaras duvar mesafesine dayanır ama no-slip duvar (wall_noslip / wall_moving) yok.\n"
                                        "Model bu durumda yalnızca serbest akım ν̃ değerini taşır.\n\nYine de çalıştırılsın mı?",
                                        QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
                    return
            elif re_info and re_info[0] < 1e5:
                if QMessageBox.question(w, "Çözücü", f"Re ≈ {re_info[0]:.3g}. Spalart-Allmaras (bu sürüm, ft2'siz) sınır tabakasını baştan sona "
                                        "TÜRBÜLANSLI kabul eder; Re < ~5×10⁵ olan kanatlarda laminer bölge ve laminer ayrılma kabarcıkları önemlidir "
                                        "(geçiş modeli henüz yok). Sonuçlar, özellikle sürtünme direnci, dikkatle yorumlanmalıdır.\n\nÇalıştırılsın mı?",
                                        QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes) != QMessageBox.Yes:
                    return
        # 3) missing / incomplete boundary conditions
        iss = [i for i in w.case.validate(names) if i.level == "error"]
        if iss:
            QMessageBox.critical(w, "Çözücü", "Çalıştırılamaz:\n" + "\n".join(f"- {i.message}" for i in iss))
            return
        run_dir = Path.home() / ".cfdplatform" / "runs" / f"{w.case.name}_{time.strftime('%Y%m%d_%H%M%S')}"
        run_dir.mkdir(parents=True, exist_ok=True)
        case = copy.deepcopy(w.case)
        mesh_path = w.case.mesh.path
        if not mesh_path or not os.path.exists(mesh_path) or w.mesh.source_format.startswith("generated"):
            mesh_path = str(run_dir / "mesh.su2")
            write_mesh(w.mesh, mesh_path)               # written with the already-scaled coordinates
            case.mesh.scale = 1.0
        case.mesh.path = mesh_path
        from .aero_panel import store_reference
        store_reference(w)
        case.reference = copy.deepcopy(w.case.reference)
        if not getattr(w, "_initialized", False) and hasattr(w, "init_from_freestream") and not getattr(w, "restart_path", ""):
            # Fluent refuses to iterate an uninitialised case. Starting from u = 0 against a 50 m/s inlet diverged at iteration 1,
            # so the run is initialised from the selected inflow boundary automatically and the user is told.
            if w.init_from_freestream(quiet=True):
                w.append_log(f"Çözüm başlatılmamıştı: '{w.cb_init_from.currentData()}' sınırından otomatik başlatıldı "
                             f"(u = {w.sp_u0.value():.4g}, v = {w.sp_v0.value():.4g} m/s).")
            elif w.sp_u0.value() == 0 and w.sp_v0.value() == 0:
                w.append_log("UYARI: başlangıç hızı sıfır ve 'Compute from' için hız girilmiş bir giriş/farfield sınırı yok.")
        case.solver = current_solver_dict(w)
        w.case.solver = copy.deepcopy(case.solver)          # the GUI case remembers the settings of the last run (Save case / project)
        case_file = run_dir / "run.cfdcase.json"
        case.save(str(case_file))
        self.out_dir = str(run_dir)
        self.control_file = str(run_dir / "control.txt")
        from ..solver.cpp_backend import write_control
        write_control(self.control_file, "run")
        # reset monitors (history of the new run)
        w._refresh_monitor_vars()
        w.res_panel.clear()
        w.forces_tab.clear()
        w.view_tabs.setCurrentWidget(w.iterations)
        self._buf, self._pending = "", []
        self._got_iter, self._t_start = False, time.time()
        self._stage = "çözücü süreci başlatılıyor"
        w.iterations.set_placeholder("Çözücü başlatılıyor…")
        w.iterations.set_state("Başlatılıyor")
        self.proc = QProcess(self)
        self.proc.setWorkingDirectory(str(ROOT))
        self.proc.readyReadStandardOutput.connect(self._on_stdout)
        self.proc.readyReadStandardError.connect(lambda: self._log_err())
        self.proc.finished.connect(self._on_finished)
        self.proc.errorOccurred.connect(lambda e: w.append_log(f"Süreç hatası: {e}"))
        from PySide6.QtCore import QProcessEnvironment
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONUTF8", "1")                       # Turkish text from the solver must not depend on the console code page
        env.insert("PYTHONIOENCODING", "utf-8")
        self.proc.setProcessEnvironment(env)
        args = ["--case", str(case_file), "--out", str(run_dir), "--control", self.control_file, "--parent-pid", str(os.getpid())]
        if w.restart_path:
            args += ["--restart", w.restart_path]
        if getattr(sys, "frozen", False):
            self.proc.start(sys.executable, ["--run-solver"] + args)
        else:
            self.proc.start(sys.executable, ["-u", "-m", "cfd.solver.run"] + args)
        self.proc.closeWriteChannel()                         # stdin is not used: no pipe-read thread can stall the solver
        self._update_buttons(True)
        w.solver_state.setText("Durum: başlatılıyor… (çözücü süreci açılıyor)")
        w.statusBar().showMessage("Çözücü başlatılıyor…")
        self.timer.start()
        w.append_log(f"Çözücü başlatıldı. Çıktı klasörü: {run_dir}")

    # ------------------------------------------------------------ streaming
    def _log_err(self):
        txt = bytes(self.proc.readAllStandardError()).decode("utf-8", "replace").strip()
        if txt:
            self.win.append_log("[solver stderr] " + txt[-800:])

    def _on_stdout(self):
        self._buf += bytes(self.proc.readAllStandardOutput()).decode("utf-8", "replace")
        *lines, self._buf = self._buf.split("\n")
        for ln in lines:
            self._handle(ln.strip())

    def _handle(self, ln: str):
        w = self.win
        if ln.startswith("@ITER "):
            try:
                self._pending.append(json.loads(ln[6:]))
            except json.JSONDecodeError:
                pass
        elif ln.startswith("@INFO "):
            w.append_log("[solver] " + ln[6:])
            if not self._got_iter:
                self._stage = ln[6:]
                self._show_startup()
        elif ln.startswith("@ERROR "):
            self.flush()
            self._error = ln[7:]
            w.append_log("[solver ERROR] " + ln[7:])
            w.solver_state.setText("Durum: HATA - " + ln[7:])
            msg = ln[7:]
            if "Divergence" in msg or "non-finite" in msg or "unreadable iteration" in msg:
                msg += ("\n\nOlası nedenler (sırayla kontrol edin):\n"
                        "- Mesh birimi: mesh milimetre ise Mesh sekmesinde ölçeği 0.001 yapın (kiriş ≈ 1 m görünmeli). "
                        "Giriş debisi çok büyükse sebep budur.\n"
                        "- Sınır koşulları: kanat dışındaki sınırlar wall OLMAMALI. Giriş: Velocity Inlet (Magnitude and Direction) "
                        "veya Pressure Far-Field; üst/alt: Symmetry veya Pressure Far-Field; çıkış: Pressure Outlet (Gauge 0).\n"
                        "- İlk iterasyonlarda ıraksarsa: Solver → Momentum = First Order Upwind, Pressure 0.2, Momentum 0.5.\n"
                        "- Laminar model yüksek Reynolds sayısında: bir türbülans modeli seçin (Models).\n"
                        "- Mesh kalite raporundaki hatalar (ters / çok çarpık hücreler). Hata mesajındaki hücre konumu sorunlu bölgeyi gösterir.")
            QMessageBox.critical(w, "Çözücü hatası", msg)
        elif ln.startswith("@DONE "):
            self.flush()
            try:
                self._done = json.loads(ln[6:])
            except json.JSONDecodeError:
                self._done = {}
        elif ln:
            w.append_log("[solver] " + ln)

    def _show_startup(self):
        w = self.win
        dt = time.time() - self._t_start
        txt = f"Başlatılıyor… {dt:.0f} s - {self._stage}"
        w.solver_state.setText("Durum: " + txt)
        w.iterations.set_placeholder(txt)
        w.iterations.set_state(txt)

    def flush(self):
        """Push buffered iterations to the table (every iteration) and redraw the plot once."""
        if not self._pending:
            if not self._got_iter and self.running():
                self._show_startup()                 # live elapsed-time counter until the first iteration arrives
            return
        w = self.win
        if not self._got_iter:
            self._got_iter = True
            w.solver_state.setText("Durum: çalışıyor")
            w.statusBar().showMessage("Çözücü çalışıyor…")
        recs, self._pending = self._pending, []
        for r in recs:
            w.res_panel.push(r["iteration"], r["residuals"], r.get("elapsed"))
            w.iterations.push(r["iteration"], r["residuals"], elapsed=r.get("elapsed"), mass_imbalance=r.get("mass_imbalance"),
                              state="Çalışıyor", redraw=False)
            w.forces_tab.push(r["iteration"], r.get("coefficients"))
        w.iterations.redraw()
        if any(r.get("coefficients") for r in recs):
            w.forces_tab.redraw()
        last = recs[-1]
        flows = ", ".join(f"{k}: {v:.3e}" for k, v in last.get("flows", {}).items() if abs(v) > 0)
        w.iterations.set_flows(flows or "-")

    def _on_finished(self, code, status):
        w = self.win
        self.timer.stop()
        self.flush()
        self._update_buttons(False)
        done = getattr(self, "_done", None)
        self._done = None
        res_file = os.path.join(self.out_dir, "result.npz")
        if done and os.path.exists(res_file):
            msg = {"converged": "yakınsadı", "stopped": "kullanıcı durdurdu", "max_iterations": "maksimum iterasyona ulaştı"}.get(done["status"], done["status"])
            extra = f" | motor: {done.get('engine', '?')}" + (f", {done['threads']} iş parçacığı, tepe bellek {done['peak_memory_mb']:.0f} MB" if "peak_memory_mb" in done else "")
            w.solver_state.setText(f"Durum: bitti ({msg}), {done['iterations']} iterasyon, {done['elapsed']:.1f} s{extra}")
            w.iterations.set_state(f"Bitti: {msg}")
            w.statusBar().showMessage("Çözüm tamamlandı: " + msg)
            w.load_solution(res_file)
            w.solution_finished(self.out_dir, done)
            rf = next((os.path.join(self.out_dir, f) for f in ("cpp_restart.bin", "restart.npz")
                       if os.path.exists(os.path.join(self.out_dir, f))), None)
            self.last_restart = rf
            self._last_iters = int(done.get("iterations", 0) or 0)
            self._update_buttons(False)
            if done.get("status") == "stopped" and rf:
                w.solver_state.setText(w.solver_state.text() + " | Kaldığı yerden sürdürmek için 'Devam'a basın.")
            fr = done.get("coefficients")
            if fr:
                w.append_log(f"Son katsayılar: CL = {fr['CL']:.6f}, CD = {fr['CD']:.6f} (basınç {fr['CD_p']:.6f} + viskoz {fr['CD_v']:.6f}), CM = {fr['CM']:.6f}")
            if done.get("yplus_warning"):
                w.append_log(done["yplus_warning"])
                QMessageBox.warning(w, "y+ kontrolü", done["yplus_warning"])
            self.finished_ok.emit(done)
        elif getattr(self, "_error", None):
            err = self._error
            short = err.split(". ")[0]
            w.solver_state.setText(f"Durum: HATA - {err}")
            w.iterations.set_state("Çözücü durdu: " + short)
        else:
            w.solver_state.setText(f"Durum: çözücü süreci beklenmedik şekilde sonlandı (kod {code}). Arayüz etkilenmedi; log'a bakın.")
            w.iterations.set_state("Çözücü sonlandı (hata)")
            w.statusBar().showMessage("Çözücü sonlandı")
        w.append_log(f"Çözücü süreci bitti (kod {code}).")
        self._error = None
