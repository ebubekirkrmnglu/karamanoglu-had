import time

import numpy as np
import pytest

from cfd import BRAND
from cfd.mesh.generate.structured import rect_hgrid
from tests.test_mesh_core import cube_hex


def test_pvconvert_pure():
    pv = pytest.importorskip("pyvista")
    from cfd.viz.pvconvert import mesh_to_grid, patches_to_polydata
    m = rect_hgrid(3, 3)
    g = mesh_to_grid(m)
    assert g.n_cells == 9 and g.n_points == 16
    assert set(patches_to_polydata(m)) == {"bottom", "right", "top", "left"}
    g3 = mesh_to_grid(cube_hex(2))
    assert g3.n_cells == 8 and abs(g3.volume - 8.0) < 1e-12


def test_main_window_headless():
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    from PySide6.QtCore import Qt
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from cfd.app.main_window import MainWindow, TAB_NAMES
    w = MainWindow()
    w.show()
    brand = w.menuBar().cornerWidget(Qt.TopRightCorner)
    assert brand is not None and brand.text() == BRAND == "KARAMANOĞLU HAD"
    from PySide6.QtWidgets import QLabel
    note = w.findChild(QLabel, "developerNote")
    assert note is not None and note.text() == "Bu uygulama EBUBEKİR KARAMANOĞLU tarafından geliştirilmiştir."
    assert [w.tabs.tabText(i) for i in range(w.tabs.count())] == TAB_NAMES
    w._set_mesh(rect_hgrid(6, 6), None)
    t0 = time.time()
    while w.report is None and time.time() - t0 < 20:
        app.processEvents()
    assert w.report is not None and w.report.ok
    assert "MESH QUALITY REPORT" in w.report_box.toPlainText()
    assert w.bc_table.rowCount() == 4
    w.cb_field.setCurrentText("skewness")
    w._zoom_patch(1)
    w.viewer.screenshot("/tmp/_cfd_test_view.png")
    w.close()


def _app():
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_colorbar_not_duplicated_on_refresh():
    _app()
    from cfd.app.viewer import ViewerWidget
    v = ViewerWidget()
    if v.backend != "matplotlib":
        pytest.skip("matplotlib fallback only")
    m = rect_hgrid(5, 5)
    v.set_mesh(m)
    f = np.arange(25, dtype=float)
    for _ in range(6):                       # repeated selections / refreshes
        v.set_field("skewness", f)
        v.set_show_edges(True)
        v.set_show_nodes(False)
    assert len(v._fig.axes) == 2             # main axes + exactly one colorbar
    v.set_field("", None)
    assert len(v._fig.axes) == 1


def test_residual_variables_follow_physics():
    from cfd.physics.capabilities import MODEL_CONSTANTS, residual_variables
    assert residual_variables(2, "incompressible", False, "laminar") == ["continuity", "x-velocity", "y-velocity"]
    r3 = residual_variables(3, "compressible", False, "sst_k_omega")
    assert r3 == ["continuity", "x-velocity", "y-velocity", "z-velocity", "energy", "k", "omega"]
    assert "nuTilde" in residual_variables(2, "incompressible", False, "spalart_allmaras")
    assert MODEL_CONSTANTS["k_epsilon"]["Cmu"] == 0.09 and MODEL_CONSTANTS["sst_k_omega"]["a1"] == 0.31


def test_residual_history_keeps_every_iteration():
    _app()
    from cfd.app.monitor import IterationsTab, ResidualPanel
    it = IterationsTab()
    pnl = ResidualPanel(it)
    names = ["continuity", "x-velocity"]
    it.set_variables(names)
    pnl.set_variables(names)
    for i in range(1, 8):                    # synthetic feed used ONLY inside this unit test
        res = {n: 10.0 ** (-i) for n in names}
        it.push(i, res, elapsed=0.1 * i)
        pnl.push(i, res, 0.1 * i)
    ht = pnl.history_table
    assert ht.rowCount() == 7 and ht.columnCount() == 4
    assert [ht.item(r, 0).text() for r in range(7)] == [str(i) for i in range(1, 8)]
    assert float(ht.item(0, 1).text()) == pytest.approx(1e-1) and float(ht.item(6, 1).text()) == pytest.approx(1e-7)
    assert pnl.targets_table.item(0, 1).text().startswith("1.0000e-07")   # latest value in the status table


def test_monitor_widgets_accept_solver_feed():
    _app()
    from cfd.app.monitor import IterationsTab, ResidualTable
    names = ["continuity", "x-velocity", "y-velocity"]
    it, tbl = IterationsTab(), ResidualTable()
    it.set_variables(names)
    tbl.set_variables(names)
    for i in range(1, 6):                    # synthetic feed used ONLY inside this unit test
        res = {n: 10.0 ** (-i) for n in names}
        it.push(i, res, elapsed=0.1 * i, mass_imbalance=1e-3 / i)
        tbl.push(res)
    assert it.history.iterations == [1, 2, 3, 4, 5] and it.history.latest()["continuity"] == pytest.approx(1e-5)
    assert tbl.item(0, 3).text() == "devam ediyor"
    tbl.push({"continuity": 1e-9})
    assert tbl.item(0, 3).text() == "yakınsadı"


def test_main_window_layout_tabs_and_no_silent_bc_default():
    app = _app()
    from cfd.app.main_window import MainWindow
    w = MainWindow()
    w.show()
    assert [w.view_tabs.tabText(i) for i in range(w.view_tabs.count())] == ["Mesh", "Iterations", "Kuvvetler (CL/CD/CM)", "Yüzey (Cp/Cf/y+)",
                                                                         "Sonuçlar (Contours / Streamlines)"]
    assert w.res_table.rowCount() == 3 and w.const_table.rowCount() == 0   # laminar, 2-D incompressible
    w.cb_turb.setCurrentText("k_epsilon")
    assert [w.res_table.item(r, 0).text() for r in range(w.res_table.rowCount())][-2:] == ["k", "epsilon"]
    assert w.const_table.rowCount() == 6     # 5 constants + Enhanced Wall Treatment note
    m = rect_hgrid(3, 3, patch_names=("p_a", "p_b", "p_c", "p_d"))
    w._set_mesh(m, None)
    assert w.case.boundary_conditions == {}            # unknown names -> user must choose
    assert any("no boundary condition" in i.message for i in w.case.validate([p.name for p in m.patches]))
    w.close()


def test_gui_runs_solver_end_to_end(tmp_path):
    """Open example mesh+case in the window, press Run, every iteration must land in the history table."""
    import os
    import time
    app = _app()
    from cfd.app.main_window import MainWindow
    from cfd.core.case import Case
    from cfd.mesh.io import read_mesh
    ex = os.path.join(os.path.dirname(os.path.dirname(__file__)), "examples")
    w = MainWindow()
    w.show()
    case = Case.load(os.path.join(ex, "cavity_re100.cfdcase.json"))
    mp = os.path.join(ex, case.mesh.path)
    w.case = case
    w.cb_time.setCurrentText(case.physics.time); w.cb_regime.setCurrentText(case.physics.regime); w.cb_turb.setCurrentText(case.physics.turbulence)
    w.case.boundary_conditions = case.boundary_conditions
    w._set_mesh(read_mesh(mp), mp)
    t0 = time.time()
    while w.report is None and time.time() - t0 < 30:
        app.processEvents()
    assert w.report is not None
    w.sp_maxit.setValue(40)
    w.solver_ctl.start()
    assert w.solver_ctl.running()
    t0 = time.time()
    while (w.solver_ctl.running() or w.result is None) and time.time() - t0 < 120:
        app.processEvents()
    assert w.result is not None, w.solver_state.text()
    ht = w.res_panel.history_table
    assert ht.rowCount() == 40 and [ht.item(r, 0).text() for r in range(40)] == [str(i) for i in range(1, 41)]
    assert w.iterations.history.iterations[-1] == 40 and "max" in w.solver_state.text().lower() or "bitti" in w.solver_state.text().lower()
    assert "solution: speed" in [w.cb_field.itemText(i) for i in range(w.cb_field.count())]
    assert w.result["u"].max() > 0
    w.close()


def test_bc_dialog_stores_si_and_gauge_pressure():
    app = _app()
    from cfd.app.solver_panel import BCParamsDialog
    d = BCParamsDialog("outlet", "pressure_outlet", {}, 101325.0)
    d.gauge.setValue(2000.0)                                       # Fluent: Gauge Pressure [Pa]
    v = d.values_si()
    assert v["static_pressure_abs"] == pytest.approx(101325.0 + 2000.0)
    assert v["turb_method"] == "intensity_viscosity_ratio" and v["turb_intensity"] == pytest.approx(0.05) and v["turb_viscosity_ratio"] == 10.0
    d2 = BCParamsDialog("lid", "wall_moving", {}, 101325.0)
    d2.rows["wall_velocity_x"][1].setValue(36.0); d2.rows["wall_velocity_x"][2].setCurrentText("km/h")
    assert d2.values_si()["wall_velocity_x"] == pytest.approx(10.0)


def test_startup_feedback_button_states_and_case_sync():
    import os
    import time
    app = _app()
    from cfd.app.main_window import MainWindow
    from cfd.core.case import Case
    from cfd.mesh.io import read_mesh
    ex = os.path.join(os.path.dirname(os.path.dirname(__file__)), "examples")
    w = MainWindow()
    w.show()
    case = Case.load(os.path.join(ex, "cavity_re100.cfdcase.json"))
    case.solver["incompressible"].update(coupling="simplec", alpha_u=0.9, alpha_p=0.9, convection="central", max_iterations=3000)
    w.case = case
    w._sync_widgets_from_case()                                   # what File > Open case does first
    assert w.cb_coupling.currentData() == "simplec" and w.cb_conv.currentData() == "central" and w.sp_au.value() == pytest.approx(0.9)
    assert w.cb_mat.currentText() == "water" and w.case.material["name"] == "water"
    w.cb_conv.setCurrentIndex(w.cb_conv.findData("upwind"))
    mp = os.path.join(ex, case.mesh.path)
    w._set_mesh(read_mesh(mp), mp)
    t0 = time.time()
    while w.report is None and time.time() - t0 < 30:
        app.processEvents()
    assert not w.btn_pause.isEnabled() and not w.btn_stop.isEnabled() and w.btn_run.isEnabled()
    w.sp_maxit.setValue(100000)
    w.cb_engine.setCurrentText("python")          # slow, deterministic engine: the test needs time to pause/resume
    w.solver_ctl.start()
    assert "başlatılıyor" in w.solver_state.text().lower()       # start-up progress is visible immediately
    assert w.iterations._placeholder.startswith("Çözücü başlatılıyor")
    assert w.btn_pause.isEnabled() and not w.btn_resume.isEnabled() and not w.btn_run.isEnabled()
    t0 = time.time()
    while w.res_panel.history_table.rowCount() < 3 and time.time() - t0 < 60:
        app.processEvents()
    assert w.solver_state.text() == "Durum: çalışıyor"
    w.btn_pause.click()
    assert w.btn_resume.isEnabled() and not w.btn_pause.isEnabled()
    t0 = time.time()
    while time.time() - t0 < 1.0:                                  # solver really pauses: row count stops growing
        app.processEvents()
    n1 = w.res_panel.history_table.rowCount(); t0 = time.time()
    while time.time() - t0 < 1.0:
        app.processEvents()
    assert w.res_panel.history_table.rowCount() == n1
    w.btn_resume.click()
    t0 = time.time()
    while w.res_panel.history_table.rowCount() <= n1 and time.time() - t0 < 30:
        app.processEvents()
    assert w.res_panel.history_table.rowCount() > n1
    w.btn_stop.click()
    t0 = time.time()
    while w.solver_ctl.running() and time.time() - t0 < 60:
        app.processEvents()
    assert not w.solver_ctl.running() and w.btn_run.isEnabled()
    w.close()


def test_unsupported_model_gives_clear_offer_not_silent_change(monkeypatch):
    import os
    import time
    app = _app()
    from PySide6.QtWidgets import QMessageBox
    from cfd.app.main_window import MainWindow
    from cfd.mesh.generate.structured import rect_hgrid
    w = MainWindow()
    w.show()
    w._set_mesh(rect_hgrid(6, 6, patch_names=("a", "b", "lid", "d")), None)
    t0 = time.time()
    while w.report is None and time.time() - t0 < 20:
        app.processEvents()
    w.cb_regime.setCurrentText("compressible")
    w.cb_turb.setCurrentText("realizable_k_epsilon")
    seen = {}

    def ask(parent, title, text, *a, **k):
        seen["text"] = text
        return QMessageBox.No
    monkeypatch.setattr(QMessageBox, "question", staticmethod(ask))
    w.solver_ctl.start()
    assert "henüz uygulanmadı" in seen["text"] and "realizable_k_epsilon" in seen["text"]
    assert w.cb_turb.currentText() == "realizable_k_epsilon" and not w.solver_ctl.running()   # answer "No": nothing changed
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.Yes))
    w.solver_ctl.start()
    assert (w.cb_time.currentText(), w.cb_regime.currentText(), w.cb_turb.currentText()) == ("steady", "incompressible", "spalart_allmaras")
    # now an unsupported BC type is reported in plain words before any process is started
    msgs = []
    monkeypatch.setattr(QMessageBox, "critical", staticmethod(lambda p, t, text, *a, **k: msgs.append(text)))
    w.case.boundary_conditions = {n: {"type": "periodic", "params": {}} for n in ("a", "b", "lid", "d")}
    w.solver_ctl.start()
    assert msgs and "desteklenmiyor" in msgs[0] and not w.solver_ctl.running()
    w.close()


def test_bc_dialog_inlet_direction_and_aoa():
    _app()
    from cfd.app.solver_panel import BCParamsDialog
    import math
    d = BCParamsDialog("inlet", "velocity_inlet", {"velocity_magnitude": 5.0}, 101325.0)
    d.vspec.setCurrentIndex(d.vspec.findData("normal"))
    assert "direction_x" not in d.values_si()                      # Magnitude, Normal to Boundary
    d.vspec.setCurrentIndex(d.vspec.findData("mag_dir"))
    d.angle.setValue(10.0)                                         # Magnitude and Direction
    v = d.values_si()
    assert v["direction_x"] == pytest.approx(math.cos(math.radians(10))) and v["direction_y"] == pytest.approx(math.sin(math.radians(10)))
    d.vspec.setCurrentIndex(d.vspec.findData("components"))
    d.vx.setValue(3.0); d.vy.setValue(4.0)
    v = d.values_si()
    assert v["velocity_magnitude"] == pytest.approx(5.0) and v["direction_y"] == pytest.approx(0.8)
    d2 = BCParamsDialog("inlet", "velocity_inlet", {"velocity_magnitude": 5.0, "direction_x": 0.0, "direction_y": 1.0}, 101325.0)
    assert d2.vspec.currentData() == "mag_dir" and d2.angle.value() == pytest.approx(90.0)   # an existing custom direction is restored



def test_high_reynolds_number_asks_before_running(monkeypatch):
    import time
    app = _app()
    from PySide6.QtWidgets import QMessageBox
    from cfd.app.main_window import MainWindow
    w = MainWindow()
    w.show()
    w._set_mesh(rect_hgrid(6, 6, 1.0, 1.0, patch_names=("a", "b", "lid", "d")), None)
    t0 = time.time()
    while w.report is None and time.time() - t0 < 20:
        app.processEvents()
    w.case.boundary_conditions = {"a": {"type": "wall_noslip", "params": {}}, "b": {"type": "wall_noslip", "params": {}}, "d": {"type": "wall_noslip", "params": {}},
                                  "lid": {"type": "wall_moving", "params": {"wall_velocity_x": 5.0, "wall_velocity_y": 0.0}}}
    w.case.material = {"name": "water", "kind": "liquid", "eos": "constant_density", "density": 998.2, "viscosity_model": "constant", "mu_const": 1.003e-3,
                       "gas_constant": 287.0, "cp": 4182.0, "mu_ref": 1.0, "T_ref": 273.15, "S": 110.4, "conductivity": 0.6}
    asked = {}

    def ask(parent, title, text, *a, **k):
        asked["text"] = text
        return QMessageBox.No
    monkeypatch.setattr(QMessageBox, "question", staticmethod(ask))
    w.solver_ctl.start()
    assert "Reynolds" in asked["text"] and not w.solver_ctl.running()      # answer No -> nothing was started
    w.close()


def test_pressure_outlet_defaults_to_gauge_and_absurd_values_are_questioned(monkeypatch):
    import time
    app = _app()
    from PySide6.QtWidgets import QMessageBox
    from cfd.app.main_window import MainWindow
    from cfd.app.solver_panel import BCParamsDialog
    d = BCParamsDialog("outlet", "pressure_outlet", {}, 101325.0)
    assert d.values_si()["static_pressure_abs"] == pytest.approx(101325.0)           # 0 gauge -> operating pressure
    d2 = BCParamsDialog("outlet", "pressure_outlet", {"static_pressure_abs": 101325.0 + 50.0}, 101325.0)
    assert d2.gauge.value() == pytest.approx(50.0)                                   # stored absolute is shown as gauge
    w = MainWindow()
    w.show()
    w._set_mesh(rect_hgrid(6, 6, 1.0, 1.0, patch_names=("a", "out", "c", "inl")), None)
    t0 = time.time()
    while w.report is None and time.time() - t0 < 20:
        app.processEvents()
    W = {"type": "wall_noslip", "params": {}}
    w.case.boundary_conditions = {"a": W, "c": W, "inl": {"type": "velocity_inlet", "params": {"velocity_magnitude": 0.001}},
                                  "out": {"type": "pressure_outlet", "params": {"static_pressure_abs": 0.0}}}   # absolute 0 = -101325 Pa gauge (a classic mistake)
    asked = []
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda p, t, text, *a, **k: (asked.append(text), QMessageBox.No)[1]))
    w.solver_ctl.start()
    assert asked and "gauge" in asked[0] and "-101325" in asked[0] and not w.solver_ctl.running()
    w.close()


def test_gui_spalart_allmaras_airfoil_end_to_end(tmp_path):
    """Example NACA 0012 SA case: reference values found automatically (chord 1, not the domain), the run streams
    nuTilde residuals and CL/CD into the Forces tab, and the surface tab shows Cp/Cf/y+ afterwards."""
    import os
    import time
    app = _app()
    from cfd.app.main_window import MainWindow
    from cfd.core.case import Case
    from cfd.mesh.io import read_mesh
    from cfd.solver import cpp_backend
    if cpp_backend.find_executable() is None:
        pytest.skip("C++ solver not built")
    ex = os.path.join(os.path.dirname(os.path.dirname(__file__)), "examples")
    w = MainWindow()
    w.show()
    case = Case.load(os.path.join(ex, "naca0012_sa_re1e6.cfdcase.json"))
    mp = os.path.join(ex, case.mesh.path)
    case.mesh.path = mp
    w.case = case
    w._sync_widgets_from_case()
    w._set_mesh(read_mesh(mp), mp)
    t0 = time.time()
    while w.report is None and time.time() - t0 < 60:
        app.processEvents()
    assert w.report is not None and w.report.ok
    r = w.case.reference
    assert abs(r.length - 1.0) < 1e-3 and abs(r.flow_angle_deg - 4.0) < 1e-9 and abs(r.moment_point[0] - 0.25) < 1e-3
    assert "Re = " in w.ref_info.toPlainText() or "Reynolds" in w.ref_info.toPlainText()
    w.sp_maxit.setValue(30)
    w.solver_ctl.start()
    assert w.solver_ctl.running()
    t0 = time.time()
    while (w.solver_ctl.running() or w.result is None) and time.time() - t0 < 180:
        app.processEvents()
    assert w.result is not None, w.solver_state.text()
    assert "nuTilde" in w.iterations.history.names and w.iterations.history.iterations[-1] == 30
    assert len(w.forces_tab.it) >= 5 and np.isfinite(w.forces_tab.data["CL"][-1])
    assert "nuTilde" in w.result and "mu_t/mu" in w.result and "wall_distance" in w.result
    assert "CL =" in w.surface_tab.text.toPlainText()
    w.close()


def test_mesh_scale_from_gui_scales_points_and_reference():
    app = _app()
    from cfd.app.main_window import MainWindow
    from cfd.mesh.generate.structured import naca4_cgrid
    import time
    w = MainWindow()
    w.show()
    m = naca4_cgrid("0012", 33, 12, 24, 1e-4, 20.0, 20.0)
    w._set_mesh(m, None)
    t0 = time.time()
    while w.report is None and time.time() - t0 < 30:
        app.processEvents()
    w.case.boundary_conditions["airfoil"] = {"type": "wall_noslip", "params": {}}
    w.case.boundary_conditions["farfield"] = {"type": "farfield", "params": {"velocity_magnitude": 10.0, "aoa": 0.0}}
    w.apply_mesh_scale(0.25)
    assert abs(w.case.reference.length - 0.25) < 1e-6 and w.case.mesh.scale == 0.25
    assert abs(w.mesh.points[:, 0].max() - 0.25 * w._orig_points[:, 0].max()) < 1e-12
    t0 = time.time()
    while w.report is None and time.time() - t0 < 30:          # let the background quality job of the scaled mesh finish
        app.processEvents()
    assert w.report is not None
    w.close()


def test_results_view_contours_streamlines_pathlines_vectors(tmp_path):
    """v0.6.1 flow visualisation: node-interpolated (smooth) TURBO contours, streamlines, pathlines and vectors on a C-grid."""
    _app()
    from cfd.app.results_view import CMAP, FlowData, ResultsTab, cells_to_nodes
    from cfd.app.solver_panel import set_combo_data
    from cfd.mesh.generate.structured import naca4_cgrid
    m = naca4_cgrid("4412", 49, 16, 32, 1e-4, 10.0, 10.0)
    cc = np.concatenate([m.points[b.conn].mean(axis=1) for b in m.blocks])
    r = np.hypot(cc[:, 0] - 0.5, cc[:, 1]) + 0.05
    res = {"u": 10.0 * (1 - 0.1 / r), "v": 0.5 * np.sin(cc[:, 0]), "p": -20.0 / r, "speed": None, "k": np.full(len(cc), 1e-3),
           "epsilon": np.full(len(cc), 1e-2), "mu_t": np.full(len(cc), 1e-4), "wall_distance": np.abs(cc[:, 1])}
    res["speed"] = np.hypot(res["u"], res["v"])
    assert CMAP == "turbo"
    # node interpolation follows a linear field closely away from the boundaries
    lin = 2 * cc[:, 0] + 3 * cc[:, 1]
    nv = cells_to_nodes(m, lin, cc)
    fd = FlowData(m, res, 1.225, 1.8e-5, 10.0, ["airfoil"])
    assert len(fd.wall_loops) >= 1 and np.all(fd.node("x_velocity")[fd.wall_nodes] == 0.0)     # no-slip at wall nodes
    assert "dynamic_pressure" in fd.available() and "k" in fd.available() and "viscosity_ratio" in fd.available()
    assert np.allclose(fd.node("dynamic_pressure"), 0.5 * 1.225 * fd.node("velocity_magnitude") ** 2)
    interior = np.setdiff1d(np.arange(len(m.points)), np.unique(np.concatenate([b.conn.ravel() for p in m.patches for b in p.blocks])))
    exact = 2 * m.points[interior, 0] + 3 * m.points[interior, 1]
    assert np.max(np.abs(nv[interior] - exact)) < 0.02 * np.ptp(exact)        # inverse-distance weighting: ~1 % on stretched cells
    w = ResultsTab()
    w.resize(1000, 700)
    w.set_solution(m, res, 1.225, 1.8e-5, 10.0, ["airfoil"])
    for kind in ("contours", "streamlines", "pathlines", "vectors"):
        for style in ("smooth", "banded"):
            set_combo_data(w.cb_kind, kind)
            set_combo_data(w.cb_style, style)
            w.draw()
            w.canvas.draw()
            assert w._ax.get_images() or w._ax.collections
    w.save(str(tmp_path / "flow.png"))
    assert (tmp_path / "flow.png").stat().st_size > 10000


def test_outer_patch_named_wall_is_not_guessed_as_noslip():
    """v0.6.2: Pointwise names the top/bottom of a far-field box 'Wall'; guessing no-slip there diverged at iteration 1."""
    _app()
    from cfd.app.main_window import MainWindow
    w = MainWindow()
    m = rect_hgrid(10, 5, 2.0, 1.0)
    for p in m.patches:
        p.name = {"top": "Wall", "bottom": "Wall_bottom"}.get(p.name, p.name)
    w._set_mesh(m, "box.su2")
    got = {w.bc_table.item(r, 0).text(): w.bc_table.cellWidget(r, 1).currentText() for r in range(w.bc_table.rowCount())}
    assert got["Wall"] == "symmetry" and got["Wall_bottom"] == "symmetry"


def test_auto_initialisation_flag():
    """v0.6.2: a run that was never initialised is initialised from the inflow boundary (u = 0 start diverged at iteration 1)."""
    _app()
    from cfd.app.main_window import MainWindow
    from cfd.app.solver_panel import refresh_init_from
    w = MainWindow()
    m = rect_hgrid(10, 5, 2.0, 1.0)
    for p in m.patches:
        p.name = {"left": "inlet", "right": "outlet", "top": "Wall", "bottom": "Wall_b"}[p.name]
    w._set_mesh(m, "box.su2")
    w.case.boundary_conditions["inlet"] = {"type": "velocity_inlet", "params": {"velocity_magnitude": 50.0, "direction_x": 1.0,
                                                                                "direction_y": 0.0}}
    refresh_init_from(w)
    assert w._initialized is False and w.sp_u0.value() == 0.0
    assert w.init_from_freestream(quiet=True) and w._initialized and w.sp_u0.value() == pytest.approx(50.0)
    refresh_init_from(w)                         # a boundary-condition change asks for a new initialisation
    assert w._initialized is False


def test_case_saves_and_reopens_solution(tmp_path, monkeypatch):
    """v0.6.5: 'Save case' copies the solution next to the case; 'Open case' loads it again; unsaved results are detected."""
    import shutil
    app = _app()
    from cfd.app.main_window import MainWindow
    from cfd.mesh.io import write_mesh
    from PySide6.QtWidgets import QFileDialog
    w = MainWindow()
    m = rect_hgrid(12, 6, 2.0, 1.0)
    mp = str(tmp_path / "box.su2")
    write_mesh(m, mp)
    w.open_mesh(mp)
    t0 = time.time()
    while w.mesh is None and time.time() - t0 < 30:
        app.processEvents()
    assert not w.has_unsaved_changes()
    run = tmp_path / "run1"
    run.mkdir()
    n = w.mesh.n_cells
    np.savez(run / "result.npz", u=np.ones(n), v=np.zeros(n), p=np.zeros(n), speed=np.ones(n))
    w.load_solution(str(run / "result.npz"))
    w.solution_finished(str(run), {"status": "converged", "iterations": 10})
    assert w.has_unsaved_changes()
    cp = str(tmp_path / "out" / "my.cfdcase.json")
    (tmp_path / "out").mkdir()
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (cp, ""))
    assert w.save_case()
    assert (tmp_path / "out" / "my_cozum" / "result.npz").exists() and not w.has_unsaved_changes()
    shutil.rmtree(run)                                  # the original run folder may disappear: the case copy is used
    w2 = MainWindow()
    w2.open_case(cp)
    t0 = time.time()
    while w2.result is None and time.time() - t0 < 30:
        app.processEvents()
    assert w2.result is not None and np.allclose(w2.result["u"], 1.0)
    assert not w2.has_unsaved_changes()


def test_save_solution_copies_run_folder(tmp_path, monkeypatch):
    app = _app()
    from cfd.app.main_window import MainWindow
    from PySide6.QtWidgets import QFileDialog, QMessageBox
    w = MainWindow()
    run = tmp_path / "runs" / "case_20261213"
    run.mkdir(parents=True)
    (run / "result.npz").write_bytes(b"x")
    w.case.results_meta = {"run_dir": str(run), "result": str(run / "result.npz")}
    dest = tmp_path / "kayit"
    dest.mkdir()
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, **k: str(dest))
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: None)
    assert w.save_solution()
    assert (dest / "case_20261213" / "result.npz").exists()


def test_project_file_roundtrip_and_continue(tmp_path, monkeypatch):
    """v0.6.7: Save project = one .cfdproj file (settings + mesh + solution + restart); Open project restores it and 'Devam' is
    available to continue the stored run; 'Çalıştır' after a stopped run asks before restarting from iteration 0."""
    import zipfile
    app = _app()
    from cfd.app.main_window import MainWindow
    from cfd.mesh.io import write_mesh
    from PySide6.QtWidgets import QMessageBox
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    w = MainWindow()
    m = rect_hgrid(12, 6, 2.0, 1.0)
    mp = str(tmp_path / "box.su2")
    write_mesh(m, mp)
    w.open_mesh(mp)
    t0 = time.time()
    while w.mesh is None and time.time() - t0 < 30:
        app.processEvents()
    run = tmp_path / "run1"
    run.mkdir()
    n = w.mesh.n_cells
    np.savez(run / "result.npz", u=np.full(n, 2.0), v=np.zeros(n), p=np.zeros(n), speed=np.full(n, 2.0))
    (run / "cpp_restart.bin").write_bytes(b"restart")
    w.load_solution(str(run / "result.npz"))
    w.solution_finished(str(run), {"status": "stopped", "iterations": 5})
    w.solver_ctl.last_restart = str(run / "cpp_restart.bin")
    w.solver_ctl._update_buttons(False)
    assert w.btn_resume.isEnabled()                          # 'Devam' after 'Durdur'
    # 'Çalıştır' asks; choosing 'İptal' starts nothing
    asked = {}

    def fake_exec(self):
        asked["text"] = self.text()
        self._clicked = [b for b in self.buttons() if b.text() == "İptal"][0]
        return 0
    monkeypatch.setattr(QMessageBox, "exec", fake_exec)
    monkeypatch.setattr(QMessageBox, "clickedButton", lambda self: self._clicked)
    w.solver_ctl._run_clicked()
    assert "sıfırdan" in asked["text"] and not w.solver_ctl.running()
    pp = str(tmp_path / "proje.cfdproj")
    assert w.save_project(pp)
    names = zipfile.ZipFile(pp).namelist()
    assert "case.cfdcase.json" in names and "mesh/box.su2" in names and "solution/result.npz" in names
    assert "solution/cpp_restart.bin" in names
    w2 = MainWindow()
    w2.open_project(pp)
    t0 = time.time()
    while w2.result is None and time.time() - t0 < 30:
        app.processEvents()
    assert w2.result is not None and np.allclose(w2.result["u"], 2.0)
    assert w2.solver_ctl.last_restart and w2.solver_ctl.last_restart.endswith("cpp_restart.bin") and w2.btn_resume.isEnabled()
    assert w2.case.solver.get("incompressible")              # Solver tab settings are stored in the project


def test_results_view_zoom_back_forward_home():
    """Zooming redraws the picture; the toolbar's back / forward / home still walk through the views."""
    app = _app()
    from cfd.app.results_view import ResultsTab
    from cfd.mesh.generate.structured import naca4_cgrid
    m = naca4_cgrid("0012", 49, 16, 32, 1e-4, 10.0, 10.0)
    cc = np.concatenate([m.points[b.conn].mean(axis=1) for b in m.blocks])
    res = {"u": 1 + 0 * cc[:, 0], "v": 0 * cc[:, 0], "p": cc[:, 0], "speed": 1 + 0 * cc[:, 0]}
    w = ResultsTab()
    w.resize(900, 600)
    w.set_solution(m, res, 1.0, 1e-5, 1.0, ["airfoil"])
    acts = w.toolbar._actions
    home = w._drawn_box
    assert not acts["back"].isEnabled() and not acts["forward"].isEnabled()
    w._ax.set_xlim(0.0, 0.3)
    w._ax.set_ylim(-0.1, 0.1)
    w._redraw_view()                                   # what the zoom timer does
    zoomed = w._drawn_box
    assert zoomed[1] - zoomed[0] < 0.5 * (home[1] - home[0])
    assert acts["back"].isEnabled() and not acts["forward"].isEnabled()
    acts["back"].trigger()
    assert np.allclose(w._drawn_box, home) and acts["forward"].isEnabled()
    acts["forward"].trigger()
    assert np.allclose(w._drawn_box, zoomed)
    acts["home"].trigger()
    assert np.allclose(w._drawn_box, home)
