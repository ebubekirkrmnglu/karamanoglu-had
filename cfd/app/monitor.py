"""Solver-monitor widgets: residual plot/history, residual table, model-constants table.

The solver (Stage 2) feeds these through ``push(iteration, {name: residual})``.
Nothing here invents data: without a running solver the widgets stay empty.
"""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QFileDialog, QGridLayout, QHBoxLayout, QLabel, QPushButton, QSplitter, QTableWidget,
                               QTableWidgetItem, QVBoxLayout, QWidget)

DEFAULT_TARGET = 1e-6


class ResidualHistory:
    def __init__(self, names: list[str] | None = None):
        self.reset(names or [])

    def reset(self, names: list[str]):
        self.names = list(names)
        self.iterations: list[int] = []
        self.values: dict[str, list[float]] = {n: [] for n in self.names}

    def push(self, iteration: int, residuals: dict[str, float]):
        self.iterations.append(int(iteration))
        for n in self.names:
            self.values[n].append(float(residuals.get(n, np.nan)))

    def latest(self) -> dict[str, float]:
        return {n: (v[-1] if v else float("nan")) for n, v in self.values.items()}


class IterationsTab(QWidget):
    """Residual-vs-iteration plot with a status strip (iteration, time, mass imbalance, state)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
        from matplotlib.figure import Figure
        self.history = ResidualHistory()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        self._fig = Figure(figsize=(6, 4))
        self._ax = self._fig.add_subplot(111)
        self._canvas = FigureCanvasQTAgg(self._fig)
        lay.addWidget(NavigationToolbar2QT(self._canvas, self))
        lay.addWidget(self._canvas, 1)
        grid = QGridLayout()
        self._status = {k: QLabel("-") for k in ("Durum", "İterasyon", "Geçen süre", "Kütle dengesi hatası", "Giriş/çıkış debisi")}
        for r, (k, w) in enumerate(self._status.items()):
            grid.addWidget(QLabel(k + ":"), r // 3, (r % 3) * 2)
            grid.addWidget(w, r // 3, (r % 3) * 2 + 1)
        lay.addLayout(grid)
        self._status["Durum"].setText("Çözücü çalışmıyor (Aşama 2'de eklenecek)")
        self._lines = {}
        self._placeholder = "Henüz iterasyon verisi yok"
        self._draw_empty()

    def _draw_empty(self):
        ax = self._ax
        ax.clear()
        ax.set_yscale("log")
        ax.set_xlabel("iteration")
        ax.set_ylabel("scaled residual")
        ax.grid(True, which="both", alpha=0.3)
        if not self.history.iterations:
            ax.text(0.5, 0.5, self._placeholder, ha="center", va="center", transform=ax.transAxes, color="gray")
        self._canvas.draw_idle()

    def set_variables(self, names: list[str]):
        if names != self.history.names or self.history.iterations:
            self.history.reset(names)
            self._draw_empty()

    def redraw(self):
        h = self.history
        ax = self._ax
        ax.clear()
        ax.set_yscale("log")
        ax.set_xlabel("iteration")
        ax.set_ylabel("scaled residual")
        ax.grid(True, which="both", alpha=0.3)
        for n in h.names:
            v = np.asarray(h.values[n], float)
            ax.plot(h.iterations, np.where(v > 0, v, np.nan), label=n, lw=1.2)      # exact zeros cannot be drawn on a log axis
        if h.names and h.iterations:
            ax.legend(loc="upper right", fontsize=7, ncol=2)
        self._canvas.draw_idle()

    def set_placeholder(self, text: str):
        """Message shown in the empty plot (e.g. solver start-up progress)."""
        self._placeholder = text
        if not self.history.iterations:
            self._draw_empty()

    def set_flows(self, text: str):
        self._status["Giriş/çıkış debisi"].setText(text)

    def set_state(self, text: str):
        self._status["Durum"].setText(text)

    def push(self, iteration: int, residuals: dict[str, float], elapsed: float | None = None,
             mass_imbalance: float | None = None, state: str | None = None, redraw: bool = True):
        h = self.history
        h.push(iteration, residuals)
        if redraw:
            self.redraw()
        self._status["İterasyon"].setText(str(iteration))
        if elapsed is not None:
            self._status["Geçen süre"].setText(f"{elapsed:.1f} s")
        if mass_imbalance is not None:
            self._status["Kütle dengesi hatası"].setText(f"{mass_imbalance:.3e}")
        if state:
            self._status["Durum"].setText(state)


class ResidualTable(QTableWidget):
    """Live residual values with an editable convergence target per equation."""

    def __init__(self, parent=None):
        super().__init__(0, 4, parent)
        self.setHorizontalHeaderLabels(["Denklem", "Güncel", "Hedef", "Durum"])
        self.horizontalHeader().setStretchLastSection(True)
        self.targets: dict[str, float] = {}
        self.itemChanged.connect(self._edited)
        self._busy = False

    def set_variables(self, names: list[str]):
        self._busy = True
        self.setRowCount(len(names))
        for r, n in enumerate(names):
            it = QTableWidgetItem(n)
            it.setFlags(Qt.ItemIsEnabled)
            self.setItem(r, 0, it)
            cur = QTableWidgetItem("-")
            cur.setFlags(Qt.ItemIsEnabled)
            self.setItem(r, 1, cur)
            self.setItem(r, 2, QTableWidgetItem(f"{self.targets.get(n, DEFAULT_TARGET):.1e}"))
            st = QTableWidgetItem("-")
            st.setFlags(Qt.ItemIsEnabled)
            self.setItem(r, 3, st)
        self._busy = False

    def _edited(self, item):
        if self._busy or item.column() != 2:
            return
        try:
            self.targets[self.item(item.row(), 0).text()] = float(item.text())
        except ValueError:
            self._busy = True
            item.setText(f"{DEFAULT_TARGET:.1e}")
            self._busy = False

    def push(self, residuals: dict[str, float]):
        self._busy = True
        for r in range(self.rowCount()):
            n = self.item(r, 0).text()
            v = residuals.get(n)
            if v is None:
                continue
            self.item(r, 1).setText(f"{v:.4e}")
            tgt = self.targets.get(n, DEFAULT_TARGET)
            self.item(r, 3).setText("yakınsadı" if v <= tgt else "devam ediyor")
        self._busy = False


class ConstantsTable(QTableWidget):
    """Read-only table of the selected turbulence model's constants."""

    def __init__(self, parent=None):
        super().__init__(0, 2, parent)
        self.setHorizontalHeaderLabels(["Sabit", "Değer"])
        self.horizontalHeader().setStretchLastSection(True)
        self.setEditTriggers(QTableWidget.NoEditTriggers)

    def show_model(self, constants: dict):
        self.setRowCount(len(constants))
        for r, (k, v) in enumerate(constants.items()):
            self.setItem(r, 0, QTableWidgetItem(k))
            self.setItem(r, 1, QTableWidgetItem(f"{v:.6g}" if isinstance(v, float) else str(v)))


class ResidualHistoryTable(QTableWidget):
    """One row per iteration (like a solver console): every residual of every iteration stays visible."""
    MAX_ROWS = 20000          # displayed rows; the complete history is kept in IterationsTab.history

    def __init__(self, parent=None):
        super().__init__(0, 0, parent)
        self.names: list[str] = []
        self.setEditTriggers(QTableWidget.NoEditTriggers)
        self.setAlternatingRowColors(True)
        self.verticalHeader().setVisible(False)

    def set_variables(self, names: list[str]):
        self.names = list(names)
        self.setRowCount(0)
        self.setColumnCount(len(names) + 2)
        self.setHorizontalHeaderLabels(["iter"] + self.names + ["süre [s]"])

    def push(self, iteration: int, residuals: dict[str, float], elapsed: float | None = None, targets: dict | None = None):
        from PySide6.QtGui import QBrush, QColor
        bar = self.verticalScrollBar()
        at_end = bar.value() >= bar.maximum() - 2
        r = self.rowCount()
        self.insertRow(r)
        self.setItem(r, 0, QTableWidgetItem(str(iteration)))
        for c, n in enumerate(self.names, start=1):
            v = residuals.get(n, float("nan"))
            it = QTableWidgetItem(f"{v:.4e}")
            if targets is not None and v <= targets.get(n, DEFAULT_TARGET):
                it.setForeground(QBrush(QColor("#1a7f37")))          # below its target
            self.setItem(r, c, it)
        self.setItem(r, len(self.names) + 1, QTableWidgetItem("-" if elapsed is None else f"{elapsed:.2f}"))
        if self.rowCount() > self.MAX_ROWS:
            self.removeRow(0)
        if at_end:
            self.scrollToBottom()


class ResidualPanel(QWidget):
    """Bottom 'Residual değerleri' tab: targets/status (left) + full per-iteration history (right)."""

    def __init__(self, iterations_tab: IterationsTab, parent=None):
        super().__init__(parent)
        self.iter_tab = iterations_tab
        self.targets_table = ResidualTable()
        self.history_table = ResidualHistoryTable()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        sp = QSplitter(Qt.Horizontal)
        sp.addWidget(self.targets_table)
        sp.addWidget(self.history_table)
        sp.setStretchFactor(1, 3)
        sp.setSizes([420, 900])
        lay.addWidget(sp, 1)
        row = QHBoxLayout()
        b = QPushButton("Geçmişi CSV olarak kaydet…")
        b.clicked.connect(self.save_csv)
        row.addWidget(b)
        row.addStretch(1)
        lay.addLayout(row)

    def set_variables(self, names: list[str]):
        self.targets_table.set_variables(names)
        self.history_table.set_variables(names)

    def push(self, iteration: int, residuals: dict[str, float], elapsed: float | None = None):
        self.targets_table.push(residuals)
        self.history_table.push(iteration, residuals, elapsed, self.targets_table.targets)

    def clear(self):
        self.history_table.setRowCount(0)

    def save_csv(self):
        h = self.iter_tab.history
        if not h.iterations:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Residual geçmişi", "residuals.csv", "CSV (*.csv)")
        if path:
            with open(path, "w", encoding="utf-8") as f:
                f.write("iteration," + ",".join(h.names) + "\n")
                for i, it in enumerate(h.iterations):
                    f.write(str(it) + "," + ",".join(f"{h.values[n][i]:.8e}" for n in h.names) + "\n")
