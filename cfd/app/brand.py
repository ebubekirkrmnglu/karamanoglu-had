"""Top-right brand text shown consistently in every main window and dialog."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHBoxLayout, QLabel, QVBoxLayout, QWidget

from .. import BRAND


def brand_label() -> QLabel:
    lab = QLabel(BRAND)
    lab.setObjectName("brandLabel")
    lab.setStyleSheet("font-weight: 700; letter-spacing: 1px; padding: 2px 10px; color: #1b4f8f;")
    lab.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
    return lab


def branded_dialog_layout(dialog: QWidget, title: str) -> QVBoxLayout:
    """Return the main layout of ``dialog`` whose first row has the title (left) and brand (right)."""
    root = QVBoxLayout(dialog)
    row = QHBoxLayout()
    t = QLabel(f"<b>{title}</b>")
    row.addWidget(t, 1)
    row.addWidget(brand_label(), 0, Qt.AlignRight | Qt.AlignTop)
    root.addLayout(row)
    return root
