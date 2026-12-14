"""Background execution so the GUI thread never blocks on long operations."""
from __future__ import annotations

import traceback

from PySide6.QtCore import QThread, Signal


class TaskRunner(QThread):
    succeeded = Signal(object)
    failed = Signal(str, str)      # short message, traceback

    def __init__(self, fn, *args, parent=None, **kwargs):
        super().__init__(parent)
        self._fn, self._args, self._kwargs = fn, args, kwargs

    def run(self):
        try:
            self.succeeded.emit(self._fn(*self._args, **self._kwargs))
        except Exception as exc:  # never let a worker exception kill the app
            self.failed.emit(f"{type(exc).__name__}: {exc}", traceback.format_exc())
