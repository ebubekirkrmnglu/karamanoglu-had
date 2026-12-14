"""Point/line sampling of cell-centred results (linear interpolation on a Delaunay triangulation)."""
from __future__ import annotations

import numpy as np
from scipy.interpolate import LinearNDInterpolator


class FieldSampler:
    """Interpolate cell-centred fields, optionally including boundary-face values so lines reach the wall."""

    def __init__(self, cell_centers: np.ndarray, fields: dict, boundary: dict | None = None):
        pts = cell_centers[:, :2]
        self._interp = {}
        for name, vals in fields.items():
            if name in ("cell_centers",):
                continue
            P, V = pts, np.asarray(vals, float)
            if boundary is not None and name in boundary:
                P = np.vstack([pts, boundary["points"][:, :2]])
                V = np.concatenate([V, boundary[name]])
            self._interp[name] = LinearNDInterpolator(P, V)

    def at(self, name: str, xy: np.ndarray) -> np.ndarray:
        return self._interp[name](np.asarray(xy, float))

    def line(self, name: str, p0, p1, n: int = 101):
        t = np.linspace(0.0, 1.0, n)
        pts = np.outer(1 - t, p0) + np.outer(t, p1)
        return t, self.at(name, pts)
