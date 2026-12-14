"""Machine resource detection and (rough) memory estimates."""
from __future__ import annotations

import os
import shutil
from dataclasses import dataclass

import psutil


@dataclass
class Resources:
    logical_cores: int
    physical_cores: int
    ram_total_gb: float
    ram_available_gb: float
    disk_free_gb: float
    default_cores: int


def detect_resources(path: str | os.PathLike = ".") -> Resources:
    logical = os.cpu_count() or 1
    physical = psutil.cpu_count(logical=False) or logical
    vm = psutil.virtual_memory()
    disk = shutil.disk_usage(path)
    # safe default: leave one physical core for the OS/GUI
    default = max(1, physical - 1) if physical > 2 else max(1, physical)
    return Resources(logical, physical, vm.total / 1e9, vm.available / 1e9, disk.free / 1e9, default)


# MEASURED peak resident memory of the C++ core INCLUDING its own SU2 reading and geometry (direct mode, linux VmHWM):
# 2-D quads 1.08 KB/cell (1M cells), 3-D hex 1.47 KB/cell (72k cells), 3-D tets 1.14 KB/cell (96k cells).
# Per extra transport equation: ~170 B/cell, from the Spalart-Allmaras arrays (nuTilde, mu_t, wall distance, gradient, matrix, explicit
# stress term). MEASURED v0.5 (2-D C-grid, SA, Python pre-processing path): 82k cells -> peak 1.23 KB/cell, 34k cells -> 1.31 KB/cell.
_KB_PER_CELL = {2: 1.1, 3: 1.5}


def estimate_solver_memory_gb(n_cells: int, dim: int, n_transport_eq: int = 4, safety: float = 1.25) -> float:
    """Order-of-magnitude estimate of the C++ solver's peak memory. ``n_transport_eq`` counts the equations beyond
    the laminar incompressible set (u, v[, w], p) - e.g. dim + 2 for Spalart-Allmaras."""
    extra = max(0, n_transport_eq - (dim + 1)) * 170e-6       # KB -> GB per cell
    return n_cells * (_KB_PER_CELL.get(dim, 1.5) * 1e-6 + extra) * safety


def preprocessing_memory_gb(n_cells: int, dim: int, direct: bool = False) -> float:
    """Extra memory of the Python pre-processing path (non-SU2 formats). MEASURED: ~0.9 KB/cell (2-D), ~2.7 KB/cell (3-D, small mesh)
    for topology+geometry+export, plus the Python mesh itself. In direct mode (SU2 file read by the C++ core) it is 0: already in the estimate above."""
    if direct:
        return 0.0
    return n_cells * (0.9 if dim == 2 else 2.7) * 1e-6


def memory_warning(n_cells: int, dim: int, n_eq: int, res: Resources, direct: bool = False) -> str | None:
    need = estimate_solver_memory_gb(n_cells, dim, n_eq)
    pre = preprocessing_memory_gb(n_cells, dim, direct)
    if need + pre > 0.8 * res.ram_available_gb:
        return (f"Tahmini bellek: çözücü ~{need:.1f} GB" + (f" + Python ön-işleme ~{pre:.1f} GB" if pre else "") +
                f", kullanılabilir RAM {res.ram_available_gb:.1f} GB. Bellek taşması riski var.")
    return None
