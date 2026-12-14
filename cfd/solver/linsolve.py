"""Linear-system helpers (SciPy). Direct LU for moderate sizes, ILU-preconditioned Krylov for large ones."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

DIRECT_LIMIT = 60_000


class LinearSolver:
    """Solve A x = b for one or several right-hand sides."""

    def __init__(self, A: sp.spmatrix, symmetric: bool = False, tol: float = 1e-8):
        self.A = A.tocsc()
        self.n = A.shape[0]
        self.symmetric, self.tol = symmetric, tol
        self._lu = None
        self._ilu = None
        if self.n <= DIRECT_LIMIT:
            self._lu = spla.splu(self.A)
        else:
            self._ilu = spla.LinearOperator(self.A.shape, spla.spilu(self.A, drop_tol=1e-4, fill_factor=10).solve)

    def solve(self, b: np.ndarray, x0: np.ndarray | None = None) -> np.ndarray:
        if self._lu is not None:
            return self._lu.solve(b)
        b2 = b.reshape(self.n, -1)
        out = np.empty_like(b2)
        for k in range(b2.shape[1]):
            guess = None if x0 is None else x0.reshape(self.n, -1)[:, k]
            if self.symmetric:
                x, info = spla.cg(self.A, b2[:, k], x0=guess, rtol=self.tol, M=self._ilu, maxiter=500)
            else:
                x, info = spla.bicgstab(self.A, b2[:, k], x0=guess, rtol=self.tol, M=self._ilu, maxiter=500)
            if info != 0:
                raise RuntimeError(f"Linear solver did not converge (info={info}); check mesh quality / relaxation factors")
            out[:, k] = x
        return out.reshape(b.shape)
