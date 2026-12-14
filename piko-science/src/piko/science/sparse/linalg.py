"""Linear operators and direct and iterative sparse solvers."""

from piko.science.sparse._expm import expm_multiply
from piko.science.sparse._gmres import gmres
from piko.science.sparse._krylov import bicgstab, cg
from piko.science.sparse._lsqr import lsqr
from piko.science.sparse._lu import (
    MatrixRankWarning,
    SuperLU,
    factorized,
    inv,
    splu,
    spsolve,
)
from piko.science.sparse._operator import LinearOperator, aslinearoperator
from piko.science.sparse._triangular import (
    is_sptriangular,
    norm,
    spbandwidth,
    spsolve_triangular,
)

__all__ = [
    "LinearOperator",
    "MatrixRankWarning",
    "SuperLU",
    "aslinearoperator",
    "bicgstab",
    "cg",
    "expm_multiply",
    "factorized",
    "gmres",
    "inv",
    "is_sptriangular",
    "lsqr",
    "norm",
    "spbandwidth",
    "splu",
    "spsolve",
    "spsolve_triangular",
]
