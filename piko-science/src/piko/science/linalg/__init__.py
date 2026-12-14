"""Dense linear algebra for small real or complex matrices."""

from piko.science.linalg._banded import (
    cho_solve_banded,
    cholesky_banded,
    solve_banded,
    solveh_banded,
)
from piko.science.linalg._cholesky import cho_factor, cho_solve, cholesky
from piko.science.linalg._companion import (
    companion,
    convolution_matrix,
    fiedler_companion,
    leslie,
)
from piko.science.linalg._constructors import (
    block_diag,
    dft,
    fiedler,
    hadamard,
    helmert,
    hilbert,
    invhilbert,
    invpascal,
    pascal,
)
from piko.science.linalg._eig import (
    eig,
    eigvals,
)
from piko.science.linalg._eigh import eigh, eigvalsh, pinvh
from piko.science.linalg._expm import (
    coshm,
    cosm,
    expm,
    expm_frechet,
    sinhm,
    sinm,
    tanhm,
    tanm,
)
from piko.science.linalg._lu import det, inv, lu, lu_factor, lu_solve, solve
from piko.science.linalg._matrix import (
    LinAlgError,
    LinAlgWarning,
    solve_triangular,
)
from piko.science.linalg._norm import ishermitian, issymmetric, norm
from piko.science.linalg._polar import (
    orthogonal_procrustes,
    polar,
    subspace_angles,
)
from piko.science.linalg._qr import qr
from piko.science.linalg._qr_update import (
    qr_delete,
    qr_insert,
    qr_update,
)
from piko.science.linalg._schur import (
    hessenberg,
    rsf2csf,
    schur,
)
from piko.science.linalg._sqrtm import sqrtm
from piko.science.linalg._structured import (
    circulant,
    hankel,
    matmul_toeplitz,
    solve_circulant,
    solve_toeplitz,
    toeplitz,
)
from piko.science.linalg._svd import (
    diagsvd,
    lstsq,
    null_space,
    orth,
    pinv,
    svd,
    svdvals,
)
from piko.science.linalg._sylvester import (
    solve_continuous_lyapunov,
    solve_discrete_lyapunov,
    solve_sylvester,
)
from piko.science.linalg._tridiagonal import (
    eigh_tridiagonal,
    eigvalsh_tridiagonal,
)

__all__ = [
    "LinAlgError",
    "LinAlgWarning",
    "block_diag",
    "cho_factor",
    "cho_solve",
    "cho_solve_banded",
    "cholesky",
    "cholesky_banded",
    "circulant",
    "companion",
    "convolution_matrix",
    "coshm",
    "cosm",
    "det",
    "dft",
    "diagsvd",
    "eig",
    "eigh",
    "eigh_tridiagonal",
    "eigvals",
    "eigvalsh",
    "eigvalsh_tridiagonal",
    "expm",
    "expm_frechet",
    "fiedler",
    "fiedler_companion",
    "hadamard",
    "hankel",
    "helmert",
    "hessenberg",
    "hilbert",
    "inv",
    "invhilbert",
    "invpascal",
    "ishermitian",
    "issymmetric",
    "leslie",
    "lstsq",
    "lu",
    "lu_factor",
    "lu_solve",
    "matmul_toeplitz",
    "norm",
    "null_space",
    "orth",
    "orthogonal_procrustes",
    "pascal",
    "pinv",
    "pinvh",
    "polar",
    "qr",
    "qr_delete",
    "qr_insert",
    "qr_update",
    "rsf2csf",
    "schur",
    "sinhm",
    "sinm",
    "solve",
    "solve_banded",
    "solve_circulant",
    "solve_continuous_lyapunov",
    "solve_discrete_lyapunov",
    "solve_sylvester",
    "solve_toeplitz",
    "solve_triangular",
    "solveh_banded",
    "sqrtm",
    "subspace_angles",
    "svd",
    "svdvals",
    "tanhm",
    "tanm",
    "toeplitz",
]
