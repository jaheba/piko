from typing import Literal, overload

from piko.np import _Like, ndarray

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

class LinAlgError(ValueError): ...
class LinAlgWarning(RuntimeWarning): ...

type _Structure = (
    Literal[
        "gen",
        "general",
        "pos",
        "positive definite",
        "lower triangular",
        "upper triangular",
        "diagonal",
        "her",
        "hermitian",
        "sym",
        "symmetric",
    ]
    | None
)

def solve(
    a: _Like,
    b: _Like,
    lower: bool = ...,
    overwrite_a: bool = ...,
    overwrite_b: bool = ...,
    check_finite: bool = ...,
    assume_a: _Structure = ...,
    transposed: bool = ...,
) -> ndarray: ...
def inv(
    a: _Like,
    overwrite_a: bool = ...,
    check_finite: bool = ...,
    *,
    assume_a: _Structure = ...,
    lower: bool = ...,
) -> ndarray: ...
def det(
    a: _Like, overwrite_a: bool = ..., check_finite: bool = ...
) -> float | complex: ...
def solve_triangular(
    a: _Like,
    b: _Like,
    trans: Literal[0, 1, 2, "N", "T", "C"] = ...,
    lower: bool = ...,
    unit_diagonal: bool = ...,
    overwrite_b: bool = ...,
    check_finite: bool = ...,
) -> ndarray: ...
def lu_factor(
    a: _Like, overwrite_a: bool = ..., check_finite: bool = ...
) -> tuple[ndarray, ndarray]: ...
def lu_solve(
    lu_and_piv: tuple[_Like, _Like],
    b: _Like,
    trans: Literal[0, 1, 2] = ...,
    overwrite_b: bool = ...,
    check_finite: bool = ...,
) -> ndarray: ...
@overload
def lu(
    a: _Like,
    permute_l: Literal[False] = ...,
    overwrite_a: bool = ...,
    check_finite: bool = ...,
    p_indices: bool = ...,
) -> tuple[ndarray, ndarray, ndarray]: ...
@overload
def lu(
    a: _Like,
    permute_l: Literal[True],
    overwrite_a: bool = ...,
    check_finite: bool = ...,
    p_indices: bool = ...,
) -> tuple[ndarray, ndarray]: ...
def cholesky(
    a: _Like,
    lower: bool = ...,
    overwrite_a: bool = ...,
    check_finite: bool = ...,
) -> ndarray: ...
def cho_factor(
    a: _Like,
    lower: bool = ...,
    overwrite_a: bool = ...,
    check_finite: bool = ...,
) -> tuple[ndarray, bool]: ...
def cho_solve(
    c_and_lower: tuple[_Like, bool],
    b: _Like,
    overwrite_b: bool = ...,
    check_finite: bool = ...,
) -> ndarray: ...

type _QRPair = tuple[ndarray, ndarray]
type _QRTriple = tuple[ndarray, ndarray, ndarray]

@overload
def qr(
    a: _Like,
    overwrite_a: bool = ...,
    lwork: Literal[-1] | None = ...,
    mode: Literal["full", "economic"] = ...,
    pivoting: Literal[False] = ...,
    check_finite: bool = ...,
) -> _QRPair: ...
@overload
def qr(
    a: _Like,
    overwrite_a: bool = ...,
    lwork: Literal[-1] | None = ...,
    mode: Literal["full", "economic"] = ...,
    *,
    pivoting: Literal[True],
    check_finite: bool = ...,
) -> _QRTriple: ...
@overload
def qr(
    a: _Like,
    overwrite_a: bool = ...,
    lwork: Literal[-1] | None = ...,
    *,
    mode: Literal["r"],
    pivoting: Literal[False] = ...,
    check_finite: bool = ...,
) -> tuple[ndarray]: ...
@overload
def qr(
    a: _Like,
    overwrite_a: bool = ...,
    lwork: Literal[-1] | None = ...,
    *,
    mode: Literal["r"],
    pivoting: Literal[True],
    check_finite: bool = ...,
) -> _QRPair: ...
@overload
def qr(
    a: _Like,
    overwrite_a: bool = ...,
    lwork: Literal[-1] | None = ...,
    *,
    mode: Literal["raw"],
    pivoting: Literal[False] = ...,
    check_finite: bool = ...,
) -> tuple[_QRPair, ndarray]: ...
@overload
def qr(
    a: _Like,
    overwrite_a: bool = ...,
    lwork: Literal[-1] | None = ...,
    *,
    mode: Literal["raw"],
    pivoting: Literal[True],
    check_finite: bool = ...,
) -> tuple[_QRPair, ndarray, ndarray]: ...
@overload
def qr(
    a: _Like,
    overwrite_a: bool = ...,
    lwork: Literal[-1] | None = ...,
    mode: Literal["full", "economic", "r", "raw"] = ...,
    pivoting: bool = ...,
    check_finite: bool = ...,
) -> tuple[ndarray | _QRPair, ...]: ...

type _SVD = tuple[ndarray, ndarray, ndarray]

@overload
def svd(
    a: _Like,
    full_matrices: bool = ...,
    compute_uv: Literal[True] = ...,
    overwrite_a: bool = ...,
    check_finite: bool = ...,
    lapack_driver: Literal["gesdd"] = ...,
) -> _SVD: ...
@overload
def svd(
    a: _Like,
    full_matrices: bool,
    compute_uv: Literal[False],
    overwrite_a: bool = ...,
    check_finite: bool = ...,
    lapack_driver: Literal["gesdd"] = ...,
) -> ndarray: ...
@overload
def svd(
    a: _Like,
    full_matrices: bool = ...,
    *,
    compute_uv: Literal[False],
    overwrite_a: bool = ...,
    check_finite: bool = ...,
    lapack_driver: Literal["gesdd"] = ...,
) -> ndarray: ...
def svdvals(
    a: _Like, overwrite_a: bool = ..., check_finite: bool = ...
) -> ndarray: ...
def diagsvd(s: _Like, M: int, N: int) -> ndarray: ...
def orth(A: _Like, rcond: float | None = ...) -> ndarray: ...
def null_space(
    A: _Like,
    rcond: float | None = ...,
    *,
    overwrite_a: bool = ...,
    check_finite: bool = ...,
    lapack_driver: Literal["gesdd"] = ...,
) -> ndarray: ...
@overload
def pinv(
    a: _Like,
    *,
    atol: float | None = ...,
    rtol: float | None = ...,
    return_rank: Literal[False] = ...,
    check_finite: bool = ...,
) -> ndarray: ...
@overload
def pinv(
    a: _Like,
    *,
    atol: float | None = ...,
    rtol: float | None = ...,
    return_rank: Literal[True],
    check_finite: bool = ...,
) -> tuple[ndarray, int]: ...
def lstsq(
    a: _Like,
    b: _Like,
    cond: float | None = ...,
    overwrite_a: bool = ...,
    overwrite_b: bool = ...,
    check_finite: bool = ...,
    lapack_driver: Literal["gelsd"] | None = ...,
) -> tuple[ndarray, ndarray | float | complex, int, ndarray]: ...
@overload
def eigh(
    a: _Like,
    b: _Like = ...,
    *,
    lower: bool = ...,
    eigvals_only: Literal[False] = ...,
    overwrite_a: bool = ...,
    overwrite_b: bool = ...,
    type: Literal[1, 2, 3] = ...,
    check_finite: bool = ...,
    subset_by_index: tuple[int, int] | list[int] | None = ...,
    subset_by_value: tuple[float, float] | list[float] | None = ...,
    driver: None = ...,
) -> tuple[ndarray, ndarray]: ...
@overload
def eigh(
    a: _Like,
    b: _Like = ...,
    *,
    lower: bool = ...,
    eigvals_only: Literal[True],
    overwrite_a: bool = ...,
    overwrite_b: bool = ...,
    type: Literal[1, 2, 3] = ...,
    check_finite: bool = ...,
    subset_by_index: tuple[int, int] | list[int] | None = ...,
    subset_by_value: tuple[float, float] | list[float] | None = ...,
    driver: None = ...,
) -> ndarray: ...
def eigvalsh(
    a: _Like,
    b: _Like = ...,
    *,
    lower: bool = ...,
    overwrite_a: bool = ...,
    overwrite_b: bool = ...,
    type: Literal[1, 2, 3] = ...,
    check_finite: bool = ...,
    subset_by_index: tuple[int, int] | list[int] | None = ...,
    subset_by_value: tuple[float, float] | list[float] | None = ...,
    driver: None = ...,
) -> ndarray: ...
@overload
def pinvh(
    a: _Like,
    atol: float | None = ...,
    rtol: float | None = ...,
    lower: bool = ...,
    return_rank: Literal[False] = ...,
    check_finite: bool = ...,
) -> ndarray: ...
@overload
def pinvh(
    a: _Like,
    atol: float | None,
    rtol: float | None,
    lower: bool,
    return_rank: Literal[True],
    check_finite: bool = ...,
) -> tuple[ndarray, int]: ...
@overload
def pinvh(
    a: _Like,
    atol: float | None = ...,
    rtol: float | None = ...,
    lower: bool = ...,
    *,
    return_rank: Literal[True],
    check_finite: bool = ...,
) -> tuple[ndarray, int]: ...
def norm(
    a: _Like,
    ord: float | Literal["fro", "f", "nuc"] | None = ...,
    axis: int | tuple[int, ...] | None = ...,
    keepdims: bool = ...,
    check_finite: bool = ...,
) -> float | ndarray: ...
def ishermitian(
    a: _Like, atol: float | None = ..., rtol: float | None = ...
) -> bool: ...
def issymmetric(
    a: _Like, atol: float | None = ..., rtol: float | None = ...
) -> bool: ...
def solve_banded(
    l_and_u: tuple[int, int],
    ab: _Like,
    b: _Like,
    overwrite_ab: bool = ...,
    overwrite_b: bool = ...,
    check_finite: bool = ...,
) -> ndarray: ...
def solveh_banded(
    ab: _Like,
    b: _Like,
    overwrite_ab: bool = ...,
    overwrite_b: bool = ...,
    lower: bool = ...,
    check_finite: bool = ...,
) -> ndarray: ...
def cholesky_banded(
    ab: _Like,
    overwrite_ab: bool = ...,
    lower: bool = ...,
    check_finite: bool = ...,
) -> ndarray: ...
def cho_solve_banded(
    cb_and_lower: tuple[_Like, bool],
    b: _Like,
    overwrite_b: bool = ...,
    check_finite: bool = ...,
) -> ndarray: ...
def toeplitz(c: _Like, r: _Like | None = ...) -> ndarray: ...
def hankel(c: _Like, r: _Like | None = ...) -> ndarray: ...
def circulant(c: _Like) -> ndarray: ...
def matmul_toeplitz(
    c_or_cr: _Like | tuple[_Like, _Like],
    x: _Like,
    check_finite: bool = ...,
    workers: int | None = ...,
) -> ndarray: ...
def solve_toeplitz(
    c_or_cr: _Like | tuple[_Like, _Like], b: _Like, check_finite: bool = ...
) -> ndarray: ...
def solve_circulant(
    c: _Like,
    b: _Like,
    singular: Literal["raise", "lstsq"] = ...,
    tol: float | None = ...,
    caxis: int = ...,
    baxis: int = ...,
    outaxis: int = ...,
) -> ndarray: ...
def cosm(A: _Like) -> ndarray: ...
def sinm(A: _Like) -> ndarray: ...
def tanm(A: _Like) -> ndarray: ...
def coshm(A: _Like) -> ndarray: ...
def sinhm(A: _Like) -> ndarray: ...
def tanhm(A: _Like) -> ndarray: ...
def expm(A: _Like) -> ndarray: ...
@overload
def expm_frechet(
    A: _Like,
    E: _Like,
    method: Literal["SPS", "blockEnlarge"] | None = ...,
    compute_expm: Literal[True] = ...,
    check_finite: bool = ...,
) -> tuple[ndarray, ndarray]: ...
@overload
def expm_frechet(
    A: _Like,
    E: _Like,
    method: Literal["SPS", "blockEnlarge"] | None = ...,
    *,
    compute_expm: Literal[False],
    check_finite: bool = ...,
) -> ndarray: ...
@overload
def expm_frechet(
    A: _Like,
    E: _Like,
    method: Literal["SPS", "blockEnlarge"] | None = ...,
    compute_expm: bool = ...,
    check_finite: bool = ...,
) -> tuple[ndarray, ndarray] | ndarray: ...
def qr_update(
    Q: _Like,
    R: _Like,
    u: _Like,
    v: _Like,
    overwrite_qruv: bool = ...,
    check_finite: bool = ...,
) -> tuple[ndarray, ndarray]: ...
def qr_insert(
    Q: _Like,
    R: _Like,
    u: _Like,
    k: int,
    which: Literal["row", "col"] = ...,
    rcond: float | None = ...,
    overwrite_qru: bool = ...,
    check_finite: bool = ...,
) -> tuple[ndarray, ndarray]: ...
def qr_delete(
    Q: _Like,
    R: _Like,
    k: int,
    p: int = ...,
    which: Literal["row", "col"] = ...,
    overwrite_qr: bool = ...,
    check_finite: bool = ...,
) -> tuple[ndarray, ndarray]: ...
@overload
def hessenberg(
    a: _Like,
    calc_q: Literal[False] = ...,
    overwrite_a: bool = ...,
    check_finite: bool = ...,
) -> ndarray: ...
@overload
def hessenberg(
    a: _Like,
    calc_q: Literal[True],
    overwrite_a: bool = ...,
    check_finite: bool = ...,
) -> tuple[ndarray, ndarray]: ...
def schur(
    a: _Like,
    output: Literal["real", "complex", "r", "c"] = ...,
    lwork: int | None = ...,
    overwrite_a: bool = ...,
    sort: None = ...,
    check_finite: bool = ...,
) -> tuple[ndarray, ndarray]: ...
def rsf2csf(
    T: _Like, Z: _Like, check_finite: bool = ...
) -> tuple[ndarray, ndarray]: ...
def eigvals(
    a: _Like,
    b: _Like | None = ...,
    overwrite_a: bool = ...,
    overwrite_b: bool = ...,
    check_finite: bool = ...,
    homogeneous_eigvals: bool = ...,
) -> ndarray: ...
@overload
def eig(
    a: _Like,
    b: _Like | None = ...,
    left: Literal[False] = ...,
    right: Literal[True] = ...,
    overwrite_a: bool = ...,
    overwrite_b: bool = ...,
    check_finite: bool = ...,
    homogeneous_eigvals: bool = ...,
) -> tuple[ndarray, ndarray]: ...
@overload
def eig(
    a: _Like,
    b: _Like | None,
    left: Literal[True],
    right: Literal[True] = ...,
    overwrite_a: bool = ...,
    overwrite_b: bool = ...,
    check_finite: bool = ...,
    homogeneous_eigvals: bool = ...,
) -> tuple[ndarray, ndarray, ndarray]: ...
@overload
def eig(
    a: _Like,
    b: _Like | None,
    left: Literal[False],
    right: Literal[False],
    overwrite_a: bool = ...,
    overwrite_b: bool = ...,
    check_finite: bool = ...,
    homogeneous_eigvals: bool = ...,
) -> ndarray: ...
@overload
def eig(
    a: _Like,
    b: _Like | None,
    left: Literal[True],
    right: Literal[False],
    overwrite_a: bool = ...,
    overwrite_b: bool = ...,
    check_finite: bool = ...,
    homogeneous_eigvals: bool = ...,
) -> tuple[ndarray, ndarray]: ...
@overload
def eig(
    a: _Like,
    b: _Like | None = ...,
    *,
    left: Literal[True],
    right: Literal[True] = ...,
    overwrite_a: bool = ...,
    overwrite_b: bool = ...,
    check_finite: bool = ...,
    homogeneous_eigvals: bool = ...,
) -> tuple[ndarray, ndarray, ndarray]: ...
@overload
def eig(
    a: _Like,
    b: _Like | None = ...,
    *,
    left: Literal[False] = ...,
    right: Literal[False],
    overwrite_a: bool = ...,
    overwrite_b: bool = ...,
    check_finite: bool = ...,
    homogeneous_eigvals: bool = ...,
) -> ndarray: ...
@overload
def eig(
    a: _Like,
    b: _Like | None = ...,
    *,
    left: Literal[True],
    right: Literal[False],
    overwrite_a: bool = ...,
    overwrite_b: bool = ...,
    check_finite: bool = ...,
    homogeneous_eigvals: bool = ...,
) -> tuple[ndarray, ndarray]: ...
def solve_sylvester(a: _Like, b: _Like, q: _Like) -> ndarray: ...
def solve_continuous_lyapunov(a: _Like, q: _Like) -> ndarray: ...
def solve_discrete_lyapunov(
    a: _Like, q: _Like, method: Literal["direct", "bilinear"] | None = ...
) -> ndarray: ...
def polar(
    a: _Like, side: Literal["right", "left"] = ...
) -> tuple[ndarray, ndarray]: ...
def orthogonal_procrustes(
    A: _Like, B: _Like, check_finite: bool = ...
) -> tuple[ndarray, float]: ...
def subspace_angles(A: _Like, B: _Like) -> ndarray: ...
def sqrtm(A: _Like) -> ndarray: ...
def companion(a: _Like) -> ndarray: ...
def fiedler_companion(a: _Like) -> ndarray: ...
def leslie(f: _Like, s: _Like) -> ndarray: ...
def convolution_matrix(
    a: _Like, n: int, mode: Literal["full", "same", "valid"] = ...
) -> ndarray: ...

type _Kind = Literal["lower", "upper", "symmetric"]

def block_diag(*arrs: _Like) -> ndarray: ...
def dft(n: int, scale: Literal["n", "sqrtn"] | None = ...) -> ndarray: ...
def hadamard(n: int, dtype: str | type = ...) -> ndarray: ...
def helmert(n: int, full: bool = ...) -> ndarray: ...
def hilbert(n: int) -> ndarray: ...
def invhilbert(n: int, exact: bool = ...) -> ndarray: ...
def pascal(n: int, kind: _Kind = ..., exact: bool = ...) -> ndarray: ...
def invpascal(n: int, kind: _Kind = ..., exact: bool = ...) -> ndarray: ...
def fiedler(a: _Like) -> ndarray: ...
@overload
def eigh_tridiagonal(
    d: _Like,
    e: _Like,
    eigvals_only: Literal[False] = ...,
    select: Literal["a", "v", "i"] = ...,
    select_range: _Like | None = ...,
    check_finite: bool = ...,
    tol: float = ...,
    lapack_driver: Literal["auto"] = ...,
) -> tuple[ndarray, ndarray]: ...
@overload
def eigh_tridiagonal(
    d: _Like,
    e: _Like,
    eigvals_only: Literal[True],
    select: Literal["a", "v", "i"] = ...,
    select_range: _Like | None = ...,
    check_finite: bool = ...,
    tol: float = ...,
    lapack_driver: Literal["auto"] = ...,
) -> ndarray: ...
def eigvalsh_tridiagonal(
    d: _Like,
    e: _Like,
    select: Literal["a", "v", "i"] = ...,
    select_range: _Like | None = ...,
    check_finite: bool = ...,
    tol: float = ...,
    lapack_driver: Literal["auto"] = ...,
) -> ndarray: ...
