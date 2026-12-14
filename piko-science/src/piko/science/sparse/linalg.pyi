from collections.abc import Callable, Sequence
from typing import ClassVar, overload

from piko.np import _Like, ndarray
from piko.np import dtype as _dtype
from piko.science.sparse import csc_array, sparray

from piko import _DType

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
type _Action = Callable[[ndarray], _Like]
type _Matrix = sparray | ndarray | LinearOperator

class LinearOperator:
    ndim: ClassVar[int]
    shape: tuple[int, int]
    dtype: _dtype
    def __init__(
        self,
        shape: Sequence[int],
        matvec: _Action,
        rmatvec: _Action | None = None,
        matmat: _Action | None = None,
        dtype: _DType | None = None,
        rmatmat: _Action | None = None,
        *,
        xp: object = None,
    ) -> None: ...
    def matvec(self, x: _Like) -> ndarray: ...
    def rmatvec(self, x: _Like) -> ndarray: ...
    def matmat(self, X: _Like) -> ndarray: ...
    def rmatmat(self, X: _Like) -> ndarray: ...
    def adjoint(self) -> LinearOperator: ...
    def transpose(self) -> LinearOperator: ...
    @property
    def H(self) -> LinearOperator: ...
    @property
    def T(self) -> LinearOperator: ...
    def dot(self, x: _Like | LinearOperator) -> ndarray | LinearOperator: ...
    @overload
    def __matmul__(self, other: LinearOperator) -> LinearOperator: ...
    @overload
    def __matmul__(self, other: _Like) -> ndarray: ...
    def __call__(
        self, x: _Like | LinearOperator
    ) -> ndarray | LinearOperator: ...
    def __pow__(self, p: int) -> LinearOperator: ...
    def __mul__(
        self, other: _Like | LinearOperator
    ) -> ndarray | LinearOperator: ...
    def __rmul__(self, other: complex) -> LinearOperator: ...
    def __neg__(self) -> LinearOperator: ...
    def __add__(self, other: LinearOperator) -> LinearOperator: ...
    def __sub__(self, other: LinearOperator) -> LinearOperator: ...

def aslinearoperator(A: object) -> LinearOperator: ...
def bicgstab(
    A: _Matrix,
    b: _Like,
    x0: _Like | None = None,
    *,
    rtol: float = 1e-5,
    atol: float = 0.0,
    maxiter: int | None = None,
    M: _Matrix | None = None,
    callback: Callable[[ndarray], object] | None = None,
) -> tuple[ndarray, int]: ...
def cg(
    A: _Matrix,
    b: _Like,
    x0: _Like | None = None,
    *,
    rtol: float = 1e-5,
    atol: float = 0.0,
    maxiter: int | None = None,
    M: _Matrix | None = None,
    callback: Callable[[ndarray], object] | None = None,
) -> tuple[ndarray, int]: ...
def expm_multiply(
    A: _Matrix,
    B: _Like | sparray,
    start: float | None = None,
    stop: float | None = None,
    num: int | None = None,
    endpoint: bool | None = None,
    traceA: complex | None = None,
) -> ndarray: ...
def gmres(
    A: _Matrix,
    b: _Like,
    x0: _Like | None = None,
    *,
    rtol: float = 1e-5,
    atol: float = 0.0,
    restart: int | None = None,
    maxiter: int | None = None,
    M: _Matrix | None = None,
    callback: Callable[..., object] | None = None,
    callback_type: str | None = None,
) -> tuple[ndarray, int]: ...
def lsqr(
    A: _Matrix,
    b: _Like,
    damp: float = 0.0,
    atol: float = 1e-6,
    btol: float = 1e-6,
    conlim: float = 1e8,
    iter_lim: int | None = None,
    show: bool = False,
    calc_var: bool = False,
    x0: _Like | None = None,
) -> tuple[
    ndarray, int, int, float, float, float, float, float, float, ndarray
]: ...
def is_sptriangular(A: sparray) -> tuple[bool, bool]: ...
def spbandwidth(A: sparray) -> tuple[int, int]: ...
def spsolve_triangular(
    A: sparray,
    b: _Like,
    lower: bool = True,
    overwrite_A: bool = False,
    overwrite_b: bool = False,
    unit_diagonal: bool = False,
) -> ndarray: ...
def norm(
    x: sparray,
    ord: float | str | None = None,
    axis: int | tuple[int, ...] | None = None,
) -> float | ndarray: ...

class MatrixRankWarning(UserWarning): ...

class SuperLU:
    shape: tuple[int, int]
    def __init__(
        self, a: sparray, order: Sequence[int], threshold: float
    ) -> None: ...
    @property
    def L(self) -> csc_array: ...
    @property
    def U(self) -> csc_array: ...
    @property
    def perm_r(self) -> ndarray: ...
    @property
    def perm_c(self) -> ndarray: ...
    @property
    def nnz(self) -> int: ...
    def solve(self, rhs: _Like, trans: str = "N") -> ndarray: ...

def splu(
    A: sparray | _Like,
    permc_spec: str | None = None,
    diag_pivot_thresh: float | None = None,
    relax: int | None = None,
    panel_size: int | None = None,
    options: dict | None = None,
) -> SuperLU: ...
def factorized(A: sparray | _Like) -> Callable[[_Like], ndarray]: ...
@overload
def spsolve(
    A: sparray | _Like,
    b: sparray,
    permc_spec: str | None = None,
    use_umfpack: bool = True,
) -> sparray | ndarray: ...
@overload
def spsolve(
    A: sparray | _Like,
    b: _Like,
    permc_spec: str | None = None,
    use_umfpack: bool = True,
) -> ndarray: ...
def inv(A: sparray) -> sparray: ...
