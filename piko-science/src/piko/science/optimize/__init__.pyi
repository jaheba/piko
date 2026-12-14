from collections.abc import Callable, Sequence
from typing import Any, Literal, overload

from piko.np import _Like, ndarray
from piko.np import dtype as _dtype

__all__ = [
    "LbfgsInvHessProduct",
    "OptimizeResult",
    "OptimizeWarning",
    "RootResults",
    "approx_fprime",
    "bisect",
    "bracket",
    "brent",
    "brentq",
    "check_grad",
    "curve_fit",
    "fminbound",
    "fsolve",
    "golden",
    "least_squares",
    "leastsq",
    "line_search",
    "linear_sum_assignment",
    "lsq_linear",
    "minimize",
    "minimize_scalar",
    "newton",
    "nnls",
    "ridder",
    "root",
    "root_scalar",
    "rosen",
    "rosen_der",
    "rosen_hess",
    "rosen_hess_prod",
]

type _Function = Callable[..., float]
type _Solution = float | tuple[float, RootResults]

class OptimizeResult(dict[str, Any]):
    def __getattr__(self, name: str) -> Any: ...
    def __setattr__(self, name: str, value: Any) -> None: ...
    def __delattr__(self, name: str) -> None: ...

class RootResults(OptimizeResult):
    root: float
    iterations: int | float
    function_calls: int
    converged: bool
    method: str
    flag: str
    def __init__(
        self,
        root: float,
        iterations: float,
        function_calls: int,
        flag: int | str,
        method: str,
    ) -> None: ...

def bisect(
    f: _Function,
    a: float,
    b: float,
    args: tuple = ...,
    xtol: float = ...,
    rtol: float = ...,
    maxiter: int = ...,
    full_output: bool = ...,
    disp: bool = ...,
) -> _Solution: ...
def brentq(
    f: _Function,
    a: float,
    b: float,
    args: tuple = ...,
    xtol: float = ...,
    rtol: float = ...,
    maxiter: int = ...,
    full_output: bool = ...,
    disp: bool = ...,
) -> _Solution: ...
def ridder(
    f: _Function,
    a: float,
    b: float,
    args: tuple = ...,
    xtol: float = ...,
    rtol: float = ...,
    maxiter: int = ...,
    full_output: bool = ...,
    disp: bool = ...,
) -> _Solution: ...
def newton(
    func: _Function,
    x0: float,
    fprime: _Function | None = ...,
    args: tuple = ...,
    tol: float = ...,
    maxiter: int = ...,
    fprime2: _Function | None = ...,
    x1: float | None = ...,
    rtol: float = ...,
    full_output: bool = ...,
    disp: bool = ...,
) -> _Solution: ...
def root_scalar(
    f: Callable[..., float | tuple[float, ...]],
    args: tuple = ...,
    method: str | None = ...,
    bracket: Sequence[float] | None = ...,
    fprime: _Function | bool | None = ...,
    fprime2: _Function | bool | None = ...,
    x0: float | None = ...,
    x1: float | None = ...,
    xtol: float | None = ...,
    rtol: float | None = ...,
    maxiter: int | None = ...,
    options: dict | None = ...,
) -> RootResults: ...
def minimize_scalar(
    fun: _Function,
    bracket: Sequence[float] | None = ...,
    bounds: Sequence[float] | None = ...,
    args: tuple = ...,
    method: Literal["bounded", "brent", "golden"] | None = ...,
    tol: float | None = ...,
    options: dict | None = ...,
) -> OptimizeResult: ...
def bracket(
    func: _Function,
    xa: float = ...,
    xb: float = ...,
    args: tuple = ...,
    grow_limit: float = ...,
    maxiter: int = ...,
) -> tuple[float, float, float, float, float, float, int]: ...
def brent(
    func: _Function,
    args: tuple = ...,
    brack: Sequence[float] | None = ...,
    tol: float = ...,
    full_output: int = ...,
    maxiter: int = ...,
) -> float | tuple[float, float, int, int]: ...
def golden(
    func: _Function,
    args: tuple = ...,
    brack: Sequence[float] | None = ...,
    tol: float = ...,
    full_output: int = ...,
    maxiter: int = ...,
) -> float | tuple[float, float, int]: ...
def fminbound(
    func: _Function,
    x1: float,
    x2: float,
    args: tuple = ...,
    xtol: float = ...,
    maxfun: int = ...,
    full_output: int = ...,
    disp: int = ...,
) -> float | tuple[float, float, int, int]: ...

type _Jac = Literal["2-point", "3-point"] | Callable[..., _Like]
type _Bounds = tuple[_Like, _Like] | list[_Like]
type _Loss = Literal["linear", "soft_l1", "huber", "cauchy", "arctan"]

class _LeastSquaresResult(OptimizeResult):
    x: ndarray
    cost: float
    fun: ndarray
    jac: ndarray
    grad: ndarray
    optimality: float
    active_mask: ndarray
    nfev: int
    njev: int | None
    status: int
    message: str
    success: bool

def least_squares(
    fun: Callable[..., _Like],
    x0: _Like,
    jac: _Jac = ...,
    bounds: _Bounds = ...,
    method: Literal["trf", "lm"] = ...,
    ftol: float | None = ...,
    xtol: float | None = ...,
    gtol: float | None = ...,
    x_scale: _Like = ...,
    loss: _Loss = ...,
    f_scale: float = ...,
    diff_step: _Like = ...,
    tr_solver: Literal["exact"] | None = ...,
    tr_options: dict | None = ...,
    jac_sparsity: None = ...,
    max_nfev: int | None = ...,
    verbose: Literal[0] = ...,
    args: tuple = ...,
    kwargs: dict | None = ...,
    callback: Callable[[ndarray], object] | None = ...,
    workers: None = ...,
) -> _LeastSquaresResult: ...

class OptimizeWarning(UserWarning): ...

@overload
def curve_fit(
    f: Callable[..., _Like],
    xdata: _Like,
    ydata: _Like,
    p0: _Like = ...,
    sigma: _Like = ...,
    absolute_sigma: bool = ...,
    check_finite: bool | None = ...,
    bounds: _Bounds = ...,
    method: Literal["lm", "trf"] | None = ...,
    jac: _Jac | None = ...,
    *,
    full_output: Literal[False] = ...,
    nan_policy: Literal["raise", "omit"] | None = ...,
    **kwargs: Any,
) -> tuple[ndarray, ndarray]: ...
@overload
def curve_fit(
    f: Callable[..., _Like],
    xdata: _Like,
    ydata: _Like,
    p0: _Like = ...,
    sigma: _Like = ...,
    absolute_sigma: bool = ...,
    check_finite: bool | None = ...,
    bounds: _Bounds = ...,
    method: Literal["lm", "trf"] | None = ...,
    jac: _Jac | None = ...,
    *,
    full_output: Literal[True],
    nan_policy: Literal["raise", "omit"] | None = ...,
    **kwargs: Any,
) -> tuple[ndarray, ndarray, dict[str, Any], str, int]: ...
def linear_sum_assignment(
    cost_matrix: _Like, maximize: bool = ...
) -> tuple[ndarray, ndarray]: ...
def nnls(
    A: _Like, b: _Like, *, maxiter: int | None = ...
) -> tuple[ndarray, float]: ...
def lsq_linear(
    A: _Like,
    b: _Like,
    bounds: tuple[_Like, _Like] = ...,
    method: str = ...,
    tol: float = ...,
    lsq_solver: str | None = ...,
    lsmr_tol: float | str | None = ...,
    max_iter: int | None = ...,
    verbose: int = ...,
    *,
    lsmr_maxiter: int | None = ...,
) -> OptimizeResult: ...
def rosen(x: _Like) -> float | ndarray: ...
def rosen_der(x: _Like) -> ndarray: ...
def rosen_hess(x: _Like) -> ndarray: ...
def rosen_hess_prod(x: _Like, p: _Like) -> ndarray: ...
def approx_fprime(
    xk: _Like, f: Callable[..., _Like], epsilon: _Like = ..., *args: Any
) -> ndarray: ...
def check_grad(
    func: Callable[..., _Like],
    grad: Callable[..., _Like],
    x0: _Like,
    *args: Any,
    epsilon: _Like = ...,
    direction: Literal["all"] = ...,
    rng: None = ...,
    seed: None = ...,
) -> float: ...
def line_search(
    f: _Function,
    myfprime: Callable[..., _Like],
    xk: _Like,
    pk: _Like,
    gfk: _Like | None = ...,
    old_fval: float | None = ...,
    old_old_fval: float | None = ...,
    args: tuple = ...,
    c1: float = ...,
    c2: float = ...,
    amax: float | None = ...,
    extra_condition: Callable[[float, ndarray, float, ndarray], bool]
    | None = ...,
    maxiter: int = ...,
) -> tuple[float | None, int, int, float | None, float, ndarray | None]: ...
def minimize(
    fun: Callable[..., Any],
    x0: _Like,
    args: tuple = ...,
    method: str | None = ...,
    jac: _Jac | bool | None = ...,
    hess: Callable[..., _Like] | None = ...,
    hessp: Callable[..., _Like] | None = ...,
    bounds: Sequence[tuple[float | None, float | None]] | None = ...,
    constraints: tuple[()] = ...,
    tol: float | None = ...,
    callback: Callable[..., Any] | None = ...,
    options: dict[str, Any] | None = ...,
) -> OptimizeResult: ...

class LbfgsInvHessProduct:
    sk: ndarray
    yk: ndarray
    rho: ndarray
    n_corrs: int
    ndim: int
    shape: tuple[int, int]
    dtype: _dtype
    def __init__(self, sk: _Like, yk: _Like) -> None: ...
    def matvec(self, x: _Like) -> ndarray: ...
    def matmat(self, x: _Like) -> ndarray: ...
    def dot(self, x: _Like) -> ndarray: ...
    def __matmul__(self, x: _Like) -> ndarray: ...
    def todense(self) -> ndarray: ...

def root(
    fun: Callable[..., Any],
    x0: _Like,
    args: tuple = ...,
    method: str = ...,
    jac: Callable[..., _Like] | bool | None = ...,
    tol: float | None = ...,
    callback: None = ...,
    options: dict[str, Any] | None = ...,
) -> OptimizeResult: ...

type _FSolve = tuple[ndarray, dict[str, Any], int, str]

@overload
def fsolve(
    func: Callable[..., _Like],
    x0: _Like,
    args: tuple = ...,
    fprime: Callable[..., _Like] | None = ...,
    full_output: Literal[False] = ...,
    col_deriv: bool = ...,
    xtol: float = ...,
    maxfev: int = ...,
    band: tuple[int, int] | None = ...,
    epsfcn: float | None = ...,
    factor: float = ...,
    diag: _Like = ...,
) -> ndarray: ...
@overload
def fsolve(
    func: Callable[..., _Like],
    x0: _Like,
    args: tuple = ...,
    fprime: Callable[..., _Like] | None = ...,
    *,
    full_output: Literal[True],
    col_deriv: bool = ...,
    xtol: float = ...,
    maxfev: int = ...,
    band: tuple[int, int] | None = ...,
    epsfcn: float | None = ...,
    factor: float = ...,
    diag: _Like = ...,
) -> _FSolve: ...
@overload
def fsolve(
    func: Callable[..., _Like],
    x0: _Like,
    args: tuple,
    fprime: Callable[..., _Like] | None,
    full_output: Literal[True],
    col_deriv: bool = ...,
    xtol: float = ...,
    maxfev: int = ...,
    band: tuple[int, int] | None = ...,
    epsfcn: float | None = ...,
    factor: float = ...,
    diag: _Like = ...,
) -> _FSolve: ...

type _FullLeastSq = tuple[ndarray, ndarray | None, dict[str, Any], str, int]

@overload
def leastsq(
    func: Callable[..., _Like],
    x0: _Like,
    args: tuple = ...,
    Dfun: Callable[..., _Like] | None = ...,
    full_output: Literal[False] = ...,
    col_deriv: bool = ...,
    ftol: float = ...,
    xtol: float = ...,
    gtol: float = ...,
    maxfev: int = ...,
    epsfcn: float | None = ...,
    factor: float = ...,
    diag: _Like = ...,
) -> tuple[ndarray, int]: ...
@overload
def leastsq(
    func: Callable[..., _Like],
    x0: _Like,
    args: tuple = ...,
    Dfun: Callable[..., _Like] | None = ...,
    *,
    full_output: Literal[True],
    col_deriv: bool = ...,
    ftol: float = ...,
    xtol: float = ...,
    gtol: float = ...,
    maxfev: int = ...,
    epsfcn: float | None = ...,
    factor: float = ...,
    diag: _Like = ...,
) -> _FullLeastSq: ...
@overload
def leastsq(
    func: Callable[..., _Like],
    x0: _Like,
    args: tuple,
    Dfun: Callable[..., _Like] | None,
    full_output: Literal[True],
    col_deriv: bool = ...,
    ftol: float = ...,
    xtol: float = ...,
    gtol: float = ...,
    maxfev: int = ...,
    epsfcn: float | None = ...,
    factor: float = ...,
    diag: _Like = ...,
) -> _FullLeastSq: ...
