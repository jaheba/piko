from collections.abc import Callable, Sequence
from typing import Literal, overload

from piko.np import _Like, ndarray
from piko.science.optimize import OptimizeResult

__all__ = [
    "RK23",
    "RK45",
    "IntegrationWarning",
    "cumulative_simpson",
    "cumulative_trapezoid",
    "dblquad",
    "fixed_quad",
    "nquad",
    "quad",
    "quad_vec",
    "romb",
    "simpson",
    "solve_ivp",
    "tplquad",
    "trapezoid",
]
type _Value = float | ndarray

def trapezoid(
    y: _Like, x: _Like | None = ..., dx: float = ..., axis: int = ...
) -> _Value: ...
def simpson(
    y: _Like, x: _Like | None = ..., *, dx: float = ..., axis: int = ...
) -> _Value: ...
def cumulative_trapezoid(
    y: _Like,
    x: _Like | None = ...,
    dx: float = ...,
    axis: int = ...,
    initial: float | None = ...,
) -> ndarray: ...
def cumulative_simpson(
    y: _Like,
    *,
    x: _Like | None = ...,
    dx: float = ...,
    axis: int = ...,
    initial: float | None = ...,
) -> ndarray: ...
def romb(
    y: _Like, dx: float = ..., axis: int = ..., show: Literal[False] = ...
) -> _Value: ...
def fixed_quad(
    func: Callable[..., _Like],
    a: float,
    b: float,
    args: tuple = ...,
    n: int = ...,
) -> tuple[_Value, None]: ...

class IntegrationWarning(UserWarning): ...

type _Details = dict[str, int | ndarray]

@overload
def quad(
    func: Callable[..., float],
    a: float,
    b: float,
    args: tuple = ...,
    full_output: Literal[0, False] = ...,
    epsabs: float = ...,
    epsrel: float = ...,
    limit: int = ...,
    points: _Like | None = ...,
    weight: None = ...,
    wvar: None = ...,
    wopts: None = ...,
    maxp1: int = ...,
    limlst: int = ...,
    complex_func: Literal[False] = ...,
) -> tuple[float, float]: ...
@overload
def quad(
    func: Callable[..., float],
    a: float,
    b: float,
    args: tuple = ...,
    full_output: Literal[1, True] = ...,
    epsabs: float = ...,
    epsrel: float = ...,
    limit: int = ...,
    points: _Like | None = ...,
    weight: None = ...,
    wvar: None = ...,
    wopts: None = ...,
    maxp1: int = ...,
    limlst: int = ...,
    complex_func: Literal[False] = ...,
) -> tuple[float, float, _Details] | tuple[float, float, _Details, str]: ...
@overload
def quad(
    func: Callable[..., complex],
    a: float,
    b: float,
    args: tuple = ...,
    full_output: Literal[0, False] = ...,
    epsabs: float = ...,
    epsrel: float = ...,
    limit: int = ...,
    points: _Like | None = ...,
    weight: None = ...,
    wvar: None = ...,
    wopts: None = ...,
    maxp1: int = ...,
    limlst: int = ...,
    *,
    complex_func: Literal[True],
) -> tuple[complex, complex]: ...
@overload
def quad(
    func: Callable[..., complex],
    a: float,
    b: float,
    args: tuple = ...,
    full_output: Literal[1, True] = ...,
    epsabs: float = ...,
    epsrel: float = ...,
    limit: int = ...,
    points: _Like | None = ...,
    weight: None = ...,
    wvar: None = ...,
    wopts: None = ...,
    maxp1: int = ...,
    limlst: int = ...,
    *,
    complex_func: Literal[True],
) -> tuple[complex, complex, dict[str, tuple]]: ...

type _Curve = float | Callable[[float], float]
type _Surface = float | Callable[[float, float], float]
type _Range = Sequence[float] | Callable[..., Sequence[float]]
type _Options = dict | Sequence[dict | Callable[..., dict]]

def dblquad(
    func: Callable[..., float],
    a: float,
    b: float,
    gfun: _Curve,
    hfun: _Curve,
    args: tuple = ...,
    epsabs: float = ...,
    epsrel: float = ...,
) -> tuple[float, float]: ...
def tplquad(
    func: Callable[..., float],
    a: float,
    b: float,
    gfun: _Curve,
    hfun: _Curve,
    qfun: _Surface,
    rfun: _Surface,
    args: tuple = ...,
    epsabs: float = ...,
    epsrel: float = ...,
) -> tuple[float, float]: ...
@overload
def nquad(
    func: Callable[..., float],
    ranges: Sequence[_Range],
    args: tuple | None = ...,
    opts: _Options | None = ...,
    full_output: Literal[False] = ...,
) -> tuple[float, float]: ...
@overload
def nquad(
    func: Callable[..., float],
    ranges: Sequence[_Range],
    args: tuple | None = ...,
    opts: _Options | None = ...,
    full_output: Literal[True] = ...,
) -> tuple[float, float, dict[str, int]]: ...

class _QuadInfo:
    success: bool
    status: int
    message: str
    neval: int
    intervals: ndarray
    integrals: ndarray
    errors: ndarray

@overload
def quad_vec(
    f: Callable[..., _Like],
    a: float,
    b: float,
    epsabs: float = ...,
    epsrel: float = ...,
    norm: Literal["2", "max"] | Callable[..., float] | None = ...,
    cache_size: float = ...,
    limit: float = ...,
    workers: Literal[1] = ...,
    points: _Like | None = ...,
    quadrature: Literal["gk15", "gk21", "trapezoid"] | None = ...,
    full_output: Literal[False] = ...,
    *,
    args: tuple = ...,
) -> tuple[float | complex | ndarray, float]: ...
@overload
def quad_vec(
    f: Callable[..., _Like],
    a: float,
    b: float,
    epsabs: float = ...,
    epsrel: float = ...,
    norm: Literal["2", "max"] | Callable[..., float] | None = ...,
    cache_size: float = ...,
    limit: float = ...,
    workers: Literal[1] = ...,
    points: _Like | None = ...,
    quadrature: Literal["gk15", "gk21", "trapezoid"] | None = ...,
    full_output: Literal[True] = ...,
    *,
    args: tuple = ...,
) -> tuple[float | complex | ndarray, float, _QuadInfo]: ...

type _Derivative = Callable[..., _Like]
type _Event = Callable[..., float]

class _DenseStep:
    t_old: float
    t: float
    t_min: float
    t_max: float
    def __call__(self, t: _Like) -> ndarray: ...

class _RungeKutta:
    t: float
    t_old: float | None
    y: ndarray
    y_old: ndarray | None
    t_bound: float
    direction: int
    status: Literal["running", "failed", "finished"]
    n: int
    nfev: int
    njev: int
    nlu: int
    f: ndarray
    h_abs: float
    max_step: float
    vectorized: bool
    def __init__(
        self,
        fun: _Derivative,
        t0: float,
        y0: _Like,
        t_bound: float,
        max_step: float = ...,
        rtol: _Like = ...,
        atol: _Like = ...,
        vectorized: bool = ...,
        first_step: float | None = ...,
        **extraneous: object,
    ) -> None: ...
    @property
    def step_size(self) -> float | None: ...
    def step(self) -> str | None: ...
    def dense_output(self) -> _DenseStep: ...

class RK23(_RungeKutta): ...
class RK45(_RungeKutta): ...

class _OdeSolution:
    t_min: float
    t_max: float
    ts: ndarray
    n_segments: int
    def __call__(self, t: _Like) -> ndarray: ...

class _OdeResult(OptimizeResult):
    t: ndarray | list[float]
    y: ndarray | list[float]
    sol: _OdeSolution | None
    t_events: list[ndarray] | None
    y_events: list[ndarray] | None
    nfev: int
    njev: int
    nlu: int
    status: int
    message: str
    success: bool

def solve_ivp(
    fun: _Derivative,
    t_span: tuple[float, float] | list[float],
    y0: _Like,
    method: type[RK23 | RK45] | Literal["RK23", "RK45"] = ...,
    t_eval: _Like = ...,
    dense_output: bool = ...,
    events: _Event | Sequence[_Event] | None = ...,
    vectorized: bool = ...,
    args: tuple | None = ...,
    **options: object,
) -> _OdeResult: ...
