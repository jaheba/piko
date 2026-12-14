from typing import Literal

from piko.np import _Like, ndarray
from piko.science.sparse import csr_array
from piko.science.spatial import KDTree

__all__ = [
    "Akima1DInterpolator",
    "BSpline",
    "BarycentricInterpolator",
    "CubicHermiteSpline",
    "CubicSpline",
    "NearestNDInterpolator",
    "PPoly",
    "PchipInterpolator",
    "RegularGridInterpolator",
    "barycentric_interpolate",
    "interp1d",
    "interpn",
    "make_interp_spline",
    "make_lsq_spline",
    "make_smoothing_spline",
]
type _Extrapolate = bool | Literal["periodic"] | None
type _Fill = _Like | tuple[_Like, _Like] | Literal["extrapolate"]

class PPoly:
    c: ndarray
    x: ndarray
    axis: int
    extrapolate: bool | Literal["periodic"]
    def __init__(
        self,
        c: _Like,
        x: _Like,
        extrapolate: _Extrapolate = ...,
        axis: int = ...,
    ) -> None: ...
    def __call__(
        self, x: _Like, nu: int = ..., extrapolate: _Extrapolate = ...
    ) -> ndarray: ...
    def derivative(self, nu: int = ...) -> PPoly: ...
    def antiderivative(self, nu: int = ...) -> PPoly: ...
    def integrate(
        self, a: float, b: float, extrapolate: _Extrapolate = ...
    ) -> ndarray: ...

class CubicHermiteSpline(PPoly):
    def __init__(
        self,
        x: _Like,
        y: _Like,
        dydx: _Like,
        axis: int = ...,
        extrapolate: _Extrapolate = ...,
    ) -> None: ...

class PchipInterpolator(CubicHermiteSpline):
    def __init__(
        self,
        x: _Like,
        y: _Like,
        axis: int = ...,
        extrapolate: _Extrapolate = ...,
    ) -> None: ...

class Akima1DInterpolator(CubicHermiteSpline):
    def __init__(
        self,
        x: _Like,
        y: _Like,
        axis: int = ...,
        *,
        method: Literal["akima", "makima"] = ...,
        extrapolate: _Extrapolate = ...,
    ) -> None: ...

type _Boundary = (
    Literal["natural", "clamped", "not-a-knot"] | tuple[Literal[1, 2], _Like]
)

class CubicSpline(CubicHermiteSpline):
    def __init__(
        self,
        x: _Like,
        y: _Like,
        axis: int = ...,
        bc_type: Literal["natural", "clamped", "not-a-knot", "periodic"]
        | tuple[_Boundary, _Boundary] = ...,
        extrapolate: _Extrapolate = ...,
    ) -> None: ...

class interp1d:
    x: ndarray
    y: ndarray
    axis: int
    bounds_error: bool
    fill_value: _Fill
    def __init__(
        self,
        x: _Like,
        y: _Like,
        kind: str | int = ...,
        axis: int = ...,
        copy: bool = ...,
        bounds_error: bool | None = ...,
        fill_value: _Fill = ...,
        assume_sorted: bool = ...,
    ) -> None: ...
    def __call__(self, x: _Like) -> ndarray: ...

class RegularGridInterpolator:
    grid: tuple[ndarray, ...]
    values: ndarray
    method: str
    bounds_error: bool
    fill_value: float | complex | None
    def __init__(
        self,
        points: tuple[_Like, ...] | list[_Like],
        values: _Like,
        method: Literal["linear", "nearest"] = ...,
        bounds_error: bool = ...,
        fill_value: complex | None = ...,
        *,
        solver: None = ...,
        solver_args: None = ...,
    ) -> None: ...
    def __call__(
        self,
        xi: _Like,
        method: Literal["linear", "nearest"] | None = ...,
        *,
        nu: None = ...,
    ) -> ndarray: ...

def interpn(
    points: tuple[_Like, ...] | list[_Like],
    values: _Like,
    xi: _Like,
    method: Literal["linear", "nearest"] = ...,
    bounds_error: bool = ...,
    fill_value: complex | None = ...,
) -> ndarray: ...

class NearestNDInterpolator:
    points: ndarray
    values: ndarray
    tree: KDTree
    scale: ndarray | None
    def __init__(
        self,
        x: _Like,
        y: _Like,
        rescale: bool = ...,
        tree_options: dict[str, object] | None = ...,
    ) -> None: ...
    def __call__(self, *args: _Like, **query_options: object) -> ndarray: ...

class BarycentricInterpolator:
    xi: ndarray
    yi: ndarray | None
    wi: ndarray
    def __init__(
        self,
        xi: _Like,
        yi: _Like | None = ...,
        axis: int = ...,
        *,
        wi: _Like | None = ...,
        rng: int | None = ...,
        random_state: int | None = ...,
    ) -> None: ...
    def set_yi(self, yi: _Like | None, axis: int | None = ...) -> None: ...
    def __call__(self, x: _Like) -> ndarray: ...
    def derivative(self, x: _Like, der: int = ...) -> ndarray: ...
    def derivatives(self, x: _Like, der: int | None = ...) -> ndarray: ...

def barycentric_interpolate(
    xi: _Like,
    yi: _Like,
    x: _Like,
    axis: int = ...,
    *,
    der: int | list[int] | tuple[int, ...] | ndarray = ...,
    rng: int | None = ...,
) -> ndarray: ...

class BSpline:
    t: ndarray
    c: ndarray
    k: int
    axis: int
    extrapolate: bool | Literal["periodic"]
    def __init__(
        self,
        t: _Like,
        c: _Like,
        k: int,
        extrapolate: _Extrapolate = True,
        axis: int = 0,
    ) -> None: ...
    @classmethod
    def construct_fast(
        cls,
        t: ndarray,
        c: ndarray,
        k: int,
        extrapolate: _Extrapolate = True,
        axis: int = 0,
    ) -> BSpline: ...
    @property
    def tck(self) -> tuple[ndarray, ndarray, int]: ...
    @classmethod
    def basis_element(
        cls, t: _Like, extrapolate: _Extrapolate = True
    ) -> BSpline: ...
    @classmethod
    def design_matrix(
        cls, x: _Like, t: _Like, k: int, extrapolate: _Extrapolate = False
    ) -> csr_array: ...
    def __call__(
        self, x: _Like, nu: int = 0, extrapolate: _Extrapolate = None
    ) -> ndarray: ...
    def derivative(self, nu: int = 1) -> BSpline: ...
    def antiderivative(self, nu: int = 1) -> BSpline: ...
    def integrate(
        self, a: float, b: float, extrapolate: _Extrapolate = None
    ) -> ndarray: ...
    def insert_knot(self, x: float, m: int = 1) -> BSpline: ...

def make_interp_spline(
    x: _Like,
    y: _Like,
    k: int = 3,
    t: _Like | None = None,
    bc_type: str | tuple | None = None,
    axis: int = 0,
    check_finite: bool = True,
) -> BSpline: ...
def make_lsq_spline(
    x: _Like,
    y: _Like,
    t: _Like,
    k: int = 3,
    w: _Like | None = None,
    axis: int = 0,
    check_finite: bool = True,
    *,
    method: Literal["qr", "norm-eq"] = "qr",
) -> BSpline: ...
def make_smoothing_spline(
    x: _Like,
    y: _Like,
    w: _Like | None = None,
    lam: float | None = None,
    *,
    axis: int = 0,
) -> BSpline: ...
