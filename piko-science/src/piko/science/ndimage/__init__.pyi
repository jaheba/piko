from collections.abc import Sequence
from typing import Literal, overload

from piko.np import _Like, ndarray

__all__ = [
    "affine_transform",
    "binary_closing",
    "binary_dilation",
    "binary_erosion",
    "binary_fill_holes",
    "binary_hit_or_miss",
    "binary_opening",
    "binary_propagation",
    "center_of_mass",
    "convolve",
    "convolve1d",
    "correlate",
    "correlate1d",
    "distance_transform_edt",
    "extrema",
    "find_objects",
    "gaussian_filter",
    "gaussian_filter1d",
    "gaussian_gradient_magnitude",
    "gaussian_laplace",
    "generate_binary_structure",
    "iterate_structure",
    "label",
    "laplace",
    "map_coordinates",
    "maximum",
    "maximum_filter",
    "maximum_filter1d",
    "maximum_position",
    "mean",
    "median",
    "median_filter",
    "minimum",
    "minimum_filter",
    "minimum_filter1d",
    "minimum_position",
    "percentile_filter",
    "prewitt",
    "rank_filter",
    "rotate",
    "shift",
    "sobel",
    "spline_filter",
    "spline_filter1d",
    "standard_deviation",
    "sum_labels",
    "uniform_filter",
    "uniform_filter1d",
    "value_indices",
    "variance",
    "zoom",
]

type _Out = ndarray | str | type | None
type _Axes = int | Sequence[int] | None
type _Int = int | Sequence[int]
type _Mode = str | Sequence[str]
type _Sigma = float | Sequence[float]

def convolve1d(
    input: _Like,
    weights: _Like,
    axis: int = ...,
    output: _Out = ...,
    mode: str = ...,
    cval: complex = ...,
    origin: int = ...,
) -> ndarray: ...
def correlate1d(
    input: _Like,
    weights: _Like,
    axis: int = ...,
    output: _Out = ...,
    mode: str = ...,
    cval: complex = ...,
    origin: int = ...,
) -> ndarray: ...
def maximum_filter1d(
    input: _Like,
    size: int,
    axis: int = ...,
    output: _Out = ...,
    mode: str = ...,
    cval: complex = ...,
    origin: int = ...,
) -> ndarray: ...
def minimum_filter1d(
    input: _Like,
    size: int,
    axis: int = ...,
    output: _Out = ...,
    mode: str = ...,
    cval: complex = ...,
    origin: int = ...,
) -> ndarray: ...
def uniform_filter1d(
    input: _Like,
    size: int,
    axis: int = ...,
    output: _Out = ...,
    mode: str = ...,
    cval: complex = ...,
    origin: int = ...,
) -> ndarray: ...
def maximum_filter(
    input: _Like,
    size: _Int | None = ...,
    footprint: _Like | None = ...,
    output: _Out = ...,
    mode: _Mode = ...,
    cval: complex = ...,
    origin: _Int = ...,
    *,
    axes: _Axes = ...,
) -> ndarray: ...
def minimum_filter(
    input: _Like,
    size: _Int | None = ...,
    footprint: _Like | None = ...,
    output: _Out = ...,
    mode: _Mode = ...,
    cval: complex = ...,
    origin: _Int = ...,
    *,
    axes: _Axes = ...,
) -> ndarray: ...
def uniform_filter(
    input: _Like,
    size: _Int = ...,
    output: _Out = ...,
    mode: _Mode = ...,
    cval: complex = ...,
    origin: _Int = ...,
    *,
    axes: _Axes = ...,
) -> ndarray: ...
def gaussian_filter1d(
    input: _Like,
    sigma: float,
    axis: int = ...,
    order: int = ...,
    output: _Out = ...,
    mode: str = ...,
    cval: complex = ...,
    truncate: float = ...,
    *,
    radius: int | None = ...,
) -> ndarray: ...
def gaussian_filter(
    input: _Like,
    sigma: _Sigma,
    order: _Int = ...,
    output: _Out = ...,
    mode: _Mode = ...,
    cval: complex = ...,
    truncate: float = ...,
    *,
    radius: _Int | None = ...,
    axes: _Axes = ...,
) -> ndarray: ...
def convolve(
    input: _Like,
    weights: _Like,
    output: _Out = ...,
    mode: str = ...,
    cval: complex = ...,
    origin: _Int = ...,
    *,
    axes: _Axes = ...,
) -> ndarray: ...
def correlate(
    input: _Like,
    weights: _Like,
    output: _Out = ...,
    mode: str = ...,
    cval: complex = ...,
    origin: _Int = ...,
    *,
    axes: _Axes = ...,
) -> ndarray: ...
def median_filter(
    input: _Like,
    size: _Int | None = ...,
    footprint: _Like | None = ...,
    output: _Out = ...,
    mode: str = ...,
    cval: float = ...,
    origin: _Int = ...,
    *,
    axes: _Axes = ...,
) -> ndarray: ...
def rank_filter(
    input: _Like,
    rank: int,
    size: _Int | None = ...,
    footprint: _Like | None = ...,
    output: _Out = ...,
    mode: str = ...,
    cval: float = ...,
    origin: _Int = ...,
    *,
    axes: _Axes = ...,
) -> ndarray: ...
def percentile_filter(
    input: _Like,
    percentile: float,
    size: _Int | None = ...,
    footprint: _Like | None = ...,
    output: _Out = ...,
    mode: str = ...,
    cval: float = ...,
    origin: _Int = ...,
    *,
    axes: _Axes = ...,
) -> ndarray: ...
def sobel(
    input: _Like,
    axis: int = ...,
    output: _Out = ...,
    mode: _Mode = ...,
    cval: complex = ...,
) -> ndarray: ...
def prewitt(
    input: _Like,
    axis: int = ...,
    output: _Out = ...,
    mode: _Mode = ...,
    cval: complex = ...,
) -> ndarray: ...
def laplace(
    input: _Like,
    output: _Out = ...,
    mode: _Mode = ...,
    cval: complex = ...,
    *,
    axes: _Axes = ...,
) -> ndarray: ...
def gaussian_laplace(
    input: _Like,
    sigma: _Sigma,
    output: _Out = ...,
    mode: _Mode = ...,
    cval: complex = ...,
    *,
    axes: _Axes = ...,
    **kwargs: object,
) -> ndarray: ...
def gaussian_gradient_magnitude(
    input: _Like,
    sigma: _Sigma,
    output: _Out = ...,
    mode: _Mode = ...,
    cval: complex = ...,
    *,
    axes: _Axes = ...,
    **kwargs: object,
) -> ndarray: ...
@overload
def distance_transform_edt(
    input: _Like,
    sampling: _Sigma | None = ...,
    return_distances: Literal[True] = ...,
    return_indices: Literal[False] = ...,
    distances: None = ...,
    indices: None = ...,
) -> ndarray: ...
@overload
def distance_transform_edt(
    input: _Like,
    sampling: _Sigma | None = ...,
    return_distances: Literal[True] = ...,
    *,
    return_indices: Literal[True],
    distances: None = ...,
    indices: None = ...,
) -> tuple[ndarray, ndarray]: ...
@overload
def distance_transform_edt(
    input: _Like,
    sampling: _Sigma | None = ...,
    return_distances: bool = ...,
    return_indices: bool = ...,
    distances: ndarray | None = ...,
    indices: ndarray | None = ...,
) -> ndarray | tuple[ndarray, ndarray] | None: ...
def generate_binary_structure(rank: int, connectivity: int) -> ndarray: ...
@overload
def label(
    input: _Like,
    structure: _Like | None = ...,
    output: str | type | None = ...,
) -> tuple[ndarray, int]: ...
@overload
def label(input: _Like, structure: _Like | None, output: ndarray) -> int: ...
@overload
def label(
    input: _Like, structure: _Like | None = ..., *, output: ndarray
) -> int: ...
def find_objects(
    input: _Like, max_label: int = ...
) -> list[tuple[slice, ...] | None]: ...
def value_indices(
    arr: _Like, *, ignore_value: int | None = ...
) -> dict[int, tuple[ndarray, ...]]: ...
def binary_dilation(
    input: _Like,
    structure: _Like | None = ...,
    iterations: int = ...,
    mask: _Like | None = ...,
    output: ndarray | None = ...,
    border_value: int = ...,
    origin: _Int = ...,
    brute_force: bool = ...,
    *,
    axes: _Axes = ...,
) -> ndarray: ...
def binary_erosion(
    input: _Like,
    structure: _Like | None = ...,
    iterations: int = ...,
    mask: _Like | None = ...,
    output: ndarray | None = ...,
    border_value: int = ...,
    origin: _Int = ...,
    brute_force: bool = ...,
    *,
    axes: _Axes = ...,
) -> ndarray: ...
def binary_opening(
    input: _Like,
    structure: _Like | None = ...,
    iterations: int = ...,
    output: ndarray | None = ...,
    origin: _Int = ...,
    mask: _Like | None = ...,
    border_value: int = ...,
    brute_force: bool = ...,
    *,
    axes: _Axes = ...,
) -> ndarray: ...
def binary_closing(
    input: _Like,
    structure: _Like | None = ...,
    iterations: int = ...,
    output: ndarray | None = ...,
    origin: _Int = ...,
    mask: _Like | None = ...,
    border_value: int = ...,
    brute_force: bool = ...,
    *,
    axes: _Axes = ...,
) -> ndarray: ...
def binary_propagation(
    input: _Like,
    structure: _Like | None = ...,
    mask: _Like | None = ...,
    output: ndarray | None = ...,
    border_value: int = ...,
    origin: _Int = ...,
    *,
    axes: _Axes = ...,
) -> ndarray: ...
def binary_fill_holes(
    input: _Like,
    structure: _Like | None = ...,
    output: ndarray | None = ...,
    origin: _Int = ...,
    *,
    axes: _Axes = ...,
) -> ndarray | None: ...
def binary_hit_or_miss(
    input: _Like,
    structure1: _Like | None = ...,
    structure2: _Like | None = ...,
    output: ndarray | None = ...,
    origin1: _Int = ...,
    origin2: _Int | None = ...,
    *,
    axes: _Axes = ...,
) -> ndarray | None: ...
def iterate_structure(
    structure: _Like, iterations: int, origin: _Int | None = ...
) -> ndarray | tuple[ndarray, list[int]]: ...

type _Region = int | Sequence[int] | ndarray | None
type _Position = tuple[int, ...]
type _Centroid = tuple[float, ...]

def sum_labels(
    input: _Like, labels: _Like | None = ..., index: _Region = ...
) -> float | ndarray: ...
def mean(
    input: _Like, labels: _Like | None = ..., index: _Region = ...
) -> float | ndarray: ...
def median(
    input: _Like, labels: _Like | None = ..., index: _Region = ...
) -> float | ndarray: ...
def variance(
    input: _Like, labels: _Like | None = ..., index: _Region = ...
) -> float | ndarray: ...
def standard_deviation(
    input: _Like, labels: _Like | None = ..., index: _Region = ...
) -> float | ndarray: ...
def center_of_mass(
    input: _Like, labels: _Like | None = ..., index: _Region = ...
) -> _Centroid | list[_Centroid]: ...
def extrema(
    input: _Like, labels: _Like | None = ..., index: _Region = ...
) -> (
    tuple[float, float, _Position, _Position]
    | tuple[ndarray, ndarray, list[_Position], list[_Position]]
): ...
def minimum(
    input: _Like, labels: _Like | None = ..., index: _Region = ...
) -> float | ndarray: ...
def maximum(
    input: _Like, labels: _Like | None = ..., index: _Region = ...
) -> float | ndarray: ...
def minimum_position(
    input: _Like, labels: _Like | None = ..., index: _Region = ...
) -> _Position | list[_Position]: ...
def maximum_position(
    input: _Like, labels: _Like | None = ..., index: _Region = ...
) -> _Position | list[_Position]: ...
def spline_filter(
    input: _Like, order: int = ..., output: _Out = ..., mode: str = ...
) -> ndarray: ...
def spline_filter1d(
    input: _Like,
    order: int = ...,
    axis: int = ...,
    output: _Out = ...,
    mode: str = ...,
) -> ndarray: ...
def shift(
    input: _Like,
    shift: _Sigma,
    output: _Out = ...,
    order: int = ...,
    mode: str = ...,
    cval: complex = ...,
    prefilter: bool = ...,
) -> ndarray: ...
def zoom(
    input: _Like,
    zoom: _Sigma,
    output: _Out = ...,
    order: int = ...,
    mode: str = ...,
    cval: complex = ...,
    prefilter: bool = ...,
    *,
    grid_mode: bool = ...,
) -> ndarray: ...
def map_coordinates(
    input: _Like,
    coordinates: _Like,
    output: _Out = ...,
    order: int = ...,
    mode: str = ...,
    cval: complex = ...,
    prefilter: bool = ...,
) -> ndarray: ...
def affine_transform(
    input: _Like,
    matrix: _Like,
    offset: _Sigma = ...,
    output_shape: Sequence[int] | None = ...,
    output: _Out = ...,
    order: int = ...,
    mode: str = ...,
    cval: complex = ...,
    prefilter: bool = ...,
) -> ndarray: ...
def rotate(
    input: _Like,
    angle: float,
    axes: Sequence[int] = ...,
    reshape: bool = ...,
    output: _Out = ...,
    order: int = ...,
    mode: str = ...,
    cval: complex = ...,
    prefilter: bool = ...,
) -> ndarray: ...
