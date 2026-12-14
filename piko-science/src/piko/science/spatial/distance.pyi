from collections.abc import Callable
from typing import Any, Literal

from piko.np import _Like, ndarray
from piko.np.random import Generator

__all__ = [
    "braycurtis",
    "canberra",
    "cdist",
    "chebyshev",
    "cityblock",
    "correlation",
    "cosine",
    "dice",
    "directed_hausdorff",
    "euclidean",
    "hamming",
    "is_valid_dm",
    "is_valid_y",
    "jaccard",
    "jensenshannon",
    "mahalanobis",
    "minkowski",
    "num_obs_dm",
    "num_obs_y",
    "pdist",
    "rogerstanimoto",
    "russellrao",
    "seuclidean",
    "sokalsneath",
    "sqeuclidean",
    "squareform",
    "yule",
]

type _Metric = str | Callable[..., float]

def pdist(
    X: _Like,
    metric: _Metric = ...,
    *,
    out: ndarray | None = ...,
    **kwargs: Any,
) -> ndarray: ...
def cdist(
    XA: _Like,
    XB: _Like,
    metric: _Metric = ...,
    *,
    out: ndarray | None = ...,
    **kwargs: Any,
) -> ndarray: ...
def squareform(
    X: _Like,
    force: Literal["no", "tomatrix", "tovector"] = ...,
    checks: bool = ...,
) -> ndarray: ...
def correlation(
    u: _Like, v: _Like, w: _Like | None = ..., centered: bool = ...
) -> float: ...
def minkowski(
    u: _Like, v: _Like, p: float = ..., w: _Like | None = ...
) -> float: ...
def euclidean(u: _Like, v: _Like, w: _Like | None = ...) -> float: ...
def sqeuclidean(u: _Like, v: _Like, w: _Like | None = ...) -> float: ...
def cosine(u: _Like, v: _Like, w: _Like | None = ...) -> float: ...
def braycurtis(u: _Like, v: _Like, w: _Like | None = ...) -> float: ...
def hamming(u: _Like, v: _Like, w: _Like | None = ...) -> float: ...
def jaccard(u: _Like, v: _Like, w: _Like | None = ...) -> float: ...
def chebyshev(u: _Like, v: _Like, w: _Like | None = ...) -> float: ...
def canberra(u: _Like, v: _Like, w: _Like | None = ...) -> float: ...
def cityblock(u: _Like, v: _Like, w: _Like | None = ...) -> float: ...
def dice(u: _Like, v: _Like, w: _Like | None = ...) -> float: ...
def rogerstanimoto(u: _Like, v: _Like, w: _Like | None = ...) -> float: ...
def russellrao(u: _Like, v: _Like, w: _Like | None = ...) -> float: ...
def sokalsneath(u: _Like, v: _Like, w: _Like | None = ...) -> float: ...
def yule(u: _Like, v: _Like, w: _Like | None = ...) -> float: ...
def seuclidean(u: _Like, v: _Like, V: _Like) -> float: ...
def mahalanobis(u: _Like, v: _Like, VI: _Like) -> float: ...
def jensenshannon(
    p: _Like,
    q: _Like,
    base: float | None = ...,
    *,
    axis: int | None = ...,
    keepdims: bool = ...,
) -> float | ndarray: ...
def is_valid_dm(
    D: _Like,
    tol: float = ...,
    throw: bool = ...,
    name: str | None = ...,
    warning: bool = ...,
) -> bool: ...
def is_valid_y(
    y: _Like, warning: bool = ..., throw: bool = ..., name: str | None = ...
) -> bool: ...
def num_obs_dm(d: _Like) -> int: ...
def num_obs_y(Y: _Like) -> int: ...
def directed_hausdorff(
    u: _Like,
    v: _Like,
    rng: int | Generator | None = ...,
    *,
    seed: int | None = ...,
) -> tuple[float, int, int]: ...
