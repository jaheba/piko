from typing import Literal

from piko.np import _Like, ndarray
from piko.np.random import Generator

__all__ = ["ClusterError", "kmeans", "kmeans2", "vq", "whiten"]

class ClusterError(Exception): ...

type _Seed = Generator | int | None

def whiten(obs: _Like, check_finite: bool | None = ...) -> ndarray: ...
def vq(
    obs: _Like, code_book: _Like, check_finite: bool = ...
) -> tuple[ndarray, ndarray]: ...
def kmeans(
    obs: _Like,
    k_or_guess: _Like,
    iter: int = ...,
    thresh: float = ...,
    check_finite: bool = ...,
    *,
    rng: _Seed = ...,
    seed: _Seed = ...,
) -> tuple[ndarray, float]: ...
def kmeans2(
    data: _Like,
    k: _Like,
    iter: int = ...,
    thresh: float = ...,
    minit: Literal["random", "points", "++", "matrix"] = ...,
    missing: Literal["warn", "raise"] = ...,
    check_finite: bool = ...,
    *,
    rng: _Seed = ...,
    seed: _Seed = ...,
) -> tuple[ndarray, ndarray]: ...
