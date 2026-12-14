from typing import Literal, overload

from piko.np import _Like, ndarray

from . import distance as distance
from . import transform as transform

__all__ = ["KDTree", "distance", "transform"]

class KDTree:
    data: ndarray
    indices: ndarray
    n: int
    m: int
    size: int
    leafsize: int
    boxsize: ndarray | None
    mins: ndarray
    maxes: ndarray
    def __init__(
        self,
        data: _Like,
        leafsize: int = ...,
        compact_nodes: bool = ...,
        copy_data: bool = ...,
        balanced_tree: bool = ...,
        boxsize: _Like | None = ...,
    ) -> None: ...
    def query(
        self,
        x: _Like,
        k: int | list[int] | tuple[int, ...] | ndarray = ...,
        eps: float = ...,
        p: float = ...,
        distance_upper_bound: float = ...,
        workers: int | None = ...,
    ) -> tuple[float, int] | tuple[ndarray, ndarray]: ...
    def query_ball_point(
        self,
        x: _Like,
        r: _Like,
        p: float = ...,
        eps: float = ...,
        workers: int | None = ...,
        return_sorted: bool | None = ...,
        return_length: bool = ...,
    ) -> list[int] | ndarray | int: ...
    def count_neighbors(
        self,
        other: KDTree,
        r: _Like,
        p: float = ...,
        weights: _Like | tuple[_Like | None, _Like | None] | None = ...,
        cumulative: bool = ...,
    ) -> float | int | ndarray: ...
    def query_ball_tree(
        self, other: KDTree, r: float, p: float = ..., eps: float = ...
    ) -> list[list[int]]: ...
    @overload
    def query_pairs(
        self,
        r: float,
        p: float = ...,
        eps: float = ...,
        output_type: Literal["set"] = ...,
    ) -> set[tuple[int, int]]: ...
    @overload
    def query_pairs(
        self,
        r: float,
        p: float = ...,
        eps: float = ...,
        *,
        output_type: Literal["ndarray"],
    ) -> ndarray: ...
    @overload
    def query_pairs(
        self,
        r: float,
        p: float = ...,
        eps: float = ...,
        output_type: str = ...,
    ) -> set[tuple[int, int]] | ndarray: ...
