from collections.abc import Callable
from typing import Literal, overload

from piko.np import _Like, ndarray
from piko.science.sparse import csr_array, sparray
from piko.science.sparse.linalg import LinearOperator

from piko import _DType

__all__ = [
    "NegativeCycleError",
    "bellman_ford",
    "breadth_first_order",
    "breadth_first_tree",
    "connected_components",
    "csgraph_from_dense",
    "csgraph_to_dense",
    "depth_first_order",
    "depth_first_tree",
    "dijkstra",
    "floyd_warshall",
    "johnson",
    "laplacian",
    "minimum_spanning_tree",
    "reconstruct_path",
    "reverse_cuthill_mckee",
    "shortest_path",
]

type _Graph = sparray | _Like

def csgraph_from_dense(
    graph: _Like,
    null_value: float | None = 0,
    nan_null: bool = True,
    infinity_null: bool = True,
) -> csr_array: ...
def csgraph_to_dense(csgraph: sparray, null_value: float = 0) -> ndarray: ...
@overload
def connected_components(
    csgraph: _Graph,
    directed: bool = True,
    connection: str = "weak",
    return_labels: Literal[True] = True,
) -> tuple[int, ndarray]: ...
@overload
def connected_components(
    csgraph: _Graph,
    directed: bool = True,
    connection: str = "weak",
    return_labels: bool = True,
) -> int | tuple[int, ndarray]: ...
@overload
def breadth_first_order(
    csgraph: _Graph,
    i_start: int,
    directed: bool = True,
    return_predecessors: Literal[True] = True,
) -> tuple[ndarray, ndarray]: ...
@overload
def breadth_first_order(
    csgraph: _Graph,
    i_start: int,
    directed: bool = True,
    return_predecessors: bool = True,
) -> ndarray | tuple[ndarray, ndarray]: ...
@overload
def depth_first_order(
    csgraph: _Graph,
    i_start: int,
    directed: bool = True,
    return_predecessors: Literal[True] = True,
) -> tuple[ndarray, ndarray]: ...
@overload
def depth_first_order(
    csgraph: _Graph,
    i_start: int,
    directed: bool = True,
    return_predecessors: bool = True,
) -> ndarray | tuple[ndarray, ndarray]: ...
def breadth_first_tree(
    csgraph: _Graph, i_start: int, directed: bool = True
) -> csr_array: ...
def depth_first_tree(
    csgraph: _Graph, i_start: int, directed: bool = True
) -> csr_array: ...
def reconstruct_path(
    csgraph: _Graph, predecessors: _Like, directed: bool = True
) -> csr_array: ...
def minimum_spanning_tree(
    csgraph: _Graph, overwrite: bool = False
) -> csr_array: ...

class NegativeCycleError(Exception): ...

type _Paths = ndarray | tuple[ndarray, ndarray]

@overload
def dijkstra(
    csgraph: _Graph,
    directed: bool = True,
    indices: _Like | None = None,
    return_predecessors: Literal[False] = False,
    unweighted: bool = False,
    limit: float = ...,
    min_only: bool = False,
) -> ndarray: ...
@overload
def dijkstra(
    csgraph: _Graph,
    directed: bool = True,
    indices: _Like | None = None,
    return_predecessors: bool = False,
    unweighted: bool = False,
    limit: float = ...,
    min_only: bool = False,
) -> _Paths | tuple[ndarray, ndarray, ndarray]: ...
@overload
def shortest_path(
    csgraph: _Graph,
    method: str = "auto",
    directed: bool = True,
    return_predecessors: Literal[False] = False,
    unweighted: bool = False,
    overwrite: bool = False,
    indices: _Like | None = None,
) -> ndarray: ...
@overload
def shortest_path(
    csgraph: _Graph,
    method: str = "auto",
    directed: bool = True,
    return_predecessors: bool = False,
    unweighted: bool = False,
    overwrite: bool = False,
    indices: _Like | None = None,
) -> _Paths: ...
@overload
def bellman_ford(
    csgraph: _Graph,
    directed: bool = True,
    indices: _Like | None = None,
    return_predecessors: Literal[False] = False,
    unweighted: bool = False,
) -> ndarray: ...
@overload
def bellman_ford(
    csgraph: _Graph,
    directed: bool = True,
    indices: _Like | None = None,
    return_predecessors: bool = False,
    unweighted: bool = False,
) -> _Paths: ...
@overload
def johnson(
    csgraph: _Graph,
    directed: bool = True,
    indices: _Like | None = None,
    return_predecessors: Literal[False] = False,
    unweighted: bool = False,
) -> ndarray: ...
@overload
def johnson(
    csgraph: _Graph,
    directed: bool = True,
    indices: _Like | None = None,
    return_predecessors: bool = False,
    unweighted: bool = False,
) -> _Paths: ...
@overload
def floyd_warshall(
    csgraph: _Graph,
    directed: bool = True,
    return_predecessors: Literal[False] = False,
    unweighted: bool = False,
    overwrite: bool = False,
) -> ndarray: ...
@overload
def floyd_warshall(
    csgraph: _Graph,
    directed: bool = True,
    return_predecessors: bool = False,
    unweighted: bool = False,
    overwrite: bool = False,
) -> _Paths: ...

type _Laplacian = (
    ndarray | sparray | LinearOperator | Callable[[_Like], ndarray]
)

@overload
def laplacian(
    csgraph: _Graph,
    normed: bool = False,
    return_diag: Literal[False] = False,
    use_out_degree: bool = False,
    *,
    copy: bool = True,
    form: str = "array",
    dtype: _DType | None = None,
    symmetrized: bool = False,
) -> _Laplacian: ...
@overload
def laplacian(
    csgraph: _Graph,
    normed: bool = False,
    return_diag: bool = False,
    use_out_degree: bool = False,
    *,
    copy: bool = True,
    form: str = "array",
    dtype: _DType | None = None,
    symmetrized: bool = False,
) -> _Laplacian | tuple[_Laplacian, ndarray]: ...
def reverse_cuthill_mckee(
    graph: sparray, symmetric_mode: bool = False
) -> ndarray: ...
