"""Graph Laplacians with explicit and matrix-free output."""

import math
import warnings

from piko.np._array import _result, _view
from piko.science._axis import numeric_array, real_array
from piko.science.sparse._arrays import _make, issparse
from piko.science.sparse._graph import _check
from piko.science.sparse._operator import LinearOperator
from piko.science.sparse._storage import numeric_dtype


def _edges(a):
    if issparse(a):
        coo = a.tocoo()
        yield from zip(coo.row._flat(), coo.col._flat(), coo.data._flat())
    else:
        n = a.shape[0]
        for k, value in enumerate(a._flat()):
            if value:
                yield k // n, k % n, value


def _degree(a, outgoing, symmetric):
    n = a.shape[0]
    degree = [0] * n
    loops = [0] * n
    for i, j, v in _edges(a):
        if i == j:
            loops[i] += v
        elif symmetric:
            degree[i] += v
            degree[j] += v
        else:
            degree[i if outgoing else j] += v
    return degree, loops


def _scale(degree):
    if any(v < 0 for v in degree):
        warnings.warn(
            "Negative degree in normalized graph", RuntimeWarning, stacklevel=3
        )
    return [math.sqrt(v or 1.0) if v >= 0 else math.nan for v in degree]


def _operator(a, degree, loops, scale, symmetric, dtype, form):
    n = len(degree)
    # A matrix product includes self-loops. Cancel them in the diagonal
    # coefficient while keeping them out of the normalization factors.
    factor = 2 if symmetric else 1
    diag = _result(
        (d + factor * v for d, v in zip(degree, loops)), (n,), dtype
    )
    weights = _result(scale, (n,), dtype) if scale is not None else None

    def apply(x, transpose=False):
        x = numeric_array(x)
        if x.ndim not in (1, 2) or x.shape[0] != n:
            raise ValueError("Incompatible graph operand")
        shape = (n, 1) if x.ndim == 2 else (n,)
        if weights is not None:
            denom = weights.reshape(shape)
            x = x / denom
        y = diag.reshape(shape) * x
        if symmetric:
            y = y - (a @ x) - (a.T @ x)
        elif transpose:
            y = y - a.T @ x
        else:
            y = y - a @ x
        return y / denom if weights is not None else y

    if form == "function":
        return apply

    def adjoint(x):
        return apply(x, True)

    return LinearOperator(a.shape, apply, adjoint, apply, dtype, adjoint)


def _explicit(a, degree, scale, symmetric, dtype):
    n = len(degree)
    diag = degree if scale is None else [int(v != 0) for v in degree]
    if issparse(a):
        if symmetric:
            a = a + a.T
        coo = a.tocoo()
        rows, cols, data = [], [], []
        for i, j, v in _edges(coo):
            if i != j:
                rows.append(i)
                cols.append(j)
                data.append(-v if scale is None else -v / scale[i] / scale[j])
        rows.extend(range(n))
        cols.extend(range(n))
        data.extend(diag)
        size = (len(data),)
        coords = (
            _view(rows, size, coo.row.dtype),
            _view(cols, size, coo.col.dtype),
        )
        return _make("coo", a.shape, _result(data, size, dtype), coords)
    if symmetric:
        a = a + a.T
    result = []
    for k, v in enumerate(a._flat()):
        i, j = divmod(k, n)
        if i == j:
            result.append(diag[i])
        else:
            result.append(-v if scale is None else -v / scale[i] / scale[j])
    return _result(result, a.shape, dtype)


def laplacian(
    csgraph,
    normed=False,
    return_diag=False,
    use_out_degree=False,
    *,
    copy=True,
    form="array",
    dtype=None,
    symmetrized=False,
):
    """Build a graph Laplacian, a product function or a linear operator."""
    if form not in ("array", "function", "lo"):
        raise ValueError("Expected array, function or lo")
    a = csgraph if issparse(csgraph) else real_array(csgraph)
    _check(a)
    if dtype is None:
        dtype = float if normed and a.dtype.kind in "biu" else a.dtype
    dtype = numeric_dtype(dtype)
    degree, loops = _degree(a, use_out_degree, symmetrized)
    scale = _scale(degree) if normed else None
    if form == "array":
        result = _explicit(a, degree, scale, symmetrized, dtype)
    else:
        result = _operator(a, degree, loops, scale, symmetrized, dtype, form)
    if return_diag:
        return result, _result(
            degree if scale is None else scale, (len(degree),), dtype
        )
    return result
