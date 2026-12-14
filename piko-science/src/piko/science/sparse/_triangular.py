"""Structural diagnostics and triangular substitution for sparse matrices."""

import math

from piko.np._array import _axes, _result
from piko.np._dtype import _promote
from piko.science._axis import numeric_array
from piko.science.linalg._matrix import LinAlgError, _real_dtype
from piko.science.linalg._norm import _vector
from piko.science.sparse._arithmetic import _arrays, _canonical
from piko.science.sparse._arrays import issparse


def _gaps(a):
    if not issparse(a):
        raise TypeError("Expected a sparse array")
    if a.format == "dia":
        yield from a.offsets._flat()
    else:
        coo = a.tocoo()
        for i, j in zip(coo.row._flat(), coo.col._flat()):
            yield j - i


def is_sptriangular(A):
    """Report lower and upper triangular structure, counting stored zeros."""
    lower = upper = True
    for gap in _gaps(A):
        if gap > 0:
            lower = False
        elif gap < 0:
            upper = False
        if not (lower or upper):
            break
    return lower, upper


def spbandwidth(A):
    """Return lower and upper bandwidths including explicitly stored zeros."""
    lower = upper = 0
    if not issparse(A):
        raise TypeError("Expected a sparse array")
    if not A.nnz and A.format != "dia":
        raise ValueError("An empty sparsity pattern has no bandwidth")
    for gap in _gaps(A):
        if gap > upper:
            upper = gap
        elif -gap > lower:
            lower = -gap
    return lower, upper


def spsolve_triangular(
    A, b, lower=True, overwrite_A=False, overwrite_b=False, unit_diagonal=False
):
    """Solve a lower or upper triangular system with one or more right-hand sides."""
    if not issparse(A) or A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("Expected a square sparse matrix")
    b = numeric_array(b)
    n = A.shape[0]
    if b.ndim not in (1, 2) or b.shape[0] != n:
        raise ValueError("Incompatible right-hand side")
    cols = 1 if b.ndim == 1 else b.shape[1]
    dtype = A.dtype
    if dtype.kind in "biu" and not unit_diagonal:
        dtype = "float64"
    dtype = _promote(_promote(dtype, b.dtype), "float32")
    idx, ptr, data = _arrays(_canonical(A, "csr"))
    result = list(b._flat())
    order = range(n) if lower else reversed(range(n))
    for i in order:
        start, stop = ptr[i], ptr[i + 1]
        pivot = 1 if unit_diagonal else 0
        base = i * cols
        for p in range(start, stop):
            j = idx[p]
            value = data[p]
            if j == i:
                if not unit_diagonal:
                    pivot = value
            elif value:
                if (j > i) == lower:
                    raise ValueError(
                        "Matrix is not triangular in the requested direction"
                    )
                if cols == 1:
                    result[i] -= value * result[j]
                else:
                    other = j * cols
                    for k in range(cols):
                        result[base + k] -= value * result[other + k]
        if not pivot:
            raise LinAlgError("Singular triangular matrix")
        if not unit_diagonal:
            for k in range(base, base + cols):
                result[k] /= pivot
    return _result(result, b.shape, dtype)


def _induced(a, axis, minimum):
    # A matrix norm is scalar. On a very wide COO matrix avoid allocating
    # a sum for every empty column when reducing to a single extremum.
    size = a.shape[1 - axis]
    if not size:
        raise ValueError("Cannot reduce an empty dimension")
    sums = {}
    for i, v in zip(a.coords[1 - axis]._flat(), a.data._flat()):
        sums[i] = sums.get(i, 0.0) + abs(v)
    if minimum and len(sums) < size:
        return 0.0
    return (min if minimum else max)(sums.values(), default=0.0)


def _vector_norm(data, n, order):
    if order in (math.inf, -math.inf) and len(data) < n:
        data.append(0.0)
    return _vector(data, order)


def norm(x, ord=None, axis=None):
    """Compute sparse vector norms or Frobenius and induced one and infinity norms."""
    if not issparse(x):
        raise TypeError("Expected a sparse array")
    axes = tuple(range(x.ndim)) if axis is None else _axes(axis, x.ndim)
    dtype = _real_dtype(x.dtype)
    if (axis is None and ord in (None, "fro", "f")) or len(axes) == 2:
        a = _canonical(x, "coo")
        if ord in (None, "fro", "f"):
            value = math.hypot(*map(abs, a.data._flat()))
        elif ord in (1, -1, math.inf, -math.inf):
            value = _induced(a, axes[0] if abs(ord) == 1 else axes[1], ord < 0)
        elif ord in (2, -2, "nuc"):
            raise NotImplementedError(
                "Sparse singular value norms are not supported"
            )
        else:
            raise ValueError("Invalid matrix norm order")
        return _result([value], (), dtype)
    if len(axes) != 1:
        raise ValueError("Expected one vector axis or two matrix axes")
    if ord == 0:
        return x.count_nonzero(axes[0])
    axis = axes[0]
    n = x.shape[axis]
    if x.ndim == 1:
        a = _canonical(x, "coo")
        value = _vector_norm(list(a.data._flat()), n, ord)
        shape = (1,) if ord in (None, 1, 2, math.inf, -math.inf) else ()
        return _result([value], shape, dtype)
    a = _canonical(x, "csr" if axis else "csc")
    _, ptr, data = _arrays(a)
    size = x.shape[1 - axis]
    values = (
        _vector_norm(data[ptr[i] : ptr[i + 1]], n, ord) for i in range(size)
    )
    return _result(values, (size,), dtype)
