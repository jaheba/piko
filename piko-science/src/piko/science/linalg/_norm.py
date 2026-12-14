"""Vector and matrix norms and structural predicates."""

import math
from itertools import batched, repeat

from piko.np._array import _axes, _result, _view
from piko.science.linalg._matrix import _real_dtype, checked, matrix
from piko.science.linalg._svd import svdvals


def _vector(data, order):
    if order in (None, 2):
        return math.hypot(*map(abs, data))
    if order == 0:
        return float(sum(map(bool, data)))
    if order == 1:
        return float(sum(map(abs, data)))
    if order == math.inf:
        return float(max(map(abs, data)))
    if order == -math.inf:
        return float(min(map(abs, data)))
    if order in ("fro", "f", "nuc"):
        raise ValueError("Invalid vector norm order")
    if not isinstance(order, (float, int)):
        raise TypeError("Expected a numeric vector norm order")
    if not data:
        return 0.0 if order > 0 else math.inf
    magnitudes = list(map(abs, data))
    scale = max(magnitudes) if order > 0 else min(magnitudes)
    if not scale or not math.isfinite(scale):
        return float(scale)
    return scale * sum((x / scale) ** order for x in magnitudes) ** (1 / order)


def _matrix_norm(data, shape, order, target):
    if order in (None, "fro", "f"):
        return math.hypot(*map(abs, data))
    m, n = shape
    if order in (1, -1):
        reduce = max if order == 1 else min
        return float(reduce(sum(map(abs, data[j::n])) for j in range(n)))
    if order in (math.inf, -math.inf):
        reduce = max if order == math.inf else min
        return float(
            reduce(sum(map(abs, data[i * n : (i + 1) * n])) for i in range(m))
        )
    if order in (2, -2, "nuc"):
        singular = svdvals(
            _view(list(data), shape, target), check_finite=False
        )
        if order == "nuc":
            return float(sum(singular._flat()))
        if not singular.size:
            raise ValueError("Expected a nonempty matrix")
        return float(singular[0 if order == 2 else -1])
    raise ValueError("Invalid matrix norm order")


def norm(a, ord=None, axis=None, keepdims=False, check_finite=True):
    """Compute Euclidean, general vector or induced matrix norms along axes."""
    a = checked(a, check_finite)
    axes = tuple(range(a.ndim)) if axis is None else _axes(axis, a.ndim)
    if len(axes) not in (1, 2) and (axis is not None or ord is not None):
        raise ValueError("Expected one vector axis or two matrix axes")
    other = tuple(i for i in range(a.ndim) if i not in axes)
    ordered = a.transpose(other + axes)
    shape = tuple(a.shape[i] for i in axes)
    size = math.prod(shape)
    outer = tuple(a.shape[i] for i in other)
    groups = (
        batched(ordered._flat(), size, strict=True)
        if size
        else repeat((), math.prod(outer))
    )
    if len(axes) == 2:
        values = [_matrix_norm(group, shape, ord, a.dtype) for group in groups]
    else:
        values = [_vector(group, ord) for group in groups]
    if keepdims:
        outer = tuple(1 if i in axes else n for i, n in enumerate(a.shape))
    return _result(values, outer, _real_dtype(a.dtype))


def _symmetry(a, atol, rtol, hermitian):
    a = matrix(a, False)
    data = a.tolist()
    approximate = atol is not None or rtol is not None
    diagonal = approximate or (hermitian and a.dtype.kind == "c")
    for i, row in enumerate(data):
        for j in range(i + diagonal):
            x, y = row[j], data[j][i]
            if hermitian:
                y = y.conjugate()
            if x == y:
                continue
            if not approximate or not (
                math.isfinite(abs(x)) and math.isfinite(abs(y))
            ):
                return False
            if abs(x - y) > (atol or 0.0) + (rtol or 0.0) * min(
                abs(x), abs(y)
            ):
                return False
    return True


def issymmetric(a, atol=None, rtol=None):
    """Check that a square matrix equals its transpose within tolerance."""
    return _symmetry(a, atol, rtol, False)


def ishermitian(a, atol=None, rtol=None):
    """Check that a square matrix equals its conjugate transpose."""
    return _symmetry(a, atol, rtol, True)
