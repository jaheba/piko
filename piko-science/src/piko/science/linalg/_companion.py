"""Companion matrices and related sparse patterns in dense storage."""

import math
import operator
from itertools import batched

from piko.np._array import _broadcast_shape, _result
from piko.np._dtype import _promote
from piko.science._axis import Vectors, numeric_array


def companion_rows(values, fiedler=False):
    """Build private rows for the monic polynomial in descending powers."""
    if not values[0]:
        raise ValueError("The first coefficient must be nonzero")
    n = len(values) - 1
    data = [[0.0] * n for _ in range(n)]
    if not n:
        return data
    coeffs = [-v / values[0] for v in values[1:]]
    if not fiedler:
        data[0] = coeffs
        for i in range(1, n):
            data[i][i - 1] = 1.0
        return data
    for i in range(0, n, 2):
        data[i][max(i - 1, 0)] = coeffs[i]
        if i + 1 < n:
            data[i][i + 1] = coeffs[i + 1]
            data[i + 1][max(0, i - 1)] = 1.0
        if i + 2 < n:
            data[i][i + 2] = 1.0
    return data


def _companion(a, fiedler):
    a = numeric_array(a)
    if not a.ndim or a.shape[-1] < (1 if fiedler else 2):
        raise ValueError(
            "Expected polynomial coefficients in descending order"
        )
    n = a.shape[-1] - 1
    target = a.dtype if a.dtype.kind in "fc" or not n else "float64"
    values = (
        v
        for coeffs in batched(a._flat(), n + 1)
        for row in companion_rows(coeffs, fiedler)
        for v in row
    )
    return _result(values, a.shape[:-1] + (n, n), target)


def companion(a):
    """Build a companion matrix with normalized coefficients in row zero."""
    return _companion(a, False)


def fiedler_companion(a):
    """Build a pentadiagonal companion with alternating coefficient rows."""
    return _companion(a, True)


def leslie(f, s):
    """Construct a population projection with fertility and survival vectors."""
    f, s = numeric_array(f), numeric_array(s)
    if (
        not f.ndim
        or not s.ndim
        or f.shape[-1] < 2
        or f.shape[-1] != s.shape[-1] + 1
    ):
        raise ValueError(
            "Expected one fewer survival rate than fertility rates"
        )
    n = f.shape[-1]
    batch = _broadcast_shape(
        numeric_array(f[..., 0]), numeric_array(s[..., 0])
    )
    birth = f._broadcast(batch + (n,))
    survival = s._broadcast(batch + (n - 1,))
    data = []
    for _ in range(math.prod(batch)):
        data.extend(next(birth) for _ in range(n))
        for i in range(n - 1):
            row = [0] * n
            row[i] = next(survival)
            data.extend(row)
    return _result(data, batch + (n, n), _promote(f.dtype, s.dtype))


def convolution_matrix(a, n, mode="full"):
    """Build the matrix for one-dimensional convolution with n inputs."""
    n = operator.index(n)
    vectors = Vectors.along(numeric_array(a), -1)
    m = vectors.length
    if n <= 0 or not m:
        raise ValueError("Convolution requires two positive lengths")
    if mode == "full":
        count = m + n - 1
    elif mode == "valid":
        count = abs(m - n) + 1
    elif mode == "same":
        count = max(m, n)
    else:
        raise ValueError("Expected full, valid or same")
    start = (m + n - 1 - count) // 2
    data = []
    for row in vectors:
        padded = [0] * (n - 1) + list(reversed(row)) + [0] * (n - 1)
        for i in range(start, start + count):
            end = m + 2 * n - 2 - i
            data.extend(padded[end - n : end])
    return _result(data, vectors.outer + (count, n), vectors.dtype)
