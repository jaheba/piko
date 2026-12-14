"""Principal matrix square root by triangular Schur recurrence."""

import cmath
import math
import warnings
from itertools import batched

from piko.science.linalg._matrix import (
    LinAlgError,
    LinAlgWarning,
    array,
    checked,
    dtype,
    multiply,
    transpose,
)
from piko.science.linalg._schur import complex_dtype, triangular


def _root(data, real):
    t, qh = triangular(data)
    n = len(t)
    negative = False
    singular = False
    # From S²=T, solve one upper triangular column at a time. Keep
    # the current column contiguous for the inner products.
    for j in range(n):
        diag = t[j][j]
        if not diag:
            singular = True
        if not diag.imag and diag.real < 0:
            negative = True
        root = (
            math.sqrt(diag)
            if not isinstance(diag, complex) and diag >= 0
            else cmath.sqrt(diag)
        )
        column = [0.0] * j + [root]
        t[j][j] = root
        for i in reversed(range(j)):
            rhs = t[i][j] - math.sumprod(t[i][i + 1 : j], column[i + 1 : j])
            pivot = t[i][i] + root
            if not pivot and rhs:
                raise LinAlgError("No triangular principal square root")
            column[i] = t[i][j] = rhs / pivot if pivot else 0.0
    if singular:
        warnings.warn(
            "Matrix is singular. The square root may be inaccurate.",
            LinAlgWarning,
            stacklevel=3,
        )
    result = multiply(multiply(transpose(qh, True), t), qh)
    if real and not negative:
        return [[x.real for x in row] for row in result], False
    return result, True


def sqrtm(A):
    """Compute a principal matrix square root on the last two axes."""
    a = checked(A, True)
    if a.ndim < 2 or a.shape[-2] != a.shape[-1]:
        raise ValueError("Expected square matrices on the last two axes")
    n = a.shape[-1]
    target = dtype(a)
    if not a.size:
        return a.astype(target)
    data = a._flat()
    if a.dtype.kind not in "fc":
        data = map(float, data)
    result = []
    for block in batched(batched(data, n), n):
        values, complex_output = _root(
            list(map(list, block)), a.dtype.kind != "c"
        )
        if complex_output:
            target = complex_dtype(target)
        result.extend(values)
    return array(result, a.shape, target)
