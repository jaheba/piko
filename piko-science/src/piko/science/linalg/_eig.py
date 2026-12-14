"""General right and left eigenvectors by triangular substitution."""

import math
import sys

from piko.np._array import _result
from piko.science.linalg._expm import _balance
from piko.science.linalg._lu import _factor, _solve_factor
from piko.science.linalg._matrix import (
    LinAlgError,
    array,
    dtype,
    matrix,
    rows,
    transpose,
)
from piko.science.linalg._schur import complex_dtype, triangular


def _backsolve(t, k, left):
    # For the kth eigenvalue, entries below k vanish for a right
    # eigenvector. The adjoint problem reverses the order of substitution.
    n = len(t)
    lam = t[k][k]
    x = [0.0] * n
    x[k] = 1.0
    tiny = max(sys.float_info.min, sys.float_info.epsilon * abs(lam))
    for j in range(k + 1, n) if left else range(k - 1, -1, -1):
        window = slice(k, j) if left else slice(j + 1, k + 1)
        rhs = math.sumprod(t[j][window], x[window])
        if not rhs:
            continue
        divisor = lam - t[j][j]
        if abs(divisor) < tiny:
            divisor = tiny
        # Scale the already solved portion along with each large step.
        # This also handles long defective Jordan blocks.
        if abs(rhs) > abs(divisor):
            ratio = abs(divisor) / abs(rhs)
            x[window] = [v * ratio for v in x[window]]
            x[j] = (rhs / abs(rhs)) * (abs(divisor) / divisor)
        else:
            x[j] = rhs / divisor
    return x


def _normalize(col, real):
    # Fix an arbitrary phase by making the largest entry real.
    pivot = max(col, key=abs)
    if not pivot:
        raise LinAlgError("Could not normalize eigenvector")
    values = [x / pivot for x in col]
    length = math.hypot(*map(abs, values))
    if real:
        return [v.real / length for v in values]
    return [v / length for v in values]


def _vectors(t, q, shifts, left, second, target):
    n = len(t)
    if left:
        t = transpose(t, True)
    weights = [math.ldexp(1.0, -e if left else e) for e in shifts]
    cols = []
    for k in range(n):
        x = _backsolve(t, k, left)
        window = slice(k, None) if left else slice(None, k + 1)
        active = x[window]
        cols.append(
            [
                math.sumprod(row[window], active) * w
                for row, w in zip(q, weights, strict=True)
            ]
        )
    if left and second is not None:
        _solve_factor(*second, cols, 2)
    real = target.startswith("float")
    return array(zip(*(_normalize(col, real) for col in cols)), (n, n), target)


def eig(
    a,
    b=None,
    left=False,
    right=True,
    overwrite_a=False,
    overwrite_b=False,
    check_finite=True,
    homogeneous_eigvals=False,
):
    """Compute general eigenvalues and optional left and right eigenvectors."""
    a = matrix(a, check_finite)
    n = a.shape[0]
    target = dtype(a)
    data = rows(a)
    second = None
    if b is not None:
        b = matrix(b, check_finite)
        if b.shape != a.shape:
            raise ValueError("Expected matrices of equal shape")
        target = dtype(a, b)
        lu = rows(b)
        pivots, singular = _factor(lu, n)
        if singular is not None:
            raise LinAlgError("General eigenproblems require nonsingular b")
        second = lu, pivots
        cols = transpose(data)
        _solve_factor(lu, pivots, cols, 0)
        data = transpose(cols)
    shifts = _balance(data) if n > 1 else [0] * n
    t, qh = triangular(data, left or right)
    values = [row[i] for i, row in enumerate(t)]
    complex_target = complex_dtype(target)
    if homogeneous_eigvals:
        w = array([values, [1.0] * n], (2, n), complex_target)
    else:
        w = _result(values, (n,), complex_target)
    if not (left or right):
        return w
    if any(v.imag for v in values):
        target = complex_target
    q = transpose(qh, True)
    result = [w]
    if left:
        result.append(_vectors(t, q, shifts, True, second, target))
    if right:
        result.append(_vectors(t, q, shifts, False, second, target))
    return tuple(result)


def eigvals(
    a,
    b=None,
    overwrite_a=False,
    overwrite_b=False,
    check_finite=True,
    homogeneous_eigvals=False,
):
    """Compute general eigenvalues without forming the Schur basis."""
    return eig(
        a,
        b,
        False,
        False,
        overwrite_a,
        overwrite_b,
        check_finite,
        homogeneous_eigvals,
    )
