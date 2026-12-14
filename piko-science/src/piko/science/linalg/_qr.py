"""Householder QR decomposition with optional column pivoting."""

import cmath
import math

from piko.np._array import _result
from piko.science.linalg._matrix import array, dtype, matrix, rows


def _norm(values):
    if values and isinstance(values[0], complex):
        return math.hypot(*map(abs, values))
    return math.hypot(*values)


def _reflector(column, i):
    # Store H=I-tau*v*v.H below the diagonal with implicit v[0]=1.
    # Choose the sign of the new diagonal opposite the real part of x[0].
    first = column[i]
    tail = column[i + 1 :]
    length = _norm(tail)
    if not length and not first.imag:
        return 0.0
    beta = -math.copysign(math.hypot(abs(first), length), first.real)
    tau = 1 - first / beta
    column[i] = beta
    # Scaling by beta first avoids overflow in first-beta.
    column[i + 1 :] = [-(x / beta) / tau for x in tail]
    return tau


def _apply(cols, column, i, tau):
    if not tau:
        return
    vector = column[i + 1 :]
    adjoint = (
        [v.conjugate() for v in vector] if isinstance(tau, complex) else vector
    )
    indices = range(i + 1, len(column))
    for col in cols:
        factor = tau * (col[i] + math.sumprod(adjoint, col[i + 1 :]))
        if not cmath.isfinite(factor):
            # A reflection preserves the norm, but the update can be
            # twice as large as the input. Retry in binary-scaled units.
            tail = [v * 0.25 for v in col[i + 1 :]]
            head = col[i] * 0.25
            factor = tau * (head + math.sumprod(adjoint, tail))
            col[i] = (head - factor) * 4
            for j, v in zip(indices, tail):
                col[j] = (v - column[j] * factor) * 4
            continue
        col[i] -= factor
        for j in indices:
            col[j] -= column[j] * factor


def factor_columns(cols, m, pivoting):
    """Factor private columns, returning reflector scales and permutation."""
    n = len(cols)
    permutation = list(range(n))
    scales = []
    for i in range(min(m, n)):
        if pivoting:
            pivot = max(range(i, n), key=lambda j: _norm(cols[j][i:]))
            cols[i], cols[pivot] = cols[pivot], cols[i]
            permutation[i], permutation[pivot] = (
                permutation[pivot],
                permutation[i],
            )
        tau = _reflector(cols[i], i)
        scales.append(tau)
        _apply(cols[i + 1 :], cols[i], i, tau.conjugate())
    return scales, permutation


def orthogonal_columns(cols, scales, m, width):
    """Recover only the requested columns of Q in reverse reflector order."""
    result = [[0.0] * m for _ in range(width)]
    for i, col in enumerate(result):
        col[i] = 1.0
    for i in reversed(range(len(scales))):
        _apply(result[i:], cols[i], i, scales[i])
    return result


def qr(
    a,
    overwrite_a=False,
    lwork=None,
    mode="full",
    pivoting=False,
    check_finite=True,
):
    """Compute full, economic, triangular-only or packed QR factors."""
    if mode not in ("full", "r", "economic", "raw"):
        raise ValueError("Invalid QR mode")
    if lwork not in (None, -1):
        raise NotImplementedError("Explicit workspace sizes are unsupported")
    a = matrix(a, check_finite, square=False)
    m, n = a.shape
    k = min(m, n)
    width = k if mode in ("economic", "raw") else m
    target = dtype(a)
    cols = rows(a.T)
    scales, permutation = factor_columns(cols, m, pivoting)
    r = array(
        (
            [0.0] * min(i, n) + [cols[j][i] for j in range(i, n)]
            for i in range(width)
        ),
        (width, n),
        target,
    )
    if mode == "r":
        result = (r,)
    elif mode == "raw":
        packed = array(zip(*cols), (m, n), target)
        result = ((packed, _result(scales, (k,), target)), r)
    else:
        basis = orthogonal_columns(cols, scales, m, width)
        result = (array(zip(*basis), (m, width), target), r)
    if pivoting:
        return (*result, _result(permutation, (n,), "int32"))
    return result
