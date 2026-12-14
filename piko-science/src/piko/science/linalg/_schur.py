"""Hessenberg reduction and implicit QR iteration for the Schur form."""

import cmath
import math
import sys

from piko.science.linalg._matrix import (
    LinAlgError,
    array,
    dtype,
    matrix,
    rows,
    transpose,
)
from piko.science.linalg._qr import _apply, _reflector, orthogonal_columns
from piko.science.linalg._qr_update import _rotate


def complex_dtype(target):
    return "complex64" if target in ("float32", "complex64") else "complex128"


def _hessenberg(a, vectors):
    # Apply each Householder reflector on the left and its adjoint on
    # the right. Save the packed vectors only if Q was requested.
    n = len(a)
    reflectors = [None]
    taus = [0.0]
    for j in range(1, n):
        column = [row[j - 1] for row in a]
        tau = _reflector(column, j)
        if vectors:
            reflectors.append(column)
            taus.append(tau)
        if not tau:
            continue
        a[j][j - 1] = column[j]
        for i in range(j + 1, n):
            a[i][j - 1] = 0.0
        # Apply to the trailing square. The right transformation must
        # include rows above the trailing square as well.
        tail = [list(col) for col in zip(*(row[j:] for row in a))]
        _apply(tail, column, j, tau.conjugate())
        for i, row in enumerate(zip(*tail)):
            a[i][j:] = row
        adjoint = (
            [x.conjugate() for x in column]
            if isinstance(tau, complex)
            else column
        )
        _apply(a, adjoint, j, tau)
    if not vectors or not n:
        return []
    qt = orthogonal_columns(reflectors, taus, n, n)
    if any(isinstance(t, complex) for t in taus):
        qt = [[v.conjugate() for v in row] for row in qt]
    return qt


def hessenberg(a, calc_q=False, overwrite_a=False, check_finite=True):
    """Reduce a square matrix to upper Hessenberg form by unitary similarity."""
    a = matrix(a, check_finite)
    target = dtype(a)
    h = rows(a)
    if 0 < len(h) < 3:
        if not calc_q:
            return a.copy()
        q = [[float(i == j) for j in range(len(h))] for i in range(len(h))]
        return a.copy(), array(q, a.shape, "float64")
    qh = _hessenberg(h, calc_q)
    result = array(h, a.shape, target)
    if not calc_q:
        return result
    return result, array(transpose(qh, True), a.shape, target)


def _similarity(h, qh, k, c, s, start, end):
    # G = [[c,-conj(s)],[s,conj(c)]]. Accumulate Q.H so a left
    # rotation touches two contiguous rows of the accumulator.
    _rotate(h[k], h[k + 1], c, s, start)
    if qh:
        _rotate(qh[k], qh[k + 1], c, s)
    cc, ss = c.conjugate(), s.conjugate()
    for i in range(end):
        row = h[i]
        x, y = row[k], row[k + 1]
        row[k] = c * x + s * y
        row[k + 1] = cc * y - ss * x


def _givens(h, qh, k, x, y, start, last):
    if not y:
        return x
    length = math.hypot(abs(x), abs(y))
    _similarity(h, qh, k, x / length, y / length, start, min(last + 1, k + 3))
    return length


def _split(h, k):
    # Ahues and Tisseur, LAPACK Working Note 122. The second comparison
    # protects strongly nonnormal blocks with a large superdiagonal.
    x = abs(h[k][k - 1])
    if not x:
        return True
    a, b = h[k - 1][k - 1], h[k][k]
    eps = sys.float_info.epsilon
    if x > eps * (abs(a) + abs(b)):
        return False
    top = abs(h[k - 1][k])
    scale = max(abs(b), abs(a - b))
    return min(x, top) * max(x, top) <= eps * min(abs(b), abs(a - b)) * scale


def _block(h, k):
    return h[k][k], h[k][k + 1], h[k + 1][k], h[k + 1][k + 1]


def _roots(a, b, c, d):
    # Choose the sign of the discriminant that avoids cancellation,
    # then recover the smaller correction from the product.
    delta = (a - d) / 2
    cross = math.sqrt(abs(b)) * math.sqrt(abs(c))
    scale = max(abs(delta), cross)
    if not scale:
        return a, d
    product = (b / scale) * (c / scale)
    square = (delta / scale) ** 2 + product
    root = (
        math.sqrt(square)
        if not isinstance(square, complex) and square >= 0
        else cmath.sqrt(square)
    )
    root *= scale
    if (delta.conjugate() * root).real < 0:
        root = -root
    divisor = delta + root
    if not divisor:
        return a, d
    change = (product * (scale / divisor)) * scale
    return a + change, d - change


def _finish_pair(h, qh, k, real):
    a, b, c, d = _block(h, k)
    first, second = _roots(a, b, c, d)
    if real and first.imag:
        # Standard real Schur blocks have equal diagonal entries.
        angle = math.atan2(d - a, b + c) / 2
        _similarity(h, qh, k, math.cos(angle), math.sin(angle), k, k + 2)
        h[k][k] = h[k + 1][k + 1] = (a + d) / 2
        return
    if first.imag < 0 and second.imag > 0:
        first, second = second, first
    x, y = max(
        ((first - d, c), (b, first - a)),
        key=lambda pair: max(abs(pair[0]), abs(pair[1])),
    )
    length = math.hypot(abs(x), abs(y))
    if length:
        _similarity(h, qh, k, x / length, y / length, k, k + 2)
    h[k + 1][k] = 0.0


def _single(h, qh, lo, hi, shift):
    x, y = h[lo][lo] - shift, h[lo + 1][lo]
    for k in range(lo, hi):
        if k != lo:
            x, y = h[k][k - 1], h[k + 1][k - 1]
        length = _givens(h, qh, k, x, y, k, hi)
        if k != lo:
            h[k][k - 1], h[k + 1][k - 1] = length, 0.0


def _reflect_three(h, qh, k, x, y, z, hi):
    # A single real three-row reflector replaces two separate rotations
    # and touches the basis and matrix columns only once per step.
    if not (y or z):
        return x
    beta = -math.copysign(math.hypot(x, y, z), x)
    u, v = y / (x - beta), z / (x - beta)
    tau = 1 - x / beta
    for data, start, end in (
        (h, k, len(h) if qh else hi + 1),
        (qh, 0, len(qh)),
    ):
        if not data:
            continue
        a, b, c = data[k], data[k + 1], data[k + 2]
        for j in range(start, end):
            f = tau * (a[j] + u * b[j] + v * c[j])
            a[j] -= f
            b[j] -= u * f
            c[j] -= v * f
    for i in range(min(hi + 1, k + 4)):
        row = h[i]
        f = tau * (row[k] + u * row[k + 1] + v * row[k + 2])
        row[k] -= f
        row[k + 1] -= u * f
        row[k + 2] -= v * f
    return beta


def _double(h, qh, lo, hi):
    # Start with (H² - trace H + det I)e_lo for the trailing pair of
    # shifts. Chase the three-entry column with short reflectors.
    a, b, c, d = _block(h, lo)
    u, v, w, t = _block(h, hi - 1)
    x = (a - u) * (a - t) + b * c - v * w
    y = c * ((a - u) + (d - t))
    z = c * h[lo + 2][lo + 1]
    for k in range(lo, hi):
        if k != lo:
            x, y = h[k][k - 1], h[k + 1][k - 1]
            if k + 1 < hi:
                z = h[k + 2][k - 1]
        if k + 1 < hi:
            length = _reflect_three(h, qh, k, x, y, z, hi)
        else:
            length = _givens(h, qh, k, x, y, k, hi)
        if k != lo:
            h[k][k - 1], h[k + 1][k - 1] = length, 0.0
            if k + 1 < hi:
                h[k + 2][k - 1] = 0.0


def _iterate(h, qh, real):
    hi = len(h) - 1
    iterations = 0
    while hi > 0:
        lo = hi
        while lo and not _split(h, lo):
            lo -= 1
        if lo:
            h[lo][lo - 1] = 0.0
        if hi - lo < 2:
            if hi != lo:
                _finish_pair(h, qh, lo, real)
            hi = lo - 1
            iterations = 0
            continue
        iterations += 1
        if iterations > 120:
            raise LinAlgError("Schur iteration failed to converge")
        if iterations % 12 == 0:
            # Break symmetric cycles, e.g. for permutation matrices.
            offset = abs(h[hi][hi - 1]) + abs(h[hi - 1][hi - 2])
            shift = h[hi][hi] + (0.75 if iterations % 24 else -0.5) * offset
        else:
            _, shift = _roots(*_block(h, hi - 1))
        if real and shift.imag:
            _double(h, qh, lo, hi)
        else:
            _single(h, qh, lo, hi, shift)


def _complex_form(h, qh):
    k = 0
    while k + 1 < len(h):
        if h[k + 1][k]:
            _finish_pair(h, qh, k, False)
            k += 1
        k += 1


def factor(data, vectors=True):
    """Return Schur form and optionally the adjoint basis in private rows."""
    n = len(data)
    if not n:
        return [], []
    real = not isinstance(data[0][0], complex)
    maximum = max(max(map(abs, row)) for row in data)
    # Keep quadratic shift products away from overflow and underflow.
    scale = (
        maximum if maximum and (maximum > 1e120 or maximum < 1e-120) else 1.0
    )
    if scale != 1:
        data = [[x / scale for x in row] for row in data]
    qh = _hessenberg(data, vectors)
    _iterate(data, qh, real)
    if scale != 1:
        data = [[x * scale for x in row] for row in data]
    return data, qh


def triangular(data, vectors=True):
    h, qh = factor(data, vectors)
    _complex_form(h, qh)
    return h, qh


def schur(
    a,
    output="real",
    lwork=None,
    overwrite_a=False,
    sort=None,
    check_finite=True,
):
    """Compute real quasi-triangular or complex triangular Schur factors."""
    if output not in ("real", "complex", "r", "c"):
        raise ValueError("Expected real or complex Schur output")
    if lwork not in (None, -1) or sort is not None:
        raise NotImplementedError(
            "Explicit workspace sizes and sorting are unsupported"
        )
    a = matrix(a, check_finite)
    target = dtype(a)
    if output in ("complex", "c"):
        h, qh = triangular(rows(a))
        target = complex_dtype(target)
    else:
        h, qh = factor(rows(a))
    return array(h, a.shape, target), array(
        transpose(qh, True), a.shape, target
    )


def rsf2csf(T, Z, check_finite=True):
    """Convert a real Schur factorization to complex triangular form."""
    t, z = matrix(T, check_finite), matrix(Z, check_finite)
    if t.shape != z.shape:
        raise ValueError("Schur factors must have matching shapes")
    h, qh = rows(t), transpose(rows(z), True)
    _complex_form(h, qh)
    target = complex_dtype(dtype(t, z))
    return array(h, t.shape, target), array(
        transpose(qh, True), z.shape, target
    )
