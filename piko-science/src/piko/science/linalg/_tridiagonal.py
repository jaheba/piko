"""Symmetric tridiagonal eigenproblems by shifted QL and Sturm bisection."""

import math
import operator
import sys

from piko.np._array import _result
from piko.science.linalg._matrix import (
    LinAlgError,
    _rotate,
    array,
    checked,
    dtype,
)
from piko.science.linalg._qr import _reflector, orthogonal_columns

_EPS = sys.float_info.epsilon


def _reduce(data, vectors):
    # A symmetric rank-two update applies each reflector on both sides.
    # Work in rows of the trailing square, retaining packed Householder
    # vectors only when the orthogonal basis will be needed later.
    n = len(data)
    packed, scales = [None], [0.0]
    off = []
    for j in range(1, n):
        col = [row[j - 1] for row in data]
        tau = _reflector(col, j)
        off.append(col[j].real)
        if vectors:
            packed.append(col)
            scales.append(tau)
        if not tau:
            continue
        v = [1.0, *col[j + 1 :]]
        trailing = data[j:]
        w = [tau * math.sumprod(row[j:], v) for row in trailing]
        # P = I - tau v v.H. Expand P.H A P as A - v w.H - w v.H,
        # with w corrected by half the real quadratic term.
        complex_reflector = isinstance(tau, complex)
        vh = [x.conjugate() for x in v] if complex_reflector else v
        projection = 0.5 * (tau.conjugate() * math.sumprod(vh, w)).real
        w = [a - projection * b for a, b in zip(w, v, strict=True)]
        wh = [x.conjugate() for x in w] if complex_reflector else w
        for row, u, z in zip(trailing, v, w, strict=True):
            row[j:] = [
                x - (u * b + z * a)
                for x, a, b in zip(row[j:], vh, wh, strict=True)
            ]
    diag = [row[i].real for i, row in enumerate(data)]
    basis = orthogonal_columns(packed, scales, n, n) if vectors else None
    return diag, off, basis


def _ql(d, e, basis):
    # Implicit QL with a Wilkinson shift from the leading two-by-two
    # block. Chase one bulge from the far end back towards the shift.
    n = len(d)
    e.append(0.0)
    for left in range(n - 1):
        for _ in range(80):
            end = left
            while end < n - 1:
                if abs(e[end]) <= _EPS * math.sqrt(abs(d[end])) * math.sqrt(
                    abs(d[end + 1])
                ):
                    e[end] = 0.0
                    break
                end += 1
            if end == left:
                break
            delta = (d[left + 1] - d[left]) / 2
            edge = e[left]
            divisor = delta + math.copysign(math.hypot(delta, edge), delta)
            g = (d[end] - d[left]) + edge * (edge / divisor)
            c = s = 1.0
            correction = 0.0
            for i in range(end - 1, left - 1, -1):
                f, b = s * e[i], c * e[i]
                length = math.hypot(f, g)
                e[i + 1] = length
                if not length:
                    d[i + 1] -= correction
                    e[end] = 0.0
                    break
                s, c = f / length, g / length
                value = d[i + 1] - correction
                r = (d[i] - value) * s + 2 * c * b
                correction = s * r
                d[i + 1] = value + correction
                g = c * r - b
                if basis is not None:
                    _rotate(basis[i], basis[i + 1], c, s)
            else:
                d[left] -= correction
                e[left] = g
                e[end] = 0.0
        else:
            raise LinAlgError("Symmetric QL iteration failed to converge")
    order = sorted(range(n), key=d.__getitem__)
    values = [d[i] for i in order]
    columns = [basis[i] for i in order] if basis is not None else None
    return values, columns


def symmetric(data, vectors):
    """Reduce a Hermitian matrix to tridiagonal form before QL."""
    # A diagonal matrix needs neither scaling nor reflectors. Avoid
    # scaling tiny isolated entries to zero alongside enormous ones.
    if all(not any(row[:i]) for i, row in enumerate(data)):
        order = sorted(range(len(data)), key=lambda i: data[i][i].real)
        values = [data[i][i].real for i in order]
        if not vectors:
            return values, None
        return values, [
            [float(i == j) for j in range(len(data))] for i in order
        ]
    maximum = max(max(map(abs, row)) for row in data)
    scale = (
        maximum if maximum and (maximum > 1e140 or maximum < 1e-140) else 1.0
    )
    if scale != 1:
        data = [[v / scale for v in row] for row in data]
    values, columns = _ql(*_reduce(data, vectors))
    if scale != 1:
        values = [x * scale for x in values]
    return values, columns


def _count(diag, squares, x):
    # The number of nonpositive pivots of T - xI (Sturm sequence)
    # equals the number of eigenvalues at or below x. Zero pivots are
    # approached from below to include the right endpoint.
    tiny = sys.float_info.min
    pivot = diag[0] - x
    if abs(pivot) < tiny:
        pivot = -tiny
    size = int(pivot < 0)
    for i, square in enumerate(squares, 1):
        pivot = diag[i] - x - square / pivot
        if abs(pivot) < tiny:
            pivot = -tiny
        size += pivot < 0
    return size


def _bisect(diag, squares, indices, tolerance):
    # Scaled entries are at most one, so every eigenvalue lies in
    # [-3,3]. Share each Sturm count between all requested indices
    # until their brackets separate.
    first, last = indices.start, indices.stop
    stack = [(-3.0, 3.0, first, last)]
    values = []
    while stack:
        lo, hi, a, b = stack.pop()
        mid = (lo + hi) / 2
        if hi - lo <= max(tolerance, 4 * _EPS * max(abs(mid), _EPS)):
            values.extend([mid] * (b - a))
            continue
        count = _count(diag, squares, mid)
        if count < b:
            stack.append((mid, hi, max(count, a), b))
        if count > a:
            stack.append((lo, mid, a, min(count, b)))
    return values


def _inverse_iteration(d, e, values):
    # A few selected columns should not require an n by n basis. Solve
    # shifted systems with pivoting and reorthogonalize clustered modes.
    from random import Random

    from piko.science.linalg._banded import _tridiagonal

    rng = Random(0)
    columns = []
    for index, value in enumerate(values):
        start = index
        while start and value - values[start - 1] < 0.125:
            start -= 1
        x = [rng.uniform(-1, 1) for _ in d]
        for step in range(8):
            shift = value + (-1 if step % 2 else 1) * (step + 1) * _EPS
            main = [v - shift for v in d]
            try:
                _tridiagonal(([0.0, *e], main, e), [x])
            except LinAlgError:
                x = [rng.uniform(-1, 1) for _ in d]
                continue
            for _ in range(2):
                for other in columns[start:]:
                    dot = math.sumprod(other, x)
                    x = [v - dot * w for v, w in zip(x, other, strict=True)]
            length = math.hypot(*x)
            if not length or not math.isfinite(length):
                x = [rng.uniform(-1, 1) for _ in d]
                continue
            x = [v / length for v in x]
            residual = [(v - value) * w for v, w in zip(d, x, strict=True)]
            for j, f in enumerate(e):
                residual[j] += f * x[j + 1]
                residual[j + 1] += f * x[j]
            if math.hypot(*residual) <= 32 * _EPS:
                break
        else:
            raise LinAlgError(
                "Tridiagonal inverse iteration failed to converge"
            )
        columns.append(x)
    return columns


def _selection(mode, bounds, d, squares, scale):
    if mode == "a":
        return slice(0, len(d))
    if mode not in ("v", "i"):
        raise ValueError("Expected select='a', 'v' or 'i'")
    if bounds is None:
        raise ValueError("Expected a selection range")
    if mode == "i":
        try:
            lo, hi = map(operator.index, bounds)
        except TypeError as exc:
            raise ValueError("Expected integer indices") from exc
        if not 0 <= lo <= hi < len(d):
            raise ValueError("Invalid eigenvalue indices")
        return slice(lo, hi + 1)
    lo, hi = map(float, bounds)
    if not lo < hi:
        raise ValueError("Expected increasing eigenvalue bounds")
    return slice(
        _count(d, squares, lo / scale), _count(d, squares, hi / scale)
    )


def eigh_tridiagonal(
    d,
    e,
    eigvals_only=False,
    select="a",
    select_range=None,
    check_finite=True,
    tol=0.0,
    lapack_driver="auto",
):
    """Return eigenvalues and optional eigenvectors of a real symmetric tridiagonal matrix."""
    if lapack_driver != "auto":
        raise NotImplementedError("Explicit LAPACK drivers are unsupported")
    a, b = checked(d, check_finite), checked(e, check_finite)
    n = a.size
    if a.ndim != 1 or b.ndim != 1 or n != b.size + 1:
        raise ValueError("Expected vectors of lengths n and n-1")
    if a.dtype.kind == "c" or b.dtype.kind == "c":
        raise TypeError("Expected real diagonals")
    target = dtype(a, b)
    diag = list(map(float, a._flat()))
    off = list(map(float, b._flat()))
    scale = max(max(map(abs, diag)), max(map(abs, off), default=0)) or 1.0
    if not any(off):
        scale = 1.0
    diag = [v / scale for v in diag]
    off = [v / scale for v in off]
    squares = [v * v for v in off]
    selection = _selection(select, select_range, diag, squares, scale)
    count = selection.stop - selection.start
    vectors = None
    if not any(off):
        order = sorted(range(n), key=diag.__getitem__)[selection]
        values = [diag[i] for i in order]
        if not eigvals_only:
            vectors = [[float(i == j) for j in range(n)] for i in order]
    elif not count:
        values, vectors = [], []
    elif select != "a" and (count * 12 <= n or (tol > 0 and eigvals_only)):
        tolerance = max(0.0, tol / scale) if eigvals_only else 0.0
        values = _bisect(diag, squares, selection, tolerance)
        if not eigvals_only:
            vectors = _inverse_iteration(diag, off, values)
    else:
        basis = None
        if not eigvals_only:
            basis = [[0.0] * n for _ in range(n)]
            for i, col in enumerate(basis):
                col[i] = 1.0
        values, vectors = _ql(diag, off, basis)
        values = values[selection]
        if vectors is not None:
            vectors = vectors[selection]
    result = _result((v * scale for v in values), (count,), target)
    if eigvals_only:
        return result
    return result, array(zip(*vectors), (n, count), target)


def eigvalsh_tridiagonal(
    d,
    e,
    select="a",
    select_range=None,
    check_finite=True,
    tol=0.0,
    lapack_driver="auto",
):
    """Return selected eigenvalues of a real symmetric tridiagonal matrix."""
    return eigh_tridiagonal(
        d, e, True, select, select_range, check_finite, tol, lapack_driver
    )
