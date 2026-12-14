"""Givens rotations for QR updates, row edits and column edits."""

import math
import operator

from piko.np._dtype import _promote
from piko.science.linalg._matrix import (
    LinAlgError,
    _eps,
    array,
    checked,
    dtype,
    matrix,
    rows,
    transpose,
)
from piko.science.linalg._qr import _norm


def _rotate(a, b, c, s, start=0):
    # Apply [[conj(c),conj(s)],[-s,c]] to two rows.
    cc, ss = c.conjugate(), s.conjugate()
    for i in range(start, len(a)):
        x, y = a[i], b[i]
        a[i] = cc * x + ss * y
        b[i] = c * y - s * x


def _eliminate(qt, r, i, j, column):
    a, b = r[i][column], r[j][column]
    if b:
        length = math.hypot(abs(a), abs(b))
        c, s = a / length, b / length
        _rotate(qt[i], qt[j], c, s)
        _rotate(r[i], r[j], c, s, column + 1)
        r[i][column] = length
        r[j][column] = 0.0


def _compress(qt, r, z):
    # Rotate z to a multiple of the first unit vector. Applying the same
    # rotations to R introduces at most one nonzero subdiagonal.
    for j in range(len(z) - 1, 0, -1):
        a, b = z[j - 1], z[j]
        if b:
            length = math.hypot(abs(a), abs(b))
            c, s = a / length, b / length
            _rotate(qt[j - 1], qt[j], c, s)
            _rotate(r[j - 1], r[j], c, s, j - 1)
            z[j - 1] = length


def rank_one(qt, r, z, v):
    """Update Q R by u v^H given mutable Q^H, R, z=Q^H u and v."""
    _compress(qt, r, z)
    for i, x in enumerate(v):
        r[0][i] += z[0] * x.conjugate()
    for j in range(min(len(r) - 1, len(v))):
        _eliminate(qt, r, j, j + 1, j)


def _project(qt, x):
    # Twice-repeated projection preserves orthogonality when the new
    # column lies close to the span of an economic basis.
    coeff = [0.0] * len(qt)
    vector = x.copy()
    for _ in range(2):
        for j, row in enumerate(qt):
            value = math.sumprod(row, vector)
            coeff[j] += value
            for i, v in enumerate(row):
                vector[i] -= value * v.conjugate()
    return coeff, vector


class _Factors:
    def __init__(self, Q, R, check):
        q = matrix(Q, check, square=False)
        r = matrix(R, check, square=False)
        m, k = q.shape
        self.n = r.shape[1]
        if (
            not m
            or not self.n
            or r.shape[0] != k
            or k not in (m, min(m, self.n))
        ):
            raise ValueError("Expected full or economic QR factors")
        self.target = dtype(q, r)
        self.qt = transpose(rows(q), True)
        self.r = rows(r)
        self.m = m
        self.economic = k < m

    def result(self):
        k = len(self.qt)
        return array(
            transpose(self.qt, True), (self.m, k), self.target
        ), array(self.r, (k, self.n), self.target)

    def coordinates(self, x, *, threshold=None, complete=False):
        if len(self.qt) == self.m:
            return [math.sumprod(row, x) for row in self.qt]
        z, residual = _project(self.qt, x)
        length = _norm(residual)
        norm = _norm(x)
        if threshold is not None and (
            not length or length <= threshold * (norm + _norm(z))
        ):
            raise LinAlgError(
                "Inserted column is dependent on the current basis"
            )
        if length <= _eps(self.target) * norm:
            if not complete:
                return z
            # A row deletion can remove a basis vector entirely. Supply
            # an unused direction so a rank-deficient R still has a full
            # complement of orthonormal columns after dropping that row.
            pivot = min(
                range(self.m),
                key=lambda i: sum(abs(row[i]) ** 2 for row in self.qt),
            )
            unit = [0.0] * self.m
            unit[pivot] = 1.0
            _, residual = _project(self.qt, unit)
            length = _norm(residual)
            z.append(0.0)
        else:
            z.append(length)
        self.qt.append([v.conjugate() / length for v in residual])
        self.r.append([0.0] * self.n)
        return z

    def insert_row(self, row, k):
        for vector in self.qt:
            vector.insert(k, 0.0)
        self.m += 1
        unit = [0.0] * self.m
        unit[k] = 1.0
        self.qt.append(unit)
        self.r.append(row)
        last = len(self.r) - 1
        for j in range(min(last, self.n)):
            _eliminate(self.qt, self.r, j, last, j)
        if self.economic:
            self.qt.pop()
            self.r.pop()

    def insert_column(self, col, k, tolerance):
        z = self.coordinates(col, threshold=tolerance)
        for row, v in zip(self.r, z):
            row.insert(k, v)
        for j in range(len(z) - 1, k, -1):
            _eliminate(self.qt, self.r, j - 1, j, k)
        self.n += 1

    def delete_row(self, k):
        unit = [0.0] * self.m
        unit[k] = 1.0
        z = self.coordinates(unit, complete=True)
        _compress(self.qt, self.r, z)
        self.qt.pop(0)
        self.r.pop(0)
        for row in self.qt:
            row.pop(k)
        self.m -= 1

    def delete_column(self, k):
        for row in self.r:
            row.pop(k)
        self.n -= 1
        for j in range(k, min(len(self.r) - 1, self.n)):
            _eliminate(self.qt, self.r, j, j + 1, j)
        if self.economic:
            self.qt.pop()
            self.r.pop()


def _vectors(factors, value, length, check, *, by_row=False):
    a = checked(value, check)
    factors.target = _promote(factors.target, a.dtype)
    if a.ndim == 1 and a.size == length:
        return [list(a._flat())], 1
    if a.ndim == 2:
        if not by_row:
            a = a.T
        if a.shape[1] == length and a.size:
            return rows(a), 2
    raise ValueError("Incompatible QR update dimensions")


def qr_update(Q, R, u, v, overwrite_qruv=False, check_finite=True):
    """Return QR factors for Q R + u v^H without forming the updated matrix."""
    factors = _Factors(Q, R, check_finite)
    left, lrank = _vectors(factors, u, factors.m, check_finite)
    right, rrank = _vectors(factors, v, factors.n, check_finite)
    if (
        lrank != rrank
        or len(left) != len(right)
        or len(left) > min(factors.m, factors.n)
    ):
        raise ValueError("Incompatible update ranks")
    qt, r = factors.qt, factors.r
    for x, y in zip(left, right):
        width = len(qt)
        z = factors.coordinates(x)
        rank_one(qt, r, z, y)
        if len(qt) > width:
            qt.pop()
            r.pop()
    return factors.result()


def _position(factors, which, k, count):
    if which not in ("row", "col"):
        raise ValueError("Expected 'row' or 'col'")
    k = operator.index(k)
    n = factors.m if which == "row" else factors.n
    if k < 0:
        k += n
    if not 0 <= k <= n - count:
        raise ValueError("Index outside QR factors")
    return k


def qr_insert(
    Q, R, u, k, which="row", rcond=None, overwrite_qru=False, check_finite=True
):
    """Insert rows or columns into a matrix in factored form."""
    factors = _Factors(Q, R, check_finite)
    k = _position(factors, which, k, 0)
    by_row = which == "row"
    values, _ = _vectors(
        factors,
        u,
        factors.n if by_row else factors.m,
        check_finite,
        by_row=by_row,
    )
    if rcond is not None and (not factors.economic or by_row):
        raise ValueError("rcond applies only to economic column insertion")
    tol = _eps(factors.target) if rcond is None else float(rcond)
    if not tol >= 0:
        raise ValueError("Expected nonnegative rcond")
    for pos, vector in enumerate(values, k):
        if by_row:
            factors.insert_row(vector, pos)
        else:
            factors.insert_column(vector, pos, tol)
    return factors.result()


def qr_delete(
    Q, R, k, p=1, which="row", overwrite_qr=False, check_finite=True
):
    """Remove p consecutive rows or columns from a matrix in factored form."""
    factors = _Factors(Q, R, check_finite)
    p = operator.index(p)
    if p < 1:
        raise ValueError("Expected a positive deletion count")
    k = _position(factors, which, k, p)
    for _ in range(p):
        if which == "row":
            factors.delete_row(k)
        else:
            factors.delete_column(k)
    return factors.result()
