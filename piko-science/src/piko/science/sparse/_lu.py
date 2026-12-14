"""Sparse row elimination with threshold partial pivoting."""

import math
import warnings
from heapq import heapify, heappop, heappush

from piko.np._array import _result, _view
from piko.np._dtype import _promote
from piko.science._axis import numeric_array
from piko.science.sparse._arithmetic import _arrays, _canonical
from piko.science.sparse._arrays import _make, csr_array, issparse
from piko.science.sparse._diagonal import eye_array
from piko.science.sparse._ordering import reverse_cuthill_mckee
from piko.science.sparse._storage import index_dtype

from piko import np


class MatrixRankWarning(UserWarning):
    """A sparse solve encountered an exactly singular matrix."""


class _Singular(RuntimeError):
    pass


def _inverse(order):
    result = [0] * len(order)
    for i, j in enumerate(order):
        result[j] = i
    return result


def _order(a, spec):
    if spec not in (None, "NATURAL"):
        raise NotImplementedError(
            "Only automatic and NATURAL ordering are supported"
        )
    n = a.shape[0]
    if spec == "NATURAL" or n < 24:
        return list(range(n))
    # Leave band matrices in their existing ordering. Avoid a symbolic
    # graph pass when row elimination will already have small fronts.
    idx, ptr, _ = _arrays(a)
    if all(
        abs(idx[p] - i) <= 8
        for i in range(n)
        for p in range(ptr[i], ptr[i + 1])
    ):
        return list(range(n))
    return reverse_cuthill_mckee(a).tolist()


def _factor(a, order, threshold):
    n = len(order)
    perm = _inverse(order)
    idx, ptr, values = _arrays(a)
    rows = []
    # Track active row numbers by column. A pivot search visits only the
    # remaining nonzeros, and a row pivot never moves numerical storage.
    active = [set() for _ in range(n)]
    for i in range(n):
        row = {}
        for p in range(ptr[i], ptr[i + 1]):
            if values[p]:
                j = perm[idx[p]]
                row[j] = values[p]
                active[j].add(i)
        rows.append(row)
    upper = [[] for _ in range(n)]
    lower = []
    diagonal = []
    pivots = []
    for k, candidates in enumerate(active):
        if not candidates:
            raise _Singular("Factor is exactly singular")
        preferred = order[k]
        if len(candidates) == 1:
            i = next(iter(candidates))
        else:
            i = max(candidates, key=lambda r: abs(rows[r][k]))
            if preferred in candidates and abs(
                rows[preferred][k]
            ) >= threshold * abs(rows[i][k]):
                i = preferred
        selected = rows[i]
        rows[i] = None
        pivots.append(i)
        pivot = selected.pop(k)
        diagonal.append(pivot)
        candidates.remove(i)
        for j, value in selected.items():
            active[j].remove(i)
            upper[j].append((k, value))
        col = []
        for r in candidates:
            row = rows[r]
            mult = row.pop(k) / pivot
            col.append((r, mult))
            for j, value in selected.items():
                previous = row.get(j)
                if previous is None:
                    updated = -mult * value
                    if updated:
                        row[j] = updated
                        active[j].add(r)
                else:
                    updated = previous - mult * value
                    if updated:
                        row[j] = updated
                    else:
                        del row[j]
                        active[j].remove(r)
        lower.append(col)
        active[k] = None
    # Row identities in L become factor-space indices only after the
    # final pivot. U was built in factor order throughout elimination.
    perm_r = _inverse(pivots)
    for j, col in enumerate(lower):
        lower[j] = sorted((perm_r[i], v) for i, v in col)
    return pivots, lower, diagonal, upper


def _csc(shape, idx, ptr, values, dtype):
    size = (len(values),)
    width = index_dtype(shape, nnz=len(values))
    parts = _view(idx, size, width), _view(ptr, (len(ptr),), width)
    return _make("csc", shape, _result(values, size, dtype), parts)


def _matrix(columns, diagonal, dtype):
    n = len(columns)
    idx, ptr, data = [], [0], []
    for j, col in enumerate(columns):
        if diagonal is None:
            idx.append(j)
            data.append(1.0)
        for i, v in col:
            idx.append(i)
            data.append(v)
        if diagonal is not None:
            idx.append(j)
            data.append(diagonal[j])
        ptr.append(len(data))
    return _csc((n, n), idx, ptr, data, dtype)


def _sparse_pass(x, columns, diagonal):
    # A heap follows only reachable entries of a sparse right-hand side.
    # A triangular update always creates keys strictly later in solve order.
    sign = 1 if diagonal is None else -1
    pending = [sign * i for i in x]
    heapify(pending)
    while pending:
        j = sign * heappop(pending)
        value = x[j]
        if not value:
            continue
        if diagonal is not None:
            value /= diagonal[j]
            x[j] = value
        for i, v in columns[j]:
            if i not in x:
                heappush(pending, sign * i)
                x[i] = -v * value
            else:
                x[i] -= v * value


class SuperLU:
    """Reusable sparse LU factors with row and column permutations."""

    def __init__(self, a, order, threshold):
        """Create factors using splu."""
        self.shape = a.shape
        self._dtype = a.dtype
        self._cols = order
        self._rows, self._lower, self._diag, self._upper = _factor(
            a, order, threshold
        )
        self._pr = _inverse(self._rows)
        self._pc = _inverse(self._cols)

    @property
    def perm_r(self):
        """Map original row positions to their factor positions."""
        return _view(self._pr.copy(), (len(self._pr),), "int32")

    @property
    def perm_c(self):
        """Map original column positions to their factor positions."""
        return _view(self._pc.copy(), (len(self._pc),), "int32")

    @property
    def nnz(self):
        """Count stored entries in both triangular factors."""
        return (
            2 * len(self._diag)
            + sum(map(len, self._lower))
            + sum(map(len, self._upper))
        )

    @property
    def L(self):
        """Return the unit lower triangular factor in CSC storage."""
        return _matrix(self._lower, None, self._dtype)

    @property
    def U(self):
        """Return the upper triangular factor in CSC storage."""
        return _matrix(self._upper, self._diag, self._dtype)

    def _column(self, b, trans):
        n = len(b)
        if trans == "N":
            x = [b[i] for i in self._rows]
            for j, col in enumerate(self._lower):
                if x[j]:
                    value = x[j]
                    for i, v in col:
                        x[i] -= v * value
            for j in reversed(range(n)):
                if x[j]:
                    x[j] /= self._diag[j]
                    value = x[j]
                    for i, v in self._upper[j]:
                        x[i] -= v * value
            return [x[i] for i in self._pc]
        # Solve the adjoint by conjugating the RHS and final result of a
        # transposed solve. Factors remain untouched for repeated calls.
        x = [b[i] for i in self._cols]
        if trans == "H":
            x = [v.conjugate() for v in x]
        for j, col in enumerate(self._upper):
            value = x[j]
            for i, v in col:
                value -= v * x[i]
            x[j] = value / self._diag[j]
        for j in reversed(range(n)):
            for i, v in self._lower[j]:
                x[j] -= v * x[i]
        if trans == "H":
            return [x[i].conjugate() for i in self._pr]
        return [x[i] for i in self._pr]

    def _sparse(self, b):
        idx, ptr, data = _arrays(_canonical(b, "csc"))
        indices, values, pointers = [], [], [0]
        for j in range(b.shape[1]):
            x = {
                self._pr[idx[p]]: data[p]
                for p in range(ptr[j], ptr[j + 1])
                if data[p]
            }
            _sparse_pass(x, self._lower, None)
            _sparse_pass(x, self._upper, self._diag)
            for i, value in sorted(
                (self._cols[i], v) for i, v in x.items() if v
            ):
                indices.append(i)
                values.append(value)
            pointers.append(len(values))
        return _csc(b.shape, indices, pointers, values, self._dtype)

    def solve(self, rhs, trans="N"):
        """Solve using the original matrix, its transpose or its adjoint."""
        trans = trans.upper()
        if trans not in ("N", "T", "H"):
            raise ValueError("Expected N, T or H")
        b = numeric_array(rhs)
        if b.ndim not in (1, 2) or b.shape[0] != self.shape[0]:
            raise ValueError("Incompatible right-hand side")
        if b.dtype.kind == "c" and self._dtype.kind != "c":
            raise TypeError(
                "Complex right-hand sides require a complex factorization"
            )
        if b.ndim == 1:
            return _result(
                self._column(list(b._flat()), trans), b.shape, self._dtype
            )
        values = []
        for col in b.T:
            values.extend(self._column(list(col._flat()), trans))
        return _result(values, b.shape[::-1], self._dtype).T


def _square(A):
    a = A if issparse(A) else csr_array(A)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("Expected a square matrix")
    return a


def splu(
    A,
    permc_spec=None,
    diag_pivot_thresh=None,
    relax=None,
    panel_size=None,
    options=None,
):
    """Factor a sparse square matrix using threshold partial pivoting."""
    if relax is not None or panel_size is not None or options:
        raise NotImplementedError(
            "Backend-specific tuning options are unsupported"
        )
    a = _canonical(_square(A), "csr")
    threshold = 1.0 if diag_pivot_thresh is None else float(diag_pivot_thresh)
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must lie in [0,1]")
    dtype = _promote(a.dtype, "float32")
    a = a.astype(dtype, copy=False)
    return SuperLU(a, _order(a, permc_spec), threshold)


def factorized(A):
    """Return a callable that reuses a single sparse LU factorization."""
    return splu(A).solve


def spsolve(A, b, permc_spec=None, use_umfpack=True):
    """Solve a square sparse system with dense or sparse right-hand sides."""
    a = _square(A)
    if not issparse(b):
        b = numeric_array(b)
    if b.ndim not in (1, 2) or b.shape[0] != a.shape[0]:
        raise ValueError("Incompatible right-hand side")
    dtype = _promote(_promote(a.dtype, "float32"), b.dtype)
    vector = b.ndim == 1 or b.shape[1] == 1
    if vector:
        if issparse(b):
            b = b.toarray()
        b = b.reshape(-1)
    try:
        factors = splu(a.astype(dtype, copy=False), permc_spec)
    except _Singular:
        if issparse(b):
            raise
        warnings.warn(
            "Matrix is exactly singular", MatrixRankWarning, stacklevel=2
        )
        return np.full(b.shape, math.nan, dtype=dtype)
    if issparse(b):
        result = factors._sparse(b)
        return (
            result.tocsr() if getattr(A, "format", None) == "csr" else result
        )
    return factors.solve(b)


def inv(A):
    """Compute a sparse inverse by solving against identity columns."""
    a = _square(A)
    b = eye_array(a.shape[0], format="csc", dtype=a.dtype)
    factors = splu(a)
    result = factors._sparse(b)
    return result.tocsr() if getattr(A, "format", None) == "csr" else result
