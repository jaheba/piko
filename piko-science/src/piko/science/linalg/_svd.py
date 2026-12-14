"""One-sided Jacobi SVD for small dense least-squares problems."""

import math
import operator
import sys

from piko.np._array import _result
from piko.science._axis import numeric_array
from piko.science.linalg._matrix import (
    LinAlgError,
    _eps,
    _real_dtype,
    _rotate,
    array,
    columns,
    dtype,
    matrix,
    rows,
)
from piko.science.linalg._qr import (
    _apply,
    _norm,
    factor_columns,
    orthogonal_columns,
)


def _inner(x, y):
    if x and isinstance(x[0], complex):
        return math.sumprod([v.conjugate() for v in x], y)
    return math.sumprod(x, y)


_TINY_RATIO = sys.float_info.min / sys.float_info.epsilon


def _orthogonalize_small(cols, norms, i, j, correlation, tol):
    # A rotation angle may underflow long before the smaller column
    # itself. Remove the projection in normalized coordinates instead.
    if norms[i] > norms[j]:
        i, j = j, i
        correlation = correlation.conjugate()
    small, large = norms[i], norms[j]
    residual = [
        v / small - correlation.conjugate() * (w / large)
        for v, w in zip(cols[i], cols[j])
    ]
    if _norm(residual) <= tol * 4 or small < sys.float_info.min:
        # A vanishing remainder has no reliable direction. Complete its
        # basis vector after convergence instead of normalizing noise.
        norms[i] = 0.0
        return False
    cols[i][:] = [r * small for r in residual]
    norms[i] = _norm(cols[i])
    return True


def _sweep(cols, norms, right, tol):
    changed = False
    for i, x in enumerate(cols):
        for j in range(i + 1, len(cols)):
            a, b = norms[i], norms[j]
            if not a or not b:
                continue
            y = cols[j]
            product = a * b
            if sys.float_info.min <= product < math.inf:
                correlation = _inner(x, y) / product
            else:
                correlation = _inner([v / a for v in x], [v / b for v in y])
            magnitude = abs(correlation)
            if magnitude <= tol:
                continue
            if min(a, b) < max(a, b, 1.0) * _TINY_RATIO:
                changed |= _orthogonalize_small(
                    cols, norms, i, j, correlation, tol
                )
                continue
            # Diagonalize just the two-column Gram matrix. Work relative
            # to the larger norm so neither squared norm can overflow.
            scale = max(a, b)
            u, v = a / scale, b / scale
            gap = (v - u) * (v + u)
            cross = 2 * u * v * magnitude
            if not cross:
                continue
            tangent = math.copysign(
                cross / (abs(gap) + math.hypot(gap, cross)), gap
            )
            c = 1 / math.hypot(1.0, tangent)
            s = (correlation / magnitude) * (c * tangent)
            _rotate(x, y, c, s)
            if right is not None:
                _rotate(right[i], right[j], c, s)
            norms[i], norms[j] = _norm(x), _norm(y)
            changed = True
    return changed


def _complete(basis, m, width):
    # For exact zero singular values a normalized input column is absent.
    # Householder completion also supplies the remaining full basis.
    if len(basis) < width:
        packed = [col.copy() for col in basis]
        scales, _ = factor_columns(packed, m, False)
        full = orthogonal_columns(packed, scales, m, width)
        basis.extend(full[len(basis) :])


def _compress(cols, m):
    # For a tall matrix A=QR, only the small triangular R needs Jacobi
    # sweeps. Retain the reflectors for applying Q or its adjoint later.
    scales, _ = factor_columns(cols, m, False)
    n = len(cols)
    triangle = [
        col[: j + 1] + [0.0] * (n - j - 1) for j, col in enumerate(cols)
    ]
    return triangle, scales


def _decompose(a, full=False, vectors="both"):
    # Work on the adjoint of a wide matrix so column rotations always
    # involve the smaller dimension. Return requested bases as column lists.
    m, n = a.shape
    wide = m < n
    if wide:
        cols = rows(a)
        if a.dtype.kind == "c":
            cols = [[v.conjugate() for v in col] for col in cols]
        m, n = n, m
    else:
        cols = rows(a.T)
    if n >= 3 and m >= 3 * n and not full:
        triangle, scales = _compress(cols, m)
        left, values, right = _jacobi(
            triangle, n, n, False, vectors is not None
        )
        # Only the long basis needs the QR reflectors. For a wide
        # input this is the right basis of the original matrix.
        if vectors in ("both", "right" if wide else "left"):
            for column in left:
                column.extend([0.0] * (m - n))
            for i in reversed(range(n)):
                _apply(left, cols[i], i, scales[i])
        else:
            left = None
    else:
        left, values, right = _jacobi(cols, m, n, full, vectors is not None)
    return (right, values, left) if wide else (left, values, right)


def _jacobi(cols, m, n, full, vectors):
    right = None
    if vectors:
        right = [[0.0] * n for _ in range(n)]
        for i, col in enumerate(right):
            col[i] = 1.0
    norms = list(map(_norm, cols))
    if 0 < max(norms, default=0.0) < 1e-100:
        # Keep small matrices away from the subnormal range during sweeps.
        scale = max(norms)
        for col in cols:
            col[:] = [v / scale for v in col]
        norms = list(map(_norm, cols))
    else:
        scale = 1.0
    tol = math.sqrt(max(1, m)) * sys.float_info.epsilon
    for _ in range(50):
        if not _sweep(cols, norms, right, tol):
            break
    else:
        raise LinAlgError("Jacobi SVD did not converge")
    order = sorted(range(n), key=norms.__getitem__, reverse=True)
    values = [norms[i] * scale for i in order]
    if not vectors:
        return None, values, None
    left = [[v / norms[i] for v in cols[i]] for i in order if norms[i]]
    _complete(left, m, m if full else n)
    right = [right[i] for i in order]
    return left, values, right


def _driver(name):
    if name != "gesdd":
        raise NotImplementedError(
            "Only the default driver option is supported"
        )


def svd(
    a,
    full_matrices=True,
    compute_uv=True,
    overwrite_a=False,
    check_finite=True,
    lapack_driver="gesdd",
):
    """Return singular values and optionally left and adjoint right bases."""
    _driver(lapack_driver)
    a = matrix(a, check_finite, square=False)
    m, n = a.shape
    target = dtype(a)
    left, values, right = _decompose(
        a,
        full=full_matrices and compute_uv,
        vectors="both" if compute_uv else None,
    )
    s = _result(values, (len(values),), _real_dtype(target))
    if not compute_uv:
        return s
    u = array(zip(*left), (m, len(left)), target)
    vh = array(
        ([v.conjugate() for v in col] for col in right),
        (len(right), n),
        target,
    )
    return u, s, vh


def svdvals(a, overwrite_a=False, check_finite=True):
    """Return singular values in decreasing order without computing bases."""
    return svd(a, False, False, overwrite_a, check_finite)


def diagsvd(s, M, N):
    """Place a vector of singular values on a rectangular diagonal."""
    s = numeric_array(s)
    m, n = operator.index(M), operator.index(N)
    if s.ndim != 1 or s.size != min(m, n):
        raise ValueError("Expected one value per diagonal entry")
    values = [0] * (m * n)
    values[: s.size * (n + 1) : n + 1] = s._flat()
    return _result(values, (m, n), s.dtype)


def _rank(s, shape, target, rtol, atol=0.0):
    if rtol is None:
        rtol = max(shape) * _eps(target)
    if rtol < 0 or atol < 0:
        raise ValueError("Rank tolerances must be nonnegative")
    threshold = atol + rtol * (s[0] if s else 0.0)
    return sum(v > threshold for v in s)


def orth(A, rcond=None):
    """Construct an orthonormal basis for the column space."""
    a = matrix(A, True, square=False)
    left, s, _ = _decompose(a, vectors="left")
    target = dtype(a)
    rank = _rank(s, a.shape, target, rcond)
    return array(zip(*left[:rank]), (a.shape[0], rank), target)


def null_space(
    A,
    rcond=None,
    *,
    overwrite_a=False,
    check_finite=True,
    lapack_driver="gesdd",
):
    """Construct an orthonormal basis for the right null space."""
    _driver(lapack_driver)
    a = matrix(A, check_finite, square=False)
    m, n = a.shape
    _, s, right = _decompose(a, full=n > m, vectors="right")
    target = dtype(a)
    rank = _rank(s, a.shape, target, rcond)
    return array(zip(*right[rank:]), (n, n - rank), target)


def pinv(a, *, atol=None, rtol=None, return_rank=False, check_finite=True):
    """Return the Moore-Penrose inverse, optionally with its effective rank."""
    a = matrix(a, check_finite, square=False)
    m, n = a.shape
    left, s, right = _decompose(a)
    target = dtype(a)
    rank = _rank(s, a.shape, target, rtol, 0.0 if atol is None else atol)
    # A+ = V S+ U.H. Scale each retained right vector once.
    if rank:
        scaled = [[v / s[j] for v in right[j]] for j in range(rank)]
        basis = list(zip(*left[:rank]))
        data = ([_inner(col, row) for col in basis] for row in zip(*scaled))
    else:
        data = ([0.0] * m for _ in range(n))
    result = array(data, (n, m), target)
    return (result, rank) if return_rank else result


def lstsq(
    a,
    b,
    cond=None,
    overwrite_a=False,
    overwrite_b=False,
    check_finite=True,
    lapack_driver=None,
):
    """Solve a linear least-squares problem using the minimum-norm solution."""
    if lapack_driver not in (None, "gelsd"):
        raise NotImplementedError(
            "Only the default driver option is supported"
        )
    a = matrix(a, check_finite, square=False)
    m, n = a.shape
    b, rhs = columns(b, m, check_finite)
    target = dtype(a, b)
    if cond is None or cond == 0 or cond >= 1:
        cond = _eps(target)
    compressed = n >= 3 and m >= 3 * n
    if compressed:
        # Apply Q.H to each right side directly. The trailing entries
        # are residual coordinates, and no tall left basis is needed.
        packed = rows(a.T)
        triangle, scales = _compress(packed, m)
        for i, tau in enumerate(scales):
            _apply(rhs, packed[i], i, tau.conjugate())
        left, s, right = _jacobi(triangle, n, n, False, True)
    else:
        left, s, right = _decompose(a)
    rank = _rank(s, a.shape, target, cond)
    residuals = []
    answers = []
    basis = list(zip(*right[:rank]))
    # Compute residuals in observation space to avoid subtracting two
    # large, nearly equal squared norms for a close fit.
    residual_basis = (
        list(zip(*left))
        if (m > n and rank == n and not compressed) or not n
        else None
    )
    for col in rhs:
        data = col[:n] if compressed else col
        projections = [_inner(v, data) for v in left[:rank]]
        scaled = [v / value for v, value in zip(projections, s)]
        answers.append(
            [math.sumprod(row, scaled) for row in basis] if rank else [0.0] * n
        )
        if m > n and rank < n:
            residuals.append(math.nan)
        elif compressed:
            errors = col[n:]
            residuals.append(_inner(errors, errors).real)
        elif residual_basis is not None:
            errors = (
                [
                    v - math.sumprod(row, projections)
                    for row, v in zip(residual_basis, col)
                ]
                if n
                else col
            )
            residuals.append(_inner(errors, errors).real)
    if b.ndim == 1:
        result = _result(answers[0], (n,), target)
    else:
        result = array(zip(*answers), (n, b.shape[1]), target)
    # Empty systems have no computed singular values. SciPy returns
    # a default double vector for those and for an empty residual at m=0.
    real = _real_dtype(target) if m and n else "float64"
    residual_dtype = (
        target if m and n else _real_dtype(target) if not n else "float64"
    )
    shape = () if residuals and b.ndim == 1 else (len(residuals),)
    return (
        result,
        _result(residuals, shape, residual_dtype),
        rank,
        _result(s, (len(s),), real),
    )
