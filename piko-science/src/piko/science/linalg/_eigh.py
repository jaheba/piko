"""Symmetric and Hermitian eigenproblems by tridiagonal QL and Jacobi rotations."""

import math
import operator
import sys

from piko.np._array import _result
from piko.science.linalg import _cholesky
from piko.science.linalg._matrix import (
    LinAlgError,
    _eps,
    _real_dtype,
    _rotate,
    array,
    dtype,
    matrix,
    multiply,
    rows,
    substitute,
    transpose,
)


def _hermitian(a, lower):
    data = rows(a)
    for i, row in enumerate(data):
        row[i] = row[i].real
        for j in range(i) if lower else range(i + 1, len(data)):
            data[j][i] = row[j].conjugate()
    return data


def _sweep(data, basis):
    changed = False
    n = len(data)
    for i, row in enumerate(data):
        for j in range(i + 1, n):
            x, y = row[i], data[j][j]
            z = row[j]
            magnitude = abs(z)
            if (
                not magnitude
                or magnitude
                <= sys.float_info.epsilon
                * math.sqrt(abs(x))
                * math.sqrt(abs(y))
            ):
                continue
            # The smaller of the two tangent roots gives a rotation no
            # larger than pi/4. Scale first for very large diagonal entries.
            scale = max(abs(x), abs(y), magnitude)
            gap = (y - x) / scale
            if not math.isfinite(gap):
                gap = y / scale - x / scale
            cross = 2 * (magnitude / scale)
            if not cross:
                continue
            tangent = math.copysign(
                cross / (abs(gap) + math.hypot(gap, cross)), gap
            )
            c = 1 / math.hypot(1.0, tangent)
            s = (z / magnitude) * (tangent * c)
            sc = s.conjugate()
            # Apply the similarity transform, maintaining an exactly
            # Hermitian pair of triangles after each update.
            for k, other in enumerate(data):
                if k == i or k == j:
                    continue
                a, b = other[i], other[j]
                u, v = c * a - sc * b, s * a + c * b
                other[i], other[j] = u, v
                row[k], data[j][k] = u.conjugate(), v.conjugate()
            row[j] = data[j][i] = 0.0
            row[i] = x - tangent * magnitude
            data[j][j] = y + tangent * magnitude
            if basis is not None:
                _rotate(basis[i], basis[j], c, s)
            changed = True
    return changed


def _eigen(data, vectors):
    n = len(data)
    # Reduce larger problems once, then chase short rotations on the
    # tridiagonal. Tiny problems keep the direct Jacobi path.
    if n >= 10:
        from piko.science.linalg._tridiagonal import symmetric

        return symmetric(data, vectors)
    basis = None
    if vectors:
        basis = [[0.0] * n for _ in range(n)]
        for i, col in enumerate(basis):
            col[i] = 1.0
    for _ in range(50):
        if not _sweep(data, basis):
            break
    else:
        raise LinAlgError("Jacobi eigensolver did not converge")
    values = [row[i] for i, row in enumerate(data)]
    order = sorted(range(n), key=values.__getitem__)
    return [values[i] for i in order], [
        basis[i] for i in order
    ] if vectors else None


def _standard_form(data, factor, kind):
    # B=L L.H. Type 1 reduces to L^-1 A L^-H, while types 2 and 3
    # share L.H A L. Use substitutions instead of forming an inverse.
    if kind == 1:
        cols = transpose(data)
        substitute(factor, cols, True)
        rows = [[v.conjugate() for v in col] for col in cols]
        cols = transpose(rows)
        substitute(factor, cols, True)
        result = [[v.conjugate() for v in col] for col in cols]
    else:
        result = multiply(transpose(factor, True), multiply(data, factor))
    # Roundoff in the two products can break exact conjugate symmetry.
    for i, row in enumerate(result):
        row[i] = row[i].real
        for j in range(i):
            result[j][i] = row[j].conjugate()
    return result


def _subset(values, indices, bounds):
    if indices is not None and bounds is not None:
        raise ValueError("Choose only one eigenvalue selection")
    if indices is not None:
        lo, hi = map(operator.index, indices)
        if not 0 <= lo <= hi < len(values):
            raise ValueError("Invalid eigenvalue indices")
        return slice(lo, hi + 1)
    if bounds is not None:
        from bisect import bisect_right

        lo, hi = bounds
        if not lo < hi:
            raise ValueError("Expected increasing eigenvalue bounds")
        return slice(bisect_right(values, lo), bisect_right(values, hi))
    return slice(None)


def eigh(
    a,
    b=None,
    *,
    lower=True,
    eigvals_only=False,
    overwrite_a=False,
    overwrite_b=False,
    type=1,
    check_finite=True,
    subset_by_index=None,
    subset_by_value=None,
    driver=None,
):
    """Solve a standard or positive-definite generalized Hermitian problem."""
    if driver is not None:
        raise NotImplementedError("Explicit LAPACK drivers are unsupported")
    if type not in (1, 2, 3):
        raise ValueError("Eigenproblem type must be 1, 2 or 3")
    a = matrix(a, check_finite)
    n = a.shape[0]
    data = _hermitian(a, lower)
    if b is not None:
        b = matrix(b, check_finite)
        if a.shape != b.shape:
            raise ValueError("Matrices must have the same size")
        factor = _cholesky.factor(rows(b), lower, b.dtype.kind == "c")
        data = _standard_form(data, factor, type)
    values, basis = _eigen(data, not eigvals_only)
    select = _subset(values, subset_by_index, subset_by_value)
    target = dtype(a, b)
    values = values[select]
    result = _result(values, (len(values),), _real_dtype(target))
    if eigvals_only:
        return result
    basis = basis[select]
    if b is not None:
        if type == 3:
            basis = [
                [math.sumprod(row, col) for row in factor] for col in basis
            ]
        else:
            substitute(transpose(factor, True), basis, False)
    return result, array(zip(*basis), (n, len(basis)), target)


def eigvalsh(
    a,
    b=None,
    *,
    lower=True,
    overwrite_a=False,
    overwrite_b=False,
    type=1,
    check_finite=True,
    subset_by_index=None,
    subset_by_value=None,
    driver=None,
):
    """Return selected Hermitian eigenvalues in ascending order."""
    return eigh(
        a,
        b,
        lower=lower,
        eigvals_only=True,
        overwrite_a=overwrite_a,
        overwrite_b=overwrite_b,
        type=type,
        check_finite=check_finite,
        subset_by_index=subset_by_index,
        subset_by_value=subset_by_value,
        driver=driver,
    )


def pinvh(
    a, atol=None, rtol=None, lower=True, return_rank=False, check_finite=True
):
    """Compute a Hermitian pseudoinverse using an eigenvalue threshold."""
    a = matrix(a, check_finite)
    target = dtype(a)
    n = a.shape[0]
    if atol is None:
        atol = 0.0
    if rtol is None:
        rtol = n * _eps(target)
    if atol < 0 or rtol < 0:
        raise ValueError("Tolerances must be nonnegative")
    values, basis = _eigen(_hermitian(a, lower), True)
    threshold = atol + rtol * max(map(abs, values), default=0.0)
    keep = [i for i, v in enumerate(values) if abs(v) > threshold]
    cols = [basis[i] for i in keep]
    scaled = [[v.conjugate() / values[i] for v in basis[i]] for i in keep]
    data = (
        multiply(transpose(cols), scaled)
        if keep
        else [[0.0] * n for _ in range(n)]
    )
    result = array(data, a.shape, target)
    return (result, len(keep)) if return_rank else result
