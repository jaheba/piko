"""Positive-definite factorizations and substitutions."""

import math

from piko.science.linalg._matrix import (
    LinAlgError,
    array,
    columns,
    dtype,
    matrix,
    rows,
    solution,
    substitute,
    transpose,
)


def factor(data, lower, complex_input):
    # Build lower rows from left to right. A column's contribution uses
    # only already completed rows, with conjugation for Hermitian inputs.
    n = len(data)
    if not lower:
        data = transpose(data, complex_input)
    adjoints = []
    for i, row in enumerate(data):
        for j in range(i):
            prefix = adjoints[j]
            row[j] = (row[j] - math.sumprod(row[:j], prefix)) / data[j][j]
        prefix = row[:i]
        conjugates = (
            [v.conjugate() for v in prefix] if complex_input else prefix
        )
        pivot = row[i].real - math.sumprod(prefix, conjugates).real
        if not pivot > 0:
            raise LinAlgError(
                f"Leading minor {i + 1} is not positive definite"
            )
        row[i] = math.sqrt(pivot)
        row[i + 1 :] = [0.0] * (n - i - 1)
        adjoints.append(conjugates)
    return data


def cholesky(a, lower=False, overwrite_a=False, check_finite=True):
    """Factor a positive-definite matrix into a triangle and its adjoint."""
    a = matrix(a, check_finite)
    complex_input = a.dtype.kind == "c"
    data = factor(rows(a), lower, complex_input)
    if not lower:
        data = transpose(data, complex_input)
    return array(data, a.shape, dtype(a))


def cho_factor(a, lower=False, overwrite_a=False, check_finite=True):
    """Return a Cholesky factor and the triangle flag for cho_solve."""
    return cholesky(a, lower, overwrite_a, check_finite), lower


def solve_factor(data, cols, lower, complex_input):
    adjoint = transpose(data, complex_input)
    if not lower:
        data, adjoint = adjoint, data
    substitute(data, cols, True)
    substitute(adjoint, cols, False)


def cho_solve(c_and_lower, b, overwrite_b=False, check_finite=True):
    """Solve using a previously computed Cholesky factor."""
    c, lower = c_and_lower
    c = matrix(c, check_finite)
    b, cols = columns(b, c.shape[0], check_finite)
    complex_input = c.dtype.kind == "c"
    substitute(
        c if lower else c.T, cols, True, conjugate=complex_input and not lower
    )
    substitute(
        c.T if lower else c, cols, False, conjugate=complex_input and lower
    )
    return solution(cols, b, dtype(c, b))
