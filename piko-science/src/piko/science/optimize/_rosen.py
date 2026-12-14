"""Rosenbrock objective and its analytic derivatives."""

import itertools

from piko.science._axis import Vectors, floats, real_array


def rosen(x):
    """Evaluate the Rosenbrock function along the first axis."""
    vectors = Vectors.along(real_array(x), 0)
    return vectors.reduced(
        [
            sum(
                (
                    100.0 * (b - a * a) ** 2 + (1 - a) ** 2
                    for a, b in itertools.pairwise(row)
                ),
                0.0,
            )
            for row in vectors
        ],
        False,
    )


def rosen_der(x):
    """Return the gradient of the Rosenbrock function."""
    vectors = Vectors.along(real_array(x), 0)
    if vectors.length < 2:
        raise ValueError("Expected at least two variables")

    def gradient(row):
        previous = 0.0
        for a, b in itertools.pairwise(row):
            current = 200.0 * (b - a * a)
            yield previous - 2 * a * current + 2 * (a - 1)
            previous = current
        yield previous

    return vectors.transform(gradient)


def _bands(x):
    if x.ndim != 1 or x.size < 2:
        raise ValueError("Expected a vector with at least two variables")
    values = tuple(x._flat())
    diagonal = [
        1200.0 * a * a - 400 * b + 202 for a, b in itertools.pairwise(values)
    ]
    diagonal[0] -= 200
    diagonal.append(200.0)
    return diagonal, [-400.0 * v for v in values[:-1]]


def rosen_hess(x):
    """Return the symmetric tridiagonal Hessian of the Rosenbrock function."""
    x = real_array(x)
    diagonal, off = _bands(x)
    n = len(diagonal)
    data = [0.0] * (n * n)
    data[:: n + 1] = diagonal
    for i, v in enumerate(off):
        k = i * (n + 1)
        data[k + 1] = data[k + n] = v
    return floats(data, (n, n), x.dtype)


def rosen_hess_prod(x, p):
    """Multiply the Rosenbrock Hessian by a vector in linear time."""
    x, p = real_array(x), real_array(p)
    diagonal, off = _bands(x)
    if p.shape != x.shape:
        raise ValueError("Expected matching vector shapes")
    v = tuple(p._flat())
    result = [d * a for d, a in zip(diagonal, v)]
    for i, w in enumerate(off):
        result[i] += w * v[i + 1]
        result[i + 1] += w * v[i]
    return floats(result, x.shape, x.dtype)
