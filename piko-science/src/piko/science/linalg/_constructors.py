"""Dense test matrices, orthogonal transforms and block assembly."""

import cmath
import math
import operator
from functools import reduce

from piko.np._array import _broadcast_shape, _result, _view
from piko.np._dtype import _promote
from piko.science._axis import Vectors, numeric_array

from piko import np


def _order(n):
    n = operator.index(n)
    if n < 0:
        raise ValueError("Matrix order must be nonnegative")
    return n


def hilbert(n):
    """Return the Hilbert matrix of order n."""
    n = _order(n)
    sequence = [1.0 / i for i in range(1, 2 * n)]
    return _view(
        [x for i in range(n) for x in sequence[i : i + n]], (n, n), "float64"
    )


def invhilbert(n, exact=False):
    """Return the closed-form Hilbert inverse, optionally as integers."""
    n = _order(n)
    # The inverse is a diagonal scaling of the Hilbert matrix. Divide
    # only after the two integer factors have been multiplied.
    factors = [
        (-1) ** i * (i + 1) * math.comb(n + i, i) * math.comb(n, i + 1)
        for i in range(n)
    ]
    values = (
        a * b // (i + j + 1)
        for i, a in enumerate(factors)
        for j, b in enumerate(factors)
    )
    target = ("int64" if n <= 14 else "object") if exact else "float64"
    return _result(values, (n, n), target)


def _pascal(n, kind, exact, inverse):
    n = _order(n)
    if kind not in ("upper", "lower", "symmetric"):
        raise ValueError("Expected upper, lower or symmetric")
    if kind == "symmetric" and inverse:
        # S[i,j] = sum_k C(k,i) C(k,j). Telescope the product
        # C(k+1,i+1) C(k+1,j+1) - C(k,i+1) C(k,j+1) to obtain the
        # next row in O(n), without a dense matrix product.
        edge = [math.comb(n, j + 1) for j in range(n)]
        row = edge + [0]
        values = []
        for i in range(n):
            values.extend(
                -v if (i + j) % 2 else v for j, v in enumerate(row[:-1])
            )
            row = [
                edge[i] * v - row[j] - row[j + 1] for j, v in enumerate(edge)
            ] + [0]
    elif kind == "symmetric":
        row = [1] * n
        values = []
        for _ in range(n):
            values.extend(row)
            for j in range(1, n):
                row[j] += row[j - 1]
    else:
        values = [0] * (n * n)
        for i in range(n):
            value = 1
            for j in range(i + 1):
                pos = j * n + i if kind == "upper" else i * n + j
                values[pos] = -value if inverse and (i + j) % 2 else value
                value = value * (i - j) // (j + 1)
    target = "int64" if inverse else "uint64"
    if not exact:
        target = "float64"
    elif n > 34:
        target = "object"
    return _result(values, (n, n), target)


def pascal(n, kind="symmetric", exact=True):
    """Return a symmetric or triangular Pascal matrix."""
    return _pascal(n, kind, exact, False)


def invpascal(n, kind="symmetric", exact=True):
    """Return the inverse Pascal matrix in symmetric or triangular form."""
    return _pascal(n, kind, exact, True)


def dft(n, scale=None):
    """Construct the discrete Fourier transform matrix."""
    n = _order(n)
    if scale not in (None, "n", "sqrtn"):
        raise ValueError("Expected n, sqrtn or None")
    if not n:
        return _view([], (0, 0), "complex128")
    divisor = n if scale == "n" else math.sqrt(n) if scale == "sqrtn" else 1
    # Reuse one period of roots of unity to limit phase error.
    cycle = [cmath.rect(1 / divisor, -math.tau * i / n) for i in range(n)]
    return _view(
        [cycle[i * j % n] for i in range(n) for j in range(n)],
        (n, n),
        "complex128",
    )


def hadamard(n, dtype=int):
    """Construct a Sylvester Hadamard matrix of power-of-two order."""
    n = _order(n)
    if not n or n & (n - 1):
        raise ValueError("Order must be a positive power of two")
    target = np.dtype(dtype)
    if target.kind not in "iufc":
        raise TypeError("Expected a numeric dtype")
    return _result(
        (
            1 - 2 * ((i & j).bit_count() % 2)
            for i in range(n)
            for j in range(n)
        ),
        (n, n),
        target,
    )


def helmert(n, full=False):
    """Build orthonormal contrasts, optionally including the constant row."""
    n = _order(n)
    if not n:
        raise ValueError("Expected a positive order")
    values = [1 / math.sqrt(n)] * n if full else []
    for i in range(1, n):
        scale = 1 / math.sqrt(i * (i + 1))
        values.extend([scale] * i + [-i * scale] + [0.0] * (n - 1 - i))
    return _view(values, (n if full else n - 1, n), "float64")


def fiedler(a):
    """Return the matrix of absolute differences along the last axis."""
    vectors = Vectors.along(numeric_array(a), -1)
    target = vectors.dtype
    if target.kind == "c":
        target = "float32" if target == "complex64" else "float64"
    values = (abs(x - y) for row in vectors for x in row for y in row)
    return _result(values, vectors.outer + (vectors.length,) * 2, target)


def block_diag(*arrs):
    """Place arrays on the diagonal, broadcasting leading batch dimensions."""
    if not arrs:
        return _view([], (1, 0), "float64")
    blocks = []
    batches = []
    m = n = 0
    for value in arrs:
        a = numeric_array(value)
        if a.ndim < 2:
            a = a.reshape(1, a.size)
        blocks.append(a)
        # Broadcast only the batch axes. Shape-only views never read data,
        # even when one of the block dimensions is zero.
        batches.append(_view([0], a.shape[:-2], a.dtype, (0,) * (a.ndim - 2)))
        m += a.shape[-2]
        n += a.shape[-1]
    batch = _broadcast_shape(*batches)
    target = reduce(_promote, (a.dtype for a in blocks))
    values = [0] * (math.prod(batch) * m * n)
    streams = [a._broadcast(batch + a.shape[-2:]) for a in blocks]
    for k in range(math.prod(batch)):
        offset = k * m * n
        for a, data in zip(blocks, streams, strict=True):
            height, width = a.shape[-2:]
            for _ in range(height):
                values[offset : offset + width] = [
                    next(data) for _ in range(width)
                ]
                offset += n
            offset += width
    return _result(values, batch + (m, n), target)
