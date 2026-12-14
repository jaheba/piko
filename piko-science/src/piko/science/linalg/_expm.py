"""Scaling and squaring for matrix exponentials and Fréchet derivatives."""

import cmath
import math
from itertools import batched

from piko.science.linalg._lu import _factor, _solve_factor
from piko.science.linalg._matrix import (
    LinAlgError,
    array,
    checked,
    dtype,
    matrix,
    multiply,
    rows,
    transpose,
)


def _coefficients(order):
    # [m/m] Padé approximation to exp(x), normalized at the origin.
    values = [1.0]
    for j in range(1, order + 1):
        values.append(values[-1] * (order - j + 1) / (j * (2 * order - j + 1)))
    return values


_PADE = _coefficients(13)


def _scale(a, factor):
    return [[v * factor for v in row] for row in a]


def _combine(a, b, sign=1):
    return [[x + sign * y for x, y in zip(row, col)] for row, col in zip(a, b)]


def _product(left, right):
    # Each pair represents a matrix and an optional directional derivative.
    a, da = left
    b, db = right
    value = multiply(a, b)
    if da is None:
        return value, None
    return value, _combine(multiply(da, b), multiply(a, db))


def _polynomial(powers, coeffs):
    # All polynomials used below are at most cubic in A squared.
    def evaluate(index):
        a, b, c = (power[index] for power in powers)
        result = [
            [
                coeffs[1] * x + coeffs[2] * y + coeffs[3] * z
                for x, y, z in zip(*triple)
            ]
            for triple in zip(a, b, c)
        ]
        if index == 0:
            for i, row in enumerate(result):
                row[i] += coeffs[0]
        return result

    return evaluate(0), None if powers[0][1] is None else evaluate(1)


def _part(powers, coeffs):
    # Split the six powers at degree three to reuse A², A⁴ and A⁶.
    low, d_low = _polynomial(powers, coeffs[:4])
    high, d_high = _product(
        powers[-1], _polynomial(powers, [0.0, *coeffs[4:]])
    )
    return _combine(low, high), None if d_low is None else _combine(
        d_low, d_high
    )


def _pade(a, direction):
    base = a, direction
    square = _product(base, base)
    fourth = _product(square, square)
    sixth = _product(square, fourth)
    powers = square, fourth, sixth
    even, de = _part(powers, _PADE[::2])
    odd, do = _product(base, _part(powers, _PADE[1::2]))
    # Solve (V-U) X = V+U. Differentiating this equation reuses the
    # same LU factorization for the derivative right-hand side.
    denominator = _combine(even, odd, -1)
    pivots, singular = _factor(denominator, len(a))
    if singular is not None:
        raise LinAlgError("Singular Padé denominator")

    def solve(rhs):
        cols = transpose(rhs)
        _solve_factor(denominator, pivots, cols, 0)
        return transpose(cols)

    x = solve(_combine(even, odd))
    if direction is None:
        return x, None
    correction = multiply(_combine(de, do, -1), x)
    dx = solve(_combine(_combine(de, do), correction, -1))
    return x, dx


def _exp(z):
    try:
        return cmath.exp(z) if isinstance(z, complex) else math.exp(z)
    except OverflowError:
        return math.inf


def _divided_difference(x, y):
    # The midpoint form avoids cancellation at nearly repeated eigenvalues.
    delta = x - y
    if abs(delta) < 0.001:
        square = delta * delta
        return _exp(0.5 * x + 0.5 * y) * (
            1 + square * (1 / 24 + square / 1920)
        )
    return (_exp(x) - _exp(y)) / delta


def _triangular(x, a, scale, upper):
    # Reset the diagonal and first off-diagonal after each squaring.
    # Otherwise roundoff in exp(a_ii/2**s) is magnified by 2**s.
    for i, row in enumerate(a):
        x[i][i] = _exp(row[i] * scale)
        if i:
            j, k = (i - 1, i) if upper else (i, i - 1)
            x[j][k] = (
                a[j][k]
                * scale
                * _divided_difference(a[j][j] * scale, a[k][k] * scale)
            )


def _balance(a):
    # A similarity transform by powers of two can reduce overscaling on
    # nonnormal matrices. Balance off-diagonal row and column magnitudes.
    # Limit total shifts so ratios of any two factors remain representable.
    n = len(a)
    shifts = [0] * n
    for _ in range(8):
        changed = False
        for i, row in enumerate(a):
            r = max(abs(v) for j, v in enumerate(row) if i != j)
            c = max(abs(other[i]) for j, other in enumerate(a) if i != j)
            if not r or not c or (r <= 8 * c and c <= 8 * r):
                continue
            shift = round((math.log2(r) - math.log2(c)) / 2)
            shift = max(-480 - shifts[i], min(480 - shifts[i], shift))
            if not shift:
                continue
            f = math.ldexp(1.0, shift)
            for j, other in enumerate(a):
                if i != j:
                    row[j] /= f
                    other[i] *= f
            shifts[i] += shift
            changed = True
        if not changed:
            break
    return shifts


def _similarity(a, shifts, sign):
    for i, row in enumerate(a):
        for j, value in enumerate(row):
            row[j] = value * math.ldexp(1.0, sign * (shifts[i] - shifts[j]))


def _exponential(a, direction=None):
    n = len(a)
    upper = all(not any(row[:i]) for i, row in enumerate(a))
    lower = all(not any(row[i + 1 :]) for i, row in enumerate(a))
    if upper and lower:
        diag = [row[i] for i, row in enumerate(a)]
        x = [[0.0] * n for _ in range(n)]
        for i, v in enumerate(diag):
            x[i][i] = _exp(v)
        if direction is None:
            return x, None
        return x, [
            [
                e * _divided_difference(diag[i], diag[j])
                for j, e in enumerate(row)
            ]
            for i, row in enumerate(direction)
        ]

    # A norm bounded by four keeps the degree-13 rational approximation
    # inside its double-precision backward-error threshold.
    norm = max(sum(map(abs, row)) for row in a)
    if not math.isfinite(norm):
        raise ValueError("Expected a finite matrix norm")
    shifts = None
    if norm > 16 and not (upper or lower):
        shifts = _balance(a)
        if any(shifts):
            norm = max(sum(map(abs, row)) for row in a)
            if direction is not None:
                _similarity(direction, shifts, -1)
    steps = max(0, math.ceil(math.log2(norm)) - 2)
    scale = math.ldexp(1.0, -steps)
    x, dx = _pade(
        _scale(a, scale),
        None if direction is None else _scale(direction, scale),
    )
    triangular = (upper or lower) and direction is None
    if triangular:
        _triangular(x, a, scale, upper)
    for _ in range(steps):
        if dx is not None:
            dx = _combine(multiply(dx, x), multiply(x, dx))
        x = multiply(x, x)
        if triangular:
            scale *= 2
            _triangular(x, a, scale, upper)
    if shifts and any(shifts):
        _similarity(x, shifts, 1)
        if dx is not None:
            _similarity(dx, shifts, 1)
    return x, dx


def _trig(a, kind, hyperbolic, real):
    # For real trigonometric functions one complex exponential
    # supplies both the sine and the cosine.
    argument = a if hyperbolic else _scale(a, 1j)
    if real and not hyperbolic:
        plus, _ = _exponential(argument)
        cosine = [[z.real for z in row] for row in plus]
        sine = [[z.imag for z in row] for row in plus]
    else:
        negative = _scale(argument, -1.0)
        plus, _ = _exponential(argument)
        minus, _ = _exponential(negative)
        cosine = _scale(_combine(plus, minus), 0.5)
        sine = _scale(_combine(plus, minus, -1), 0.5 if hyperbolic else -0.5j)
    if kind == "cos":
        return cosine
    if kind == "sin":
        return sine
    pivots, singular = _factor(cosine, len(a))
    if singular is not None:
        raise LinAlgError("Singular matrix cosine")
    rhs = transpose(sine)
    _solve_factor(cosine, pivots, rhs, 0)
    return transpose(rhs)


def _matrix_function(A, kind, hyperbolic=False):
    a = checked(A, True)
    if a.ndim < 2 and a.size == 1:
        a = a.reshape(1, 1)
    if a.ndim < 2 or a.shape[-2] != a.shape[-1]:
        raise ValueError("Expected square matrices on the last two axes")
    n = a.shape[-1]
    if not n:
        return a.astype(dtype(a))
    data = a._flat()
    if a.dtype.kind not in "fc":
        data = map(float, data)

    def results():
        for block in batched(batched(data, n), n):
            values = list(map(list, block))
            if kind == "exp":
                yield from _exponential(values)[0]
            else:
                yield from _trig(values, kind, hyperbolic, a.dtype.kind != "c")

    return array(results(), a.shape, dtype(a))


def expm(A):
    """Compute a matrix exponential by scaled Padé approximation and squaring."""
    return _matrix_function(A, "exp")


def sinm(A):
    """Compute the matrix sine using exponentials."""
    return _matrix_function(A, "sin")


def cosm(A):
    """Compute the matrix cosine using exponentials."""
    return _matrix_function(A, "cos")


def tanm(A):
    """Compute the matrix tangent by solving with the matrix cosine."""
    return _matrix_function(A, "tan")


def sinhm(A):
    """Compute the hyperbolic matrix sine using exponentials."""
    return _matrix_function(A, "sin", True)


def coshm(A):
    """Compute the hyperbolic matrix cosine using exponentials."""
    return _matrix_function(A, "cos", True)


def tanhm(A):
    """Compute the hyperbolic matrix tangent by solving with the hyperbolic cosine."""
    return _matrix_function(A, "tan", True)


def expm_frechet(A, E, method=None, compute_expm=True, check_finite=True):
    """Differentiate the matrix exponential at A in the direction E."""
    a = matrix(A, check_finite)
    e = matrix(E, check_finite)
    if a.shape != e.shape:
        raise ValueError("A and E must have identical shapes")
    if method not in (None, "SPS", "blockEnlarge"):
        raise ValueError("Expected SPS or blockEnlarge")
    n = a.shape[0]
    if method == "blockEnlarge":
        # The upper-right block of exp([[A,E],[0,A]]) is the derivative.
        data = rows(a)
        block = [x + y for x, y in zip(data, rows(e))]
        block.extend([0.0] * n + x for x in data)
        values, _ = _exponential(block)
        x = [row[:n] for row in values[:n]]
        dx = [row[n:] for row in values[:n]]
    else:
        x, dx = _exponential(rows(a), rows(e))
    target = (
        "complex128"
        if a.dtype.kind == "c" or e.dtype.kind == "c"
        else "float64"
    )
    derivative = array(dx, a.shape, target)
    if compute_expm:
        return array(x, a.shape, target), derivative
    return derivative
