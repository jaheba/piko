"""Interpolation and fitting in locally supported B-spline bases."""

import cmath
import math
import operator
from itertools import chain, pairwise

from piko.np._array import _view
from piko.science._axis import floats, numeric_array, real_array
from piko.science.interpolate._bspline import (
    BSpline,
    _coefficients,
    _raw,
    _rows,
    _validate,
)
from piko.science.interpolate._polynomial import _knots
from piko.science.linalg._banded import _eliminate, solveh_banded
from piko.science.linalg._matrix import LinAlgError


def _inputs(x, y, k, axis, check_finite, allow_duplicates=False):
    k = operator.index(k)
    x = _knots(x)
    if k < 0:
        raise ValueError("The spline degree must be nonnegative")
    if any(b < a or (a == b and not allow_duplicates) for a, b in pairwise(x)):
        raise ValueError("Data sites must be in increasing order")
    y, axis = _coefficients(numeric_array(y), axis)
    if y.shape[0] != len(x):
        raise ValueError("The sample axis must match x")
    if check_finite and not all(map(cmath.isfinite, y._flat())):
        raise ValueError("Expected finite samples")
    return x, y, k, axis


def _spline(t, c, k, axis, periodic=False):
    return BSpline.construct_fast(
        floats(t, (len(t),)), c, k, "periodic" if periodic else True, axis
    )


def _condition(side, outer, k):
    if side is None:
        return []
    if isinstance(side, str):
        order = {"clamped": 1, "natural": 2}.get(side)
        if order is None or order > k:
            raise ValueError("Unknown or incompatible boundary condition")
        return [(order, [0.0] * math.prod(outer))]
    result = []
    for order, values in side:
        order = operator.index(order)
        values = numeric_array(values)
        if not 0 <= order <= k or values.shape != outer:
            raise ValueError("Incompatible endpoint derivative")
        result.append((order, list(values._flat())))
    return result


def _not_a_knot(x, k):
    # For even degrees place interior knots at adjacent-site midpoints.
    if k % 2:
        trim = (k + 1) // 2
        inner = x[trim:-trim]
    else:
        trim = k // 2
        inner = [0.5 * a + 0.5 * b for a, b in pairwise(x)][trim:-trim]
    return [x[0]] * (k + 1) + inner + [x[-1]] * (k + 1)


def _periodic_knots(x, k):
    base = x[:-1]
    if k % 2 == 0:
        base = [x[0]] + [0.5 * a + 0.5 * b for a, b in pairwise(base)]
    n = len(base)
    period = x[-1] - x[0]
    t = [base[j % n] + (j // n) * period for j in range(-k, n + k + 1)]
    t[k + n] = x[-1]
    return t


def _periodic(x, y, k, axis):
    t = _periodic_knots(x, k)
    n = len(x) - 1
    # Identify the first and last k coefficients. Folding the resulting
    # ring (0, 1, n-1, 2, n-2, ...) bounds every nonzero's distance from
    # the diagonal by twice its cyclic distance, even for small n.
    order = [i // 2 + 1 if i % 2 else (-i // 2) % n for i in range(n)]
    position = [0] * n
    for i, j in enumerate(order):
        position[j] = i
    center = k // 2
    width = min(n - 1, 2 * (k - center))
    bands = [[0.0] * n for _ in range(2 * width + 1)]
    for i, (start, weights) in enumerate(_rows(x[:-1], t, k, False)):
        r = position[i]
        for j, w in enumerate(weights, start):
            col = position[(j - center) % n]
            bands[width + r - col][col] += w
    outer = y.shape[1:]
    count = math.prod(outer)
    data = _raw(y)
    cols = [[data[i * count + r] for i in order] for r in range(count)]
    _eliminate(bands, width, width, cols)
    values = [
        col[position[(j - center) % n]] for j in range(n + k) for col in cols
    ]
    return _spline(t, _view(values, (n + k,) + outer, y.dtype), k, axis, True)


def _boundary_rows(side, point, t, k):
    for nu, _ in side:
        yield from _rows([point], t, k, False, nu)


def _interpolate(x, y, t, k, axis, left, right):
    n = _validate(t, k)
    if n != len(x) + len(left) + len(right):
        raise ValueError(
            "Number of derivative constraints does not match the knots"
        )
    if x[0] < t[k] or x[-1] > t[n]:
        raise ValueError("Data sites must lie in the spline base interval")
    equations = chain(
        _boundary_rows(left, x[0], t, k),
        _rows(x, t, k, False),
        _boundary_rows(right, x[-1], t, k),
    )
    bands = [[0.0] * n for _ in range(2 * k + 1)]
    for row, (start, weights) in enumerate(equations):
        for j, w in enumerate(weights, start):
            d = k + row - j
            if w:
                if not 0 <= d <= 2 * k:
                    raise LinAlgError(
                        "Sites and knots give a singular collocation matrix"
                    )
                bands[d][j] = w
    outer = y.shape[1:]
    count = math.prod(outer)
    data = _raw(y)
    cols = [
        [v[r] for _, v in left] + data[r::count] + [v[r] for _, v in right]
        for r in range(count)
    ]
    _eliminate(bands, k, k, cols)
    values = list(chain.from_iterable(zip(*cols)))
    dtype = (
        "complex128"
        if y.dtype.kind == "c"
        or any(isinstance(v, complex) for _, a in left + right for v in a)
        else "float64"
    )
    return _spline(t, _view(values, (n,) + outer, dtype), k, axis)


def make_interp_spline(
    x, y, k=3, t=None, bc_type=None, axis=0, check_finite=True
):
    """Interpolate data in a B-spline basis with optional endpoint derivatives."""
    x, y, k, axis = _inputs(x, y, k, axis, check_finite)
    periodic = bc_type == "periodic"
    outer = y.shape[1:]
    if periodic:
        if t is not None:
            raise NotImplementedError(
                "Explicit periodic knots are unsupported"
            )
        width = math.prod(outer)
        data = _raw(y)
        if any(
            not cmath.isclose(
                data[i],
                data[len(data) - width + i],
                rel_tol=1.0e-15,
                abs_tol=1.0e-15,
            )
            for i in range(width)
        ):
            raise ValueError("Periodic endpoints must agree")
        if k >= 2:
            return _periodic(x, y, k, axis)
    if bc_type is None or bc_type == "not-a-knot" or periodic:
        left = right = []
    else:
        if isinstance(bc_type, str):
            first = last = bc_type
        else:
            first, last = bc_type
        left, right = _condition(first, outer, k), _condition(last, outer, k)
    if k <= 1 and not (left or right) and t is None:
        knots = [x[0]] * k + x + [x[-1]]
        return _spline(knots, y, k, axis)
    if t is not None:
        knots = _knots(t)
    elif left or right:
        knots = [x[0]] * k + x + [x[-1]] * k
    else:
        knots = _not_a_knot(x, k)
    return _interpolate(x, y, knots, k, axis, left, right)


def _qr_fit(rows, n, k, y, w):
    # Insert weighted observations one at a time into a banded triangular
    # factor. Ordered sites imply each pivot row ends no later than the
    # incoming row. A rotation therefore never widens the active interval.
    count = math.prod(y.shape[1:])
    data = _raw(y)
    upper = [[0.0] * (k + 1) for _ in range(n)]
    rhs = [[0.0] * count for _ in range(n)]
    for i, (start, weights) in enumerate(rows):
        if not w[i]:
            continue
        row = [v * w[i] for v in weights]
        values = [w[i] * data[i * count + r] for r in range(count)]
        for p, a in enumerate(row):
            if not a:
                continue
            j = start + p
            pivot = upper[j]
            target = rhs[j]
            h = math.hypot(pivot[0], a)
            c, s = pivot[0] / h, a / h
            pivot[0] = h
            for q in range(p + 1, k + 1):
                old, v = pivot[q - p], row[q]
                pivot[q - p] = c * old + s * v
                row[q] = c * v - s * old
            for q, v in enumerate(values):
                old = target[q]
                target[q] = c * old + s * v
                values[q] = c * v - s * old
    for i in reversed(range(n)):
        row = upper[i]
        if not row[0]:
            raise LinAlgError("Rank-deficient spline design")
        for j in range(1, min(n - i, k + 1)):
            for r in range(count):
                rhs[i][r] -= row[j] * rhs[i + j][r]
        for r in range(count):
            rhs[i][r] /= row[0]
    return _view(list(chain.from_iterable(rhs)), (n,) + y.shape[1:], y.dtype)


def _normal_fit(rows, n, k, y, w):
    width = math.prod(y.shape[1:])
    data = _raw(y)
    bands = [[0.0] * n for _ in range(k + 1)]
    rhs = [0.0] * (n * width)
    for i, (start, weights) in enumerate(rows):
        for j, value in enumerate(weights):
            col = start + j
            factor = w[i] * w[i] * value
            for p in range(j, k + 1):
                bands[p - j][col] += factor * weights[p]
            for r in range(width):
                rhs[col * width + r] += factor * data[i * width + r]
    b = _view(rhs, (n, width), y.dtype)
    return solveh_banded(bands, b, lower=True, check_finite=False).reshape(
        (n,) + y.shape[1:]
    )


def make_lsq_spline(
    x, y, t, k=3, w=None, axis=0, check_finite=True, *, method="qr"
):
    """Fit weighted least-squares B-splines with banded QR or normal equations."""
    if method not in ("qr", "norm-eq"):
        raise ValueError("Expected qr or norm-eq")
    x, y, k, axis = _inputs(
        x, y, k, axis, check_finite, allow_duplicates=method == "qr"
    )
    t = _knots(t)
    n = _validate(t, k)
    if len(x) < n or x[0] < t[k] or x[-1] > t[n]:
        raise ValueError("Incompatible spline knots and data sites")
    if w is None:
        w = [1.0] * len(x)
    else:
        w = real_array(w)
        if w.shape != (len(x),):
            raise ValueError("Expected one weight per observation")
        w = list(map(float, w._flat()))
        if check_finite and not all(map(math.isfinite, w)):
            raise ValueError("Expected finite weights")
    fit = _qr_fit if method == "qr" else _normal_fit
    c = fit(_rows(x, t, k, False), n, k, y, w)
    return _spline(t, c, k, axis)
