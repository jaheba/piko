"""Evaluate the action of an exponential using short Taylor steps."""

import cmath
import math
import operator
import warnings
from collections.abc import Callable
from random import Random
from typing import NamedTuple

from piko.np._array import _result
from piko.np._dtype import _promote
from piko.science._axis import Vectors, numeric_array
from piko.science.sparse._arithmetic import _arrays, _canonical, matvec
from piko.science.sparse._arrays import issparse
from piko.science.sparse._operator import aslinearoperator, kernel


class _Action(NamedTuple):
    apply: Callable
    shift: complex
    bound: float
    minimum: int = 1


def _power_bound(magnitude, sums):
    # ||A^k||_inf <= max(|A|^k @ ones), without forming any powers.
    # Every k >= 6 is a sum of threes and fours. Bounding both powers
    # therefore controls the tail even when ||A|| greatly overestimates
    # its growth (e.g. triangular matrices with a huge superdiagonal).
    bound = max(sums)
    if not math.isfinite(bound):
        raise ValueError("Expected finite matrix entries")
    if bound == 0:
        return 0
    scale = math.log(bound)
    radii = []
    for k in (2, 3, 4):
        sums = magnitude([v / bound for v in sums])
        bound = max(sums)
        if not bound:
            return 0.0
        scale += math.log(bound)
        if k >= 3:
            radii.append(math.exp(scale / k))
    return max(radii)


def _tridiagonal(idx, ptr, values, n):
    # A common diffusion stencil loses its entire diagonal after shifting.
    # Extract the two contiguous bands once for the repeated products.
    if len(idx) != 3 * n - 2:
        return None
    if not all(ptr[i] == 3 * i - 1 for i in range(1, n)):
        return None
    if not all(
        idx[3 * i + 1] == i + 1 and idx[3 * i + 2] == i for i in range(n - 1)
    ):
        return None
    lower, upper = values[2::3], values[1::3]
    interior = upper[1:]

    def apply(x):
        middle = [
            a * v + b * w for a, v, b, w in zip(lower, x, interior, x[2:])
        ]
        return [upper[0] * x[1], *middle, lower[-1] * x[-2]]

    return apply


def _mean(values):
    return sum(values) / len(values)


def _sparse(a, shift, duration):
    # Subtract the mean diagonal before any products, so a large scalar
    # multiple of the identity does not obscure small off-diagonal entries.
    idx, ptr, values = _arrays(_canonical(a, "csr"))
    n = len(ptr) - 1
    diagonal = [0.0] * n
    positions = [-1] * n
    radii = [0.0] * n
    for i in range(n):
        for k in range(ptr[i], ptr[i + 1]):
            if idx[k] == i:
                diagonal[i] = values[k]
                positions[i] = k
            else:
                radii[i] += abs(values[k])
    if not any(radii):
        return diagonal
    if shift is None:
        shift = _mean(diagonal)
    sums = [r + abs(d - shift) for r, d in zip(radii, diagonal)]
    bound = max(sums)
    if (
        bound * duration <= 8
        and all(d == shift for d in diagonal)
        and -1 not in positions
    ):
        fast = _tridiagonal(idx, ptr, values, n)
        if fast is not None:
            return _Action(fast, shift, bound)

    shifted = values.copy() if shift else values
    missing = []
    if shift:
        for i, k in enumerate(positions):
            if k >= 0:
                shifted[k] -= shift
            else:
                missing.append(i)

    def apply(x):
        y = matvec((idx, ptr, shifted), x)
        for i in missing:
            y[i] -= shift * x[i]
        return y

    if bound * duration <= 8:
        return _Action(apply, shift, bound)
    absolute = list(map(abs, shifted))

    def magnitude(x):
        y = matvec((idx, ptr, absolute), x)
        for i in missing:
            y[i] += abs(shift) * x[i]
        return y

    return _Action(apply, shift, _power_bound(magnitude, sums), 6)


def _dense(a, shift, duration):
    rows = a.tolist()
    diagonal = [row[i] for i, row in enumerate(rows)]
    if not any(
        v for i, row in enumerate(rows) for j, v in enumerate(row) if i != j
    ):
        return diagonal
    if shift is None:
        shift = _mean(diagonal)
    for i, row in enumerate(rows):
        row[i] -= shift
    sums = [sum(map(abs, row)) for row in rows]

    def apply(x):
        return [math.sumprod(r, x) for r in rows]

    if max(sums) * duration <= 8:
        return _Action(apply, shift, max(sums))
    absolute = [list(map(abs, row)) for row in rows]

    def magnitude(x):
        return [math.sumprod(r, x) for r in absolute]

    return _Action(apply, shift, _power_bound(magnitude, sums), 6)


def _callback(op, dtype, shift):
    # A deterministic sign probe estimates the scale without needing an
    # adjoint. A trial series is rejected if the estimate was too small.
    mv = kernel(op, dtype)
    n = op.shape[0]
    rng = Random(0)
    signs = [1 if rng.getrandbits(1) else -1 for _ in range(n)]
    sample = mv(signs)
    if shift is None:
        warnings.warn(
            "Estimating the trace of a LinearOperator. Supply traceA for a more reliable shift.",
            UserWarning,
            stacklevel=3,
        )
        shift = math.sumprod(signs, sample) / n
    bound = max(abs(v - shift * s) for v, s in zip(sample, signs))

    def apply(x):
        y = mv(x)
        if shift:
            return [v - shift * z for v, z in zip(y, x)]
        return y

    return _Action(apply, shift, bound, 6)


def _exp(z):
    try:
        return cmath.exp(z) if isinstance(z, complex) else math.exp(z)
    except OverflowError:
        return math.inf


def _scale(x, z):
    if not z:
        return x
    c = _exp(z)
    return [c * v if v else v for v in x]


def _series(plan, x, dt, retain):
    # Taylor action recurrence of Al-Mohy and Higham (2011). Use two
    # consecutive small terms, since a single product can be nearly zero
    # for a nonnormal operator. Retain coefficients only for dense output.
    previous = initial = max(map(abs, x))
    total = term = x
    coeffs = []
    for k in range(1, 41):
        weight = dt / k
        term = [weight * v for v in plan.apply(term)]
        size = max(map(abs, term))
        if not math.isfinite(size):
            return None
        if not size:
            return total, coeffs
        if retain:
            coeffs.append(term)
        total = [v + w for v, w in zip(total, term)]
        # Defer scanning the partial sum until the terms are small.
        if (
            k >= plan.minimum
            and size <= 1e-14 * initial
            and previous + size <= 1.11e-16 * max(map(abs, total))
        ):
            return total, coeffs
        previous = size
    return None


def _interior(x, coeffs, fraction):
    if not coeffs:
        return x
    value = coeffs[-1]
    for i in range(len(coeffs) - 2, -2, -1):
        row = coeffs[i] if i >= 0 else x
        value = [v + fraction * w for v, w in zip(row, value)]
    return value


def _advance(plan, x, targets, sign, save):
    shift, bound = plan.shift, plan.bound
    end = targets[-1][0]
    # Keep cancellation modest, even for dissipative modes.
    steps = max(1, math.ceil(end * bound / 2))
    if steps > 1_000_000:
        raise ValueError("The exponential requires too many scaling steps")
    width = end / steps
    now = index = 0
    while index < len(targets):
        stop = min(end, now + width)
        if end - stop <= 4 * math.ulp(end):
            stop = end
        dt = stop - now
        if dt <= 0:
            raise ArithmeticError("Cannot resolve exponential time step")
        result = _series(plan, x, sign * dt, targets[index][0] < stop)
        if result is None:
            width /= 2
            if width < end / 1_000_000:
                raise ArithmeticError("Exponential series did not converge")
            continue
        endpoint, coeffs = result
        next_x = _scale(endpoint, sign * dt * shift)
        while index < len(targets) and targets[index][0] <= stop:
            target, i = targets[index]
            if target == stop:
                save(i, next_x)
            else:
                y = _interior(x, coeffs, (target - now) / dt)
                save(i, _scale(y, sign * (target - now) * shift))
            index += 1
        now, x = stop, next_x


def _times(start, stop, num, endpoint):
    if start is stop is num is endpoint is None:
        return [1.0], ()
    if start is None or stop is None:
        raise TypeError("Both start and stop are required")
    start, stop = float(start), float(stop)
    num = 50 if num is None else operator.index(num)
    if num < 2:
        raise ValueError("At least two time points are required")
    if not math.isfinite(stop - start):
        raise ValueError("Expected finite time bounds")
    endpoint = True if endpoint is None else bool(endpoint)
    step = (stop - start) / (num - int(endpoint))
    times = [start + i * step for i in range(num)]
    if endpoint:
        times[-1] = stop
    return times, (num,)


def expm_multiply(
    A, B, start=None, stop=None, num=None, endpoint=None, traceA=None
):
    """Apply exp(t A) to a vector or matrix for one time or an evenly spaced grid."""
    op = aslinearoperator(A)
    n, m = op.shape
    if n != m or not n:
        raise ValueError("Expected a nonempty square operator")
    b = B.toarray() if issparse(B) else numeric_array(B)
    if b.ndim not in (1, 2) or b.shape[0] != n:
        raise ValueError("Expected a vector or matrix with matching row count")
    times, prefix = _times(start, stop, num, endpoint)
    dtype = _promote(
        _promote(op.dtype, b.dtype), "float64" if prefix else "float32"
    )
    if op.dtype.kind in "biu":
        dtype = _promote(dtype, "float64")
    shift = None if traceA is None else numeric_array(traceA).item() / n
    if shift is not None and not cmath.isfinite(shift):
        raise ValueError("Expected a finite trace")
    if isinstance(shift, complex) and not dtype.startswith("complex"):
        if shift.imag:
            raise ValueError("Expected a real trace for a real matrix")
        shift = shift.real
    if op._array is None:
        plan = _callback(op, dtype, shift)
    elif issparse(op._array):
        plan = _sparse(op._array, shift, max(map(abs, times)))
    else:
        plan = _dense(op._array, shift, max(map(abs, times)))

    width = b.shape[1] if b.ndim == 2 else 1
    output = [0.0] * (len(times) * b.size)
    groups = [
        (s, sorted((s * t, i) for i, t in enumerate(times) if s * t > 0))
        for s in (-1, 1)
    ]
    # Propagate away from zero in each direction. Stepping backwards from
    # a later output could amplify roundoff or lose an underflowed mode.
    for j, col in enumerate(Vectors.along(b, 0)):
        x = list(map(complex if dtype.startswith("complex") else float, col))

        def save(i, values, column=j):
            start = i * b.size + column
            output[start : (i + 1) * b.size : width] = values

        if isinstance(plan, list):
            for i, t in enumerate(times):
                save(i, [_exp(t * d) * v if v else v for d, v in zip(plan, x)])
        else:
            for i, t in enumerate(times):
                if not t:
                    save(i, x)
            for sign, targets in groups:
                if targets:
                    _advance(plan, x, targets, sign, save)
    return _result(output, prefix + b.shape, dtype)
