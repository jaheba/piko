"""Vector validation and finite differences restricted to feasible points."""

import sys

from piko.science._axis import real_array


def vector(value, name):
    a = real_array(value)
    if a.ndim > 1 or not a.size:
        raise ValueError(f"{name} must be a nonempty vector")
    return list(map(float, a._flat()))


def parameters(value, n, name):
    a = real_array(value)
    if a.ndim == 0:
        return [float(a.item())] * n
    if a.shape != (n,):
        raise ValueError(f"Expected a scalar or one {name} per parameter")
    return list(map(float, a._flat()))


def limits(bounds, n):
    lower, upper = bounds
    low = parameters(lower, n, "lower bound")
    high = parameters(upper, n, "upper bound")
    if any(not a < b for a, b in zip(low, high)):
        raise ValueError(
            "Each lower bound must be strictly below its upper bound"
        )
    return low, high


def differences(fun, x, values, method, relative, low, high, *, absolute=None):
    """Return Jacobian columns using feasible two- or three-point stencils."""
    central = method == "3-point"
    default = sys.float_info.epsilon ** (1 / 3 if central else 0.5)
    columns = []
    for i, base in enumerate(x):

        def at(point, index=i):
            trial = x.copy()
            trial[index] = point
            result = fun(trial)
            if len(result) != len(values):
                raise ValueError(
                    "Function output length changed during differentiation"
                )
            return result

        step = abs(base * relative[i]) if relative else 0.0
        sign = -1 if base < 0 else 1
        if absolute is not None and base + absolute[i] != base:
            step = abs(absolute[i])
            sign = -1 if absolute[i] < 0 else 1
        if base + step == base:
            step = default * max(1.0, abs(base))
        left, right = base - low[i], high[i] - base
        if not left and not right:
            columns.append([0.0] * len(values))
            continue
        if central and min(left, right) >= step:
            plus, minus = base + step, base - step
            slope = [
                (a - b) / (plus - minus) for a, b in zip(at(plus), at(minus))
            ]
        else:
            if central or step > (left if sign < 0 else right):
                sign = 1 if right >= left else -1
            count = 2 if central else 1
            step = sign * min(step, (right if sign > 0 else left) / count)
            near = min(high[i], max(low[i], base + step))
            if near == base:
                raise ValueError(
                    "Bounds too narrow for numerical differentiation"
                )
            first = at(near)
            if central:
                # One-sided quadratic interpolation next to a bound.
                far = min(high[i], max(low[i], base + 2 * step))
                second = at(far)
                slope = [
                    (4 * (a - v) - (b - v)) / (far - base)
                    for v, a, b in zip(values, first, second)
                ]
            else:
                slope = [
                    (a - v) / (near - base) for v, a in zip(values, first)
                ]
        columns.append(slope)
    return columns
