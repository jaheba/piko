"""Separable B-spline coefficient filters for image interpolation."""

import math
import operator

from piko.science._axis import numeric_array
from piko.science.ndimage._core import dimensions, mode_name, passes, target

from piko import np

# Roots inside the unit circle of the sampled cardinal B-spline kernels.
_POLES = {
    2: (-0.1715728752538099024,),
    3: (-0.2679491924311227065,),
    4: (-0.3613412259002201771, -0.01372542929733912136),
    5: (-0.4305753470999737919, -0.04309628820326465382),
}


def degree(order):
    order = operator.index(order)
    if not 0 <= order <= 5:
        raise RuntimeError("Spline order not supported")
    return order


def _initial(values, z, mode):
    # Sum the causal response over one period of the left extension,
    # then account for earlier periods by a geometric series. The tails
    # of long rows decay below double precision in at most 48 samples.
    n = len(values)
    if mode == "grid-wrap":
        period = n
    elif mode == "reflect":
        period = 2 * n
    else:
        period = 2 * (n - 1)
    total = values[0]
    factor = z
    for i in range(1, min(48, period)):
        if mode == "grid-wrap":
            j = n - i
        elif mode == "reflect":
            j = i - 1 if i <= n else period - i
        else:
            j = i if i < n else period - i
        total += factor * values[j]
        factor *= z
    return total / (1 - z**period)


def _coefficients(row, order, mode):
    if len(row) < 2 or order < 2:
        return row
    poles = _POLES[order]
    gain = math.prod((1 - z) * (1 - 1 / z) for z in poles)
    data = [v * gain for v in row]
    n = len(data)
    for z in poles:
        data[0] = _initial(data, z, mode)
        for i in range(1, n):
            data[i] += z * data[i - 1]
        if mode == "reflect":
            data[-1] *= z / (z - 1)
        elif mode == "grid-wrap":
            total = data[-1]
            factor = z
            for i in range(min(n - 1, 48)):
                total += factor * data[i]
                factor *= z
            data[-1] = -z * total / (1 - z**n)
        else:
            data[-1] = z * (z * data[-2] + data[-1]) / (z * z - 1)
        for i in range(n - 2, -1, -1):
            data[i] = z * (data[i + 1] - data[i])
    return data


def _filter(a, order, axes, output, mode):
    mode_name(mode)
    if mode in ("nearest", "grid-mirror"):
        mode = "reflect"
    dtype = target(a, output)
    return passes(
        a,
        axes,
        dtype,
        output,
        [lambda row: _coefficients(row, order, mode)] * len(axes),
    )


def spline_filter1d(input, order=3, axis=-1, output=np.float64, mode="mirror"):
    """Compute one-dimensional spline coefficients for orders zero to five."""
    a = numeric_array(input)
    return _filter(a, degree(order), dimensions((axis,), a.ndim), output, mode)


def spline_filter(input, order=3, output=np.float64, mode="mirror"):
    """Compute multidimensional B-spline coefficients for orders two to five."""
    a = numeric_array(input)
    if degree(order) < 2:
        raise RuntimeError("Spline order not supported")
    return _filter(a, order, tuple(range(a.ndim)), output, mode)
