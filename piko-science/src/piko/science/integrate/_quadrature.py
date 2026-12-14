"""Adaptive quadrature over a real interval."""

import heapq
import math
import operator
import sys
import warnings
from itertools import pairwise

from piko.np._array import _view


class IntegrationWarning(UserWarning):
    """The quadrature could not meet the requested error tolerance."""


# Positive nodes of the 15-point Kronrod rule, with the nested 7-point
# Gauss weights. Reference table https://awsteiner.org/code/o2scl/html/inte.html
_NODES = (
    (0.9914553711208126, 0.022935322010529225, 0.0),
    (0.9491079123427585, 0.06309209262997855, 0.1294849661688697),
    (0.8648644233597691, 0.10479001032225018, 0.0),
    (0.7415311855993945, 0.14065325971552592, 0.27970539148927664),
    (0.5860872354676911, 0.1690047266392679, 0.0),
    (0.4058451513773972, 0.19035057806478542, 0.3818300505051189),
    (0.20778495500789848, 0.20443294007529889, 0.0),
)
_GK15 = (_NODES, 0.20948214108472782, 0.4179591836734694)
# 21-point Kronrod extension of the Gauss-Legendre rule of order 10.
# Nodes and weights tabulated at https://www.netlib.org/quadpack/dqk21.f
_GK21 = (
    (
        (0.9956571630258081, 0.011694638867371874, 0.0),
        (0.9739065285171717, 0.03255816230796473, 0.06667134430868814),
        (0.9301574913557082, 0.054755896574352, 0.0),
        (0.8650633666889845, 0.07503967481091995, 0.1494513491505806),
        (0.7808177265864169, 0.09312545458369761, 0.0),
        (0.6794095682990244, 0.10938715880229764, 0.21908636251598204),
        (0.5627571346686047, 0.12349197626206585, 0.0),
        (0.4333953941292472, 0.13470921731147334, 0.26926671930999635),
        (0.2943928627014602, 0.14277593857706008, 0.0),
        (0.14887433898163122, 0.14773910490133849, 0.29552422471475287),
    ),
    0.1494455540029169,
    0.0,
)
_EPS = sys.float_info.epsilon


def _estimate(f, a, b, rule, level=0):
    nodes, center, gauss = rule
    half = b / 2 - a / 2
    mid = a / 2 + b / 2
    central = f(mid)
    fine = center * central
    coarse = gauss * central
    absolute = abs(fine)
    samples = []
    for node, wk, wg in nodes:
        left, right = f(mid - half * node), f(mid + half * node)
        pair = left + right
        fine += wk * pair
        coarse += wg * pair
        absolute += wk * (abs(left) + abs(right))
        samples.append((left, right, wk))

    # Scale the embedded estimate by the variation over this interval.
    # A roundoff floor prevents a spuriously exact reported error.
    mean = fine / 2
    deviation = center * abs(central - mean)
    for left, right, weight in samples:
        deviation += weight * (abs(left - mean) + abs(right - mean))
    error = abs(fine - coarse)
    if deviation and error:
        error = max(
            8 * error, deviation * min(1.0, 200 * error / deviation) ** 1.5
        )
    error = half * max(error, 50 * _EPS * absolute)
    return -error, a, b, half * fine, level, ()


def _transform(func, a, b, args):
    if math.isfinite(a) and math.isfinite(b):
        return lambda x: float(func(x, *args)), a, b
    # Map the semi-infinite tails to (0, 1). The open quadrature rule
    # never needs the endpoint value at infinity.
    if math.isinf(a) and math.isinf(b):

        def tail(t):
            x = (1 - t) / t
            return (float(func(x, *args)) + float(func(-x, *args))) / (t * t)
    elif math.isinf(a):

        def tail(t):
            return float(func(b - (1 - t) / t, *args)) / (t * t)
    else:

        def tail(t):
            return float(func(a + (1 - t) / t, *args)) / (t * t)

    return tail, 0.0, 1.0


def _tail(areas):
    # For f(x) = x**p g(x), with smooth g, consecutive integrals on
    # [h, 2h] have limiting ratio r = 2**(-p-1) as h is halved. Their
    # ratios are smooth in h. Richardson extrapolation estimates r.
    ratios = [v / u for u, v in pairwise(areas)]
    factor = 2
    while len(ratios) > 1:
        ratios = [b + (b - a) / (factor - 1) for a, b in pairwise(ratios)]
        factor *= 2
    ratio = ratios[0]
    if not 0.02 < ratio < 1:
        return None

    # The unintegrated area has successive terms with factors r, r/2,
    # r/4, ... . Eliminate them from the sequence of partial sums,
    # measured relative to the most recent sum to avoid cancellation.
    partial = [0.0]
    for v in reversed(areas):
        partial.append(partial[-1] - v)
    factor = ratio
    while len(partial) > 1:
        partial = [
            b + (b - a) * factor / (1 - factor) for b, a in pairwise(partial)
        ]
        factor *= 0.5
    return partial[0], ratio


def _accelerate(parent, child, other, area, epsabs, epsrel):
    # Track completed intervals on successive bisections towards the
    # same endpoint. Their nodes stay far enough from a singularity
    # that rounding a node by one ulp has little effect on its value.
    negative, a, b, value, level, _ = child
    if negative > 0.05 * parent[0] or other[0] < 0.001 * negative:
        return child
    endpoint = a if a == parent[1] else b
    history = parent[5]
    areas = history[1:] if history and history[0] == endpoint else ()
    areas = (*areas[-6:], other[3])
    pending = negative, a, b, value, level, (endpoint, *areas)
    if len(areas) < 7 or not all(areas):
        return pending
    if not all(0.01 < v / u < 1.1 for u, v in pairwise(areas)):
        return pending
    estimates = [_tail(areas[i:]) for i in range(3)]
    if None in estimates:
        return pending
    estimate, ratio = estimates[0]
    # A smooth sequence outside the unresolved interval can hide a
    # jump inside it. Check the predicted error against the change in
    # the actual quadrature when the parent was bisected.
    change = (value - parent[3]) + other[3]
    predicted = (estimate - value) * (1 - ratio) / ratio
    if abs(change - predicted) > 0.05 * abs(predicted):
        return pending
    # Require consistent estimates from three overlapping histories and
    # account for amplification when the decay ratio is close to one.
    spread = max(abs(estimate - y) for y, _ in estimates[1:])
    floor = 50 * _EPS * (abs(value) + abs(estimate)) / (1 - ratio) ** 2
    error = max(8 * spread, floor)
    tolerance = max(epsabs, epsrel * abs(area + estimate - value))
    if error > min(tolerance / 2, -negative * 0.01):
        return pending
    return -error, a, b, estimate, level, ()


def _diagnostics(intervals, limit, edges, neval, points):
    # Only the first 'last' entries of the work arrays describe active
    # intervals. Zero unused slots so repeated runs are deterministic.
    def array(values, dtype="float64"):
        data = list(values)
        data.extend([0 if dtype == "int32" else 0.0] * (limit - len(data)))
        return _view(data, (limit,), dtype)

    order = sorted(range(len(intervals)), key=lambda i: intervals[i][0])
    info = {
        "neval": neval,
        "last": len(intervals),
        "iord": array(order, "int32"),
        "alist": array(s[1] for s in intervals),
        "blist": array(s[2] for s in intervals),
        "rlist": array(s[3] for s in intervals),
        "elist": array(-s[0] for s in intervals),
    }
    if points is not None:
        info["pts"] = _view(edges, (len(edges),), "float64")
        info["level"] = array((s[4] for s in intervals), "int32")
        # No initial intervals receive artificially inflated errors.
        info["ndin"] = _view([0] * len(edges), (len(edges),), "int32")
    return info


def _complex(func, a, b, args, full, epsabs, epsrel, limit, points):
    if points is not None:
        points = tuple(points)
    options = (a, b, args, full, epsabs, epsrel, limit, points)
    real = quad(lambda x, *p: complex(func(x, *p)).real, *options)
    imag = quad(lambda x, *p: complex(func(x, *p)).imag, *options)
    result = complex(real[0], imag[0]), complex(real[1], imag[1])
    if not full:
        return result
    return (*result, {"real": real[2:], "imag": imag[2:]})


def quad(
    func,
    a,
    b,
    args=(),
    full_output=0,
    epsabs=1.49e-8,
    epsrel=1.49e-8,
    limit=50,
    points=None,
    weight=None,
    wvar=None,
    wopts=None,
    maxp1=50,
    limlst=50,
    complex_func=False,
):
    """Integrate a scalar function with adaptive Gauss-Kronrod quadrature.

    Returns the integral and an estimated absolute error. Supply known
    interior discontinuities via points for finite intervals. Set complex_func
    to integrate real and imaginary parts separately. Full output includes
    subdivision details and returns any warning as a message.
    """
    if (
        weight is not None
        or wvar is not None
        or wopts is not None
        or maxp1 != 50
        or limlst != 50
    ):
        raise NotImplementedError("Only unweighted integrals are supported")
    if complex_func:
        return _complex(
            func, a, b, args, full_output, epsabs, epsrel, limit, points
        )
    a, b = float(a), float(b)
    limit = operator.index(limit)
    if limit < 1 or (epsabs <= 0 and epsrel < 50 * _EPS):
        raise ValueError("Invalid subdivision limit or error tolerances")
    if math.isnan(a) or math.isnan(b) or (a == b and math.isinf(a)):
        raise ValueError("Invalid integration bounds")
    if not isinstance(args, tuple):
        args = (args,)
    sign = 1.0
    if a > b:
        a, b, sign = b, a, -1.0
    if points is not None and not (math.isfinite(a) and math.isfinite(b)):
        raise ValueError("Breakpoints require finite bounds")
    finite = math.isfinite(a) and math.isfinite(b)
    rule = _GK21 if finite else _GK15
    calls = 21 if finite else 30 if math.isinf(a) and math.isinf(b) else 15
    f, a, b = _transform(func, a, b, args)
    interior = (
        []
        if points is None
        else sorted({float(p) for p in points if a < p < b})
    )
    if len(interior) >= limit:
        raise ValueError("Too many breakpoints for the subdivision limit")
    edges = [a, *interior, b]
    intervals = [_estimate(f, u, v, rule) for u, v in pairwise(edges)]
    heapq.heapify(intervals)
    area = math.fsum(s[3] for s in intervals)
    error = -math.fsum(s[0] for s in intervals)
    message = None
    while error > max(epsabs, epsrel * abs(area)):
        if len(intervals) >= limit:
            message = "Maximum number of subdivisions reached"
            break
        parent = intervals[0]
        negative, left, right, old, level, _ = parent
        mid = left / 2 + right / 2
        # A rule with a rounded endpoint would evaluate a possibly
        # singular boundary. Stop while all its nodes are still interior.
        nearest = (right / 2 - left / 2) * (1 - rule[0][0][0]) / 2
        if left + nearest == left or right - nearest == right:
            message = "Subdivision stopped at machine precision"
            break
        first = _estimate(f, left, mid, rule, level + 1)
        second = _estimate(f, mid, right, rule, level + 1)
        if first[0] > second[0]:
            first, second = second, first
        first = _accelerate(parent, first, second, area, epsabs, epsrel)
        heapq.heapreplace(intervals, first)
        heapq.heappush(intervals, second)
        area += first[3] + second[3] - old
        error += negative - first[0] - second[0]
    if not (math.isfinite(area) and math.isfinite(error)):
        message = "Nonfinite quadrature result"
    result = (
        sign * math.fsum(s[3] for s in intervals),
        -math.fsum(s[0] for s in intervals),
    )
    if full_output:
        neval = calls * (2 * len(intervals) - len(edges) + 1)
        info = _diagnostics(intervals, limit, edges, neval, points)
        if message:
            return *result, info, message
        return *result, info
    if message:
        warnings.warn(message, IntegrationWarning, stacklevel=2)
    return result
