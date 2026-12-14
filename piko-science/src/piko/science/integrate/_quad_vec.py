"""Adaptive vector quadrature with one mesh shared by all components."""

import heapq
import math
import sys
from collections import OrderedDict
from itertools import pairwise
from types import SimpleNamespace

from piko.np._array import _result, _view
from piko.science._axis import numeric_array
from piko.science.integrate._quadrature import _EPS, _GK15, _GK21


class _Integrand:
    def __init__(self, func, args, norm):
        self.func = func
        self.args = args if isinstance(args, tuple) else (args,)
        self.shape = None
        self.dtype = "float64"
        self.neval = 0
        if norm in ("2", None):
            self.norm = _euclidean
        elif norm == "max":
            self.norm = _maximum
        elif callable(norm):
            self.norm = lambda x: float(norm(self.result(x)))
        else:
            raise ValueError("Expected norm '2', 'max' or a callable")

    def __call__(self, x):
        self.neval += 1
        value = self.func(x, *self.args)
        if isinstance(value, (int, float, complex)):
            shape = ()
            row = [value]
            is_complex = isinstance(value, complex)
        else:
            a = numeric_array(value)
            shape = a.shape
            row = list(a._flat())
            is_complex = a.dtype.kind == "c"
        if self.shape is None:
            self.shape = shape
        elif shape != self.shape:
            raise ValueError("The integrand returned inconsistent shapes")
        if is_complex:
            self.dtype = "complex128"
        return row

    def result(self, row):
        return _result(row, self.shape, self.dtype)


def _euclidean(values):
    return math.hypot(*map(abs, values))


def _maximum(values):
    return max(map(abs, values), default=0.0)


def _domain(f, a, b, points):
    interior = (
        [] if points is None else [float(x) for x in points if a < x < b]
    )
    if math.isfinite(a) and math.isfinite(b):
        return f, [a, *sorted(set(interior)), b]
    # Open rules never sample t=0. For the whole line split there and
    # retain both tails separately so unlike components adapt independently.
    if math.isinf(a) and math.isinf(b):

        def tail(t):
            x = (1 - abs(t)) / t
            return [v / (t * t) for v in f(x)]

        edges = {-1.0, 0.0, 1.0}
        edges.update(math.copysign(1 / (1 + abs(x)), x) for x in interior)
    else:
        origin, direction = (a, 1) if math.isinf(b) else (b, -1)

        def tail(t):
            x = origin + direction * (1 - t) / t
            return [v / (t * t) for v in f(x)]

        edges = {0.0, 1.0}
        edges.update(1 / (1 + abs(x - origin)) for x in interior)
    return tail, sorted(edges)


def _kronrod(f, norm, rule):
    nodes, center, gauss = rule
    fine = (center, *(w for _, w, _ in nodes for _ in range(2)))
    coarse = (gauss, *(w for _, _, w in nodes for _ in range(2)))

    def evaluate(a, b):
        mid, half = a / 2 + b / 2, b / 2 - a / 2
        samples = [f(mid)]
        for node, _, _ in nodes:
            offset = half * node
            samples.append(f(mid - offset))
            samples.append(f(mid + offset))

        # Transpose once. Each dot product uses the same fixed weights.
        values, differences, magnitudes, deviations = [], [], [], []
        for column in zip(*samples, strict=True):
            high = math.sumprod(fine, column)
            low = math.sumprod(coarse, column)
            values.append(half * high)
            differences.append(high - low)
            magnitudes.append(math.sumprod(fine, map(abs, column)))
            mean = high / 2
            deviations.append(
                math.sumprod(fine, (abs(v - mean) for v in column))
            )

        error, variation = norm(differences), norm(deviations)
        if variation and error:
            error = max(
                error, variation * min(1.0, 200 * error / variation) ** 1.5
            )
        floor = 50 * _EPS * half * norm(magnitudes)
        return values, max(half * error, floor), floor

    return evaluate


def _trapezoid(f, norm):
    def evaluate(a, b):
        left, mid, right = f(a), f(a / 2 + b / 2), f(b)
        scale = (b - a) / 4
        totals, differences = [], []
        for u, v, w in zip(left, mid, right):
            totals.append(scale * (u + 2 * v + w))
            differences.append(scale * (u + w - 2 * v))
        floor = _EPS * abs(scale) * (norm(left) + 2 * norm(mid) + norm(right))
        return totals, max(norm(differences) / 3, floor), floor

    return evaluate


class _Mesh:
    """Keep only interval priorities in the heap. Evicted values can be recomputed."""

    def __init__(self, evaluate, cache_size):
        self.evaluate = evaluate
        self.heap = []
        self.cache = OrderedDict()
        self.cache_size = cache_size
        self.usage = 0
        self.error = 0.0
        self.roundoff = 0.0

    def insert(self, a, b):
        values, error, floor = self.evaluate(a, b)
        self.error += error
        self.roundoff += floor
        heapq.heappush(self.heap, (-error, a, b))
        size = sys.getsizeof(values) + sum(map(sys.getsizeof, values))
        if size <= self.cache_size:
            while self.usage + size > self.cache_size:
                _, (_, used) = self.cache.popitem(last=False)
                self.usage -= used
            self.cache[a, b] = values, size
            self.usage += size
        return values

    def split(self, total):
        negative, a, b = heapq.heappop(self.heap)
        mid = a / 2 + b / 2
        self.error += negative
        if (a, b) in self.cache:
            old, size = self.cache.pop((a, b))
            self.usage -= size
        else:
            old = self.evaluate(a, b)[0]
        left, right = self.insert(a, mid), self.insert(mid, b)
        return [
            v + ((l + r) - u) for v, u, l, r in zip(total, old, left, right)
        ]

    def diagnostics(self, integrand, sign, status):
        messages = (
            "Target precision reached.",
            "Target precision not reached.",
            "Target precision could not be reached due to rounding error.",
            "Non-finite values encountered.",
        )
        edges, areas, errors = [], [], []
        for negative, a, b in self.heap:
            edges.extend((a, b) if sign > 0 else (b, a))
            item = self.cache.get((a, b))
            if item is None:
                areas.extend([math.nan] * math.prod(integrand.shape))
            else:
                areas.extend(sign * v for v in item[0])
            errors.append(-negative)
        n = len(errors)
        return SimpleNamespace(
            neval=integrand.neval,
            success=status == 0,
            status=status,
            message=messages[status],
            intervals=_view(edges, (n, 2), "float64"),
            integrals=_result(areas, (n, *integrand.shape), integrand.dtype),
            errors=_view(errors, (n,), "float64"),
        )


def quad_vec(
    f,
    a,
    b,
    epsabs=1e-200,
    epsrel=1e-8,
    norm="2",
    cache_size=1e8,
    limit=10000,
    workers=1,
    points=None,
    quadrature=None,
    full_output=False,
    *,
    args=(),
):
    """Integrate a scalar or fixed-shape array on a shared adaptive mesh."""
    a, b = float(a), float(b)
    if math.isnan(a) or math.isnan(b) or (math.isinf(a) and a == b):
        raise ValueError("Invalid integration bounds")
    if workers != 1:
        raise NotImplementedError("Only serial quadrature is supported")
    if not limit >= 1 or not cache_size >= 0:
        raise ValueError("Expected positive limit and nonnegative cache size")
    sign = 1.0
    if a > b:
        a, b, sign = b, a, -1.0
    integrand = _Integrand(f, args, norm)
    call, edges = _domain(integrand, a, b, points)
    finite = math.isfinite(a) and math.isfinite(b)
    if quadrature is None:
        quadrature = "gk21" if finite else "gk15"
    if quadrature in ("gk15", "gk21"):
        evaluate = _kronrod(
            call, integrand.norm, _GK15 if quadrature == "gk15" else _GK21
        )
    elif quadrature == "trapezoid" and finite:
        evaluate = _trapezoid(call, integrand.norm)
    else:
        raise ValueError(
            "Expected gk15, gk21, or trapezoid on a finite interval"
        )

    mesh = _Mesh(evaluate, cache_size)
    total = None
    for left, right in pairwise(edges):
        part = mesh.insert(left, right)
        total = part if total is None else [v + w for v, w in zip(total, part)]
    status = 1
    while len(mesh.heap) < limit:
        _, left, right = mesh.heap[0]
        if left / 2 + right / 2 in (left, right):
            status = 0 if left == right else 2
            break
        total = mesh.split(total)
        magnitude = integrand.norm(total)
        if not math.isfinite(mesh.error) or not math.isfinite(magnitude):
            status = 3
            break
        if mesh.error <= max(epsabs, epsrel * magnitude) / 8:
            status = 0
            break
        if mesh.error <= mesh.roundoff:
            status = 2
            break
    value = integrand.result([sign * v for v in total])
    error = mesh.error + mesh.roundoff
    if not full_output:
        return value, error
    return value, error, mesh.diagnostics(integrand, sign, status)
