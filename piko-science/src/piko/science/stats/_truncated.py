"""Normal law conditioned on a standardized interval."""

import math
from functools import lru_cache

from piko.science._special import _erfcx, _log_ndtr, _ndtri_exp
from piko.science.stats._distributions import _Continuous, _Frozen
from piko.science.stats._location import _exp

_ROOT_TWO = math.sqrt(2)
_HALF_AREA = math.sqrt(math.pi / 2)


def _mode(a, b):
    return max(a, min(b, 0.0))


def _drop(x, mode):
    # Difference of quadratic exponents around the most likely point.
    return (x - mode) * (x / 2 + mode / 2)


def _narrow_area(a, width):
    # Average unnormalized density over a short interval, relative to
    # the density at its left edge. The exponent varies by at most 1/4.
    from piko.science.integrate._sampled import _gauss_legendre

    nodes, weights = _gauss_legendre(8)
    total = 0.0
    for node, weight in zip(nodes, weights, strict=True):
        t = width * ((node + 1) / 2)
        total += weight * math.exp(-t * (a + t / 2))
    return total / 2


def _log_area(a, b):
    """Log area under the Gaussian scaled to unit height on [a,b]."""
    if b <= 0:
        a, b = -b, -a
    if a < 0:
        return math.log(
            _HALF_AREA * (math.erf(b / _ROOT_TWO) - math.erf(a / _ROOT_TWO))
        )
    width = b - a
    drop = _drop(b, a)
    if drop < 0.25:
        return math.log(width) + math.log(_narrow_area(a, width))
    area = _erfcx(a / _ROOT_TWO)
    if drop < 38:
        area -= math.exp(-drop) * _erfcx(b / _ROOT_TWO)
    return math.log(_HALF_AREA * area)


@lru_cache(maxsize=256)
def _normalization(a, b):
    return _mode(a, b), _log_area(a, b)


def _log_tail(a, b, x, upper):
    mode, total = _normalization(a, b)
    lo, hi = (x, b) if upper else (a, x)
    return _log_area(lo, hi) - total - _drop(_mode(lo, hi), mode)


def _narrow_quantile(p, a, b):
    # Solve on [0,1] so absolute error scales with the interval width.
    width = b - a
    total = _narrow_area(a, width)
    u = p
    for _ in range(5):
        d = u * width
        step = (u * _narrow_area(a, d) - p * total) * math.exp(d * (a + d / 2))
        u -= step
        if abs(step) <= 1e-16 * u:
            break
    return a + width * u


def _inverse(p, a, b):
    if abs(a) == b and p == 0.5:
        return 0.0
    if (b - a) * max(abs(a), abs(b)) < 0.25:
        return _narrow_quantile(p, a, b)
    # Interpolate endpoints in log space on the side where the normal
    # probability is small. Reflect right tails without forming 1-p.
    reflect = a >= 0 or (b > 0 and p > 0.5)
    if reflect:
        lo = _log_ndtr(-a) + math.log1p(-p)
        hi = _log_ndtr(-b) + math.log(p)
    else:
        lo = _log_ndtr(a) + math.log1p(-p)
        hi = _log_ndtr(b) + math.log(p)
    high, low = max(lo, hi), min(lo, hi)
    if high == -math.inf:
        return _mode(a, b)
    z = _ndtri_exp(high + math.log1p(math.exp(low - high)))
    return min(b, max(a, -z if reflect else z))


@lru_cache(maxsize=128)
def _summary(a, b):
    # Integrate centered powers in local coordinates. Endpoint recurrences
    # lose all precision for narrow intervals and remote tails. Keep the
    # quadrature domain finite by dropping density below exp(-60) of peak.
    from piko.science.integrate._sampled import _gauss_legendre

    mode, log_area = _normalization(a, b)
    radius = 60 / (math.hypot(abs(mode), math.sqrt(120)) / 2 + abs(mode) / 2)
    lo, hi = max(a - mode, -radius), min(b - mode, radius)
    span = hi - lo
    nodes, weights = _gauss_legendre(16)
    points = []
    masses = []
    panels = max(1, math.ceil(span * (1 + abs(mode)) / 6))
    for k in range(panels):
        for x, w in zip(nodes, weights, strict=True):
            u = (k + (x + 1) * 0.5) / panels
            t = lo + u * span
            points.append(u)
            masses.append(w * math.exp(-t * (mode + t / 2)))
    total = math.fsum(masses)
    center = math.sumprod(points, masses) / total
    delta = [x - center for x in points]
    powers = [x * x for x in delta]
    var = math.sumprod(powers, masses) / total
    skew = math.fsum(
        w * x * y for w, x, y in zip(masses, delta, powers, strict=True)
    ) / (total * var**1.5)
    kurt = (
        math.fsum(w * y * y for w, y in zip(masses, powers, strict=True))
        / (total * var * var)
        - 3
    )
    mean_shift = lo + span * center
    if a == -b:
        skew = mean_shift = 0.0
    sd = span * math.sqrt(var)
    entropy = log_area + mean_shift * (mode + mean_shift / 2) + sd * sd / 2
    return mode + mean_shift, sd, skew, kurt, entropy


class _Truncated:
    @staticmethod
    def valid_shapes(a, b):
        return a < b

    @staticmethod
    def density(x, a, b, loc, scale, *, log):
        if not (a < b and scale > 0):
            return math.nan
        z = (x - loc) / scale
        if z < a or z > b:
            return -math.inf if log else 0.0
        mode, total = _normalization(a, b)
        value = -_drop(z, mode) - total - math.log(scale)
        return value if log else _exp(value)

    @staticmethod
    def probability(x, a, b, loc, scale, *, log, upper):
        if not (a < b and scale > 0):
            return math.nan
        z = (x - loc) / scale
        if math.isnan(z):
            return math.nan
        if z <= a or z >= b:
            if (z >= b) != upper:
                return 0.0 if log else 1.0
            return -math.inf if log else 0.0
        value = _log_tail(a, b, z, upper)
        if value > -0.5:
            other = _log_tail(a, b, z, not upper)
            return math.log1p(-math.exp(other)) if log else -math.expm1(other)
        return value if log else math.exp(value)

    @staticmethod
    def quantile(p, a, b, loc, scale, *, upper):
        if not (a < b and scale > 0 and 0 <= p <= 1):
            return math.nan
        if p == 0 or p == 1:
            z = b if (p == 1) != upper else a
        else:
            z = -_inverse(p, -b, -a) if upper else _inverse(p, a, b)
        return loc + scale * z

    @staticmethod
    def moment(a, b, loc, scale, *, kind):
        if not (a < b and scale > 0) or math.isnan(loc):
            return math.nan
        m, sd, s, k, _ = _summary(a, b)
        if kind == "m":
            return loc + scale * m
        if kind == "v":
            return sd * scale * (sd * scale)
        return s if kind == "s" else k

    @staticmethod
    def entropy(a, b, loc, scale):
        if not (a < b and scale > 0) or math.isnan(loc):
            return math.nan
        return _summary(a, b)[-1] + math.log(scale)


class _TruncatedNormal(_Continuous):
    """Normal distribution truncated at standardized bounds a and b."""

    def _params(self, a, b, loc=0, scale=1):
        return a, b, loc, scale

    def __call__(self, a, b, loc=0, scale=1):
        """Fix both standardized endpoints, location and scale."""
        return _Frozen(self._kernels, (a, b, loc, scale))


truncnorm = _TruncatedNormal(_Truncated)
