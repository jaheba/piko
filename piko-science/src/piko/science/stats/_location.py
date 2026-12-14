"""Location and scale transformations of standard continuous laws."""

import math

from piko.science._special import (
    _erfinv,
    _expit,
    _log_expit,
    _log_ndtr,
    _logit,
    _ndtri_exp,
)
from piko.science.stats._distributions import _Continuous, _Frozen

_LOG_TWO = math.log(2)
_EULER = 0.5772156649015329


def _log(x):
    return math.log(x) if x else -math.inf


def _exp(x):
    try:
        return math.exp(x)
    except OverflowError:
        return math.inf


def _from_log(value, complement, log):
    if not complement:
        return value if log else math.exp(value)
    if log and value < -_LOG_TWO:
        return math.log1p(-math.exp(value))
    tail = -math.expm1(value)
    return _log(tail) if log else tail


class _Standard:
    lower = -math.inf
    upper = math.inf

    def entropy(self, loc, scale):
        if not scale > 0 or math.isnan(loc):
            return math.nan
        return self.standard_entropy + math.log(scale)

    def density(self, x, loc, scale, *, log):
        if not scale > 0:
            return math.nan
        z = (x - loc) / scale
        if z < self.lower or z > self.upper:
            return -math.inf if log else 0.0
        if math.isnan(z):
            return math.nan
        value = self.logpdf(z)
        return value - math.log(scale) if log else math.exp(value) / scale

    def probability(self, x, loc, scale, *, log, upper):
        if not scale > 0:
            return math.nan
        z = (x - loc) / scale
        if z <= self.lower or z >= self.upper:
            value = float((z >= self.upper) != upper)
            return _log(value) if log else value
        return self.tail(z, upper, log)

    def quantile(self, p, loc, scale, *, upper):
        if not (scale > 0 and 0 <= p <= 1):
            return math.nan
        if p == 0 or p == 1:
            value = self.upper if (p == 1) != upper else self.lower
        else:
            value = self.inverse(p, upper)
        return loc + scale * value

    def moment(self, loc, scale, *, kind):
        if not (scale > 0 and not math.isnan(loc)):
            return math.nan
        value = self.moments["mvsk".index(kind)]
        if kind == "m":
            return loc + scale * value
        if kind == "v":
            return value * scale * scale
        return value


class _Uniform(_Standard):
    standard_entropy = 0.0
    lower, upper = 0.0, 1.0
    moments = (0.5, 1 / 12, 0.0, -1.2)

    def logpdf(self, z):
        return 0.0

    def tail(self, z, upper, log):
        if log:
            return math.log1p(-z) if upper else math.log(z)
        return 1 - z if upper else z

    def inverse(self, p, upper):
        return 1 - p if upper else p


class _Cauchy(_Standard):
    standard_entropy = math.log(4 * math.pi)
    moments = (math.nan,) * 4

    def logpdf(self, z):
        return -math.log(math.pi) - 2 * math.log(math.hypot(1, z))

    def tail(self, z, upper, log):
        # atan2 preserves the angle at infinity, even when atan rounds to pi/2.
        z = z if upper else -z
        if log and z < 0:
            return math.log1p(-math.atan2(1, -z) / math.pi)
        value = math.atan2(1, z) / math.pi
        return _log(value) if log else value

    def inverse(self, p, upper):
        if 0.25 <= p <= 0.75:
            value = math.tan(math.pi * (p - 0.5))
        elif p < 0.25:
            value = -1 / math.tan(math.pi * p)
        else:
            value = 1 / math.tan(math.pi * (1 - p))
        return -value if upper else value


class _Laplace(_Standard):
    standard_entropy = 1 + _LOG_TWO
    moments = (0.0, 2.0, 0.0, 3.0)

    def logpdf(self, z):
        return -_LOG_TWO - abs(z)

    def tail(self, z, upper, log):
        return _from_log(-_LOG_TWO - abs(z), (z < 0) == upper, log)

    def inverse(self, p, upper):
        value = math.log(2 * p) if p < 0.5 else -math.log(2 * (1 - p))
        return -value if upper else value


class _Logistic(_Standard):
    standard_entropy = 2.0
    moments = (0.0, math.pi**2 / 3, 0.0, 1.2)

    def logpdf(self, z):
        return -abs(z) - 2 * math.log1p(math.exp(-abs(z)))

    def tail(self, z, upper, log):
        z = -z if upper else z
        return _log_expit(z) if log else _expit(z)

    def inverse(self, p, upper):
        return -_logit(p) if upper else _logit(p)


class _Gumbel(_Standard):
    standard_entropy = 1 + _EULER

    def __init__(self, sign):
        self.sign = sign
        self.moments = (
            _EULER * sign,
            math.pi**2 / 6,
            1.1395470994046486 * sign,
            2.4,
        )

    def logpdf(self, z):
        t = -self.sign * z
        return t - _exp(t) if math.isfinite(t) else -abs(t)

    def tail(self, z, upper, log):
        t = -self.sign * z
        complement = upper != (self.sign < 0)
        if log and complement and t < -37:
            return t
        return _from_log(-_exp(t), complement, log)

    def inverse(self, p, upper):
        value = math.log1p(-p) if upper != (self.sign < 0) else math.log(p)
        return -self.sign * math.log(-value)


class _Rayleigh(_Standard):
    standard_entropy = 1 + (_EULER - _LOG_TWO) / 2
    lower = 0.0
    moments = (
        math.sqrt(math.pi / 2),
        2 - math.pi / 2,
        0.6311106578189364,
        0.24508930068763846,
    )

    def logpdf(self, z):
        if z == math.inf:
            return -math.inf
        return _log(z) - 0.5 * z * z

    def tail(self, z, upper, log):
        if log and not upper and z < 1e-8:
            return 2 * math.log(z) - _LOG_TWO
        return _from_log(-0.5 * z * z, not upper, log)

    def inverse(self, p, upper):
        return math.sqrt(-2 * (math.log(p) if upper else math.log1p(-p)))


class _HalfNormal(_Standard):
    standard_entropy = (1 + math.log(math.pi / 2)) / 2
    lower = 0.0
    moments = (
        math.sqrt(2 / math.pi),
        1 - 2 / math.pi,
        0.9952717464311565,
        0.8691773036059736,
    )

    def logpdf(self, z):
        return 0.5 * math.log(2 / math.pi) - 0.5 * z * z

    def tail(self, z, upper, log):
        if z < 1:
            cdf = math.erf(z / math.sqrt(2))
            if log:
                return math.log1p(-cdf) if upper else _log(cdf)
            return 1 - cdf if upper else cdf
        if log:
            return _from_log(_LOG_TWO + _log_ndtr(-z), not upper, True)
        sf = math.erfc(z / math.sqrt(2))
        return sf if upper else 1 - sf

    def inverse(self, p, upper):
        if upper and p < 0.5:
            return -_ndtri_exp(math.log(p) - _LOG_TWO)
        return math.sqrt(2) * _erfinv(1 - p if upper else p)


class _Location(_Continuous):
    """Continuous distribution with location and positive scale."""

    def _params(self, loc=0, scale=1):
        return loc, scale

    def __call__(self, loc=0, scale=1):
        """Fix location and scale."""
        return _Frozen(self._kernels, (loc, scale))


uniform = _Location(_Uniform())
cauchy = _Location(_Cauchy())
laplace = _Location(_Laplace())
logistic = _Location(_Logistic())
gumbel_r = _Location(_Gumbel(1))
gumbel_l = _Location(_Gumbel(-1))
rayleigh = _Location(_Rayleigh())
halfnorm = _Location(_HalfNormal())
