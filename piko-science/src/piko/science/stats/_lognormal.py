"""Lognormal probabilities in standardized log coordinates."""

import math

from piko.science._special import _log_ndtr, _ndtr, _ndtri
from piko.science.stats._distributions import _Continuous, _Frozen
from piko.science.stats._location import _exp


def _coordinate(x, scale):
    # Retain near-median differences and allow x/scale to overflow.
    if 0.5 * scale < x < 1.5 * scale:
        return math.log1p((x - scale) / scale)
    return math.log(x) - math.log(scale)


class _Kernels:
    @staticmethod
    def entropy(s, loc, scale):
        if not (s > 0 and scale > 0) or math.isnan(loc):
            return math.nan
        return 0.5 * (1 + math.log(math.tau)) + math.log(s) + math.log(scale)

    @staticmethod
    def density(x, s, loc, scale, *, log):
        if not (s > 0 and scale > 0):
            return math.nan
        x -= loc
        if x <= 0 or x == math.inf:
            return -math.inf if log else 0.0
        z = _coordinate(x, scale) / s
        value = (
            -0.5 * z * z
            - math.log(x)
            - math.log(s)
            - 0.5 * math.log(2 * math.pi)
        )
        return value if log else _exp(value)

    @staticmethod
    def probability(x, s, loc, scale, *, log, upper):
        if not (s > 0 and scale > 0):
            return math.nan
        x -= loc
        z = -math.inf if x <= 0 else _coordinate(x, scale) / s
        if upper:
            z = -z
        return _log_ndtr(z) if log else _ndtr(z)

    @staticmethod
    def quantile(p, s, loc, scale, *, upper):
        if not (s > 0 and scale > 0):
            return math.nan
        z = _ndtri(p) * (-s if upper else s)
        if abs(z) > 700:
            return loc + _exp(math.log(scale) + z)
        return loc + scale * math.exp(z)

    @staticmethod
    def moment(s, loc, scale, *, kind):
        if not (s > 0 and scale > 0) or math.isnan(loc):
            return math.nan
        t = float(s) * s
        if kind == "m":
            return loc + _exp(math.log(scale) + 0.5 * t)
        if kind == "v":
            if t < 0.001:
                sigma = (
                    (scale * s) * math.sqrt(math.exp(t) * math.expm1(t) / t)
                    if t
                    else scale * s
                )
                return sigma * sigma
            return _exp(2 * (math.log(scale) + t) + math.log(-math.expm1(-t)))
        delta = math.expm1(t) if t < 709 else _exp(t)
        if kind == "s":
            return (delta + 3) * (math.sqrt(delta) if delta else s)
        return delta * (16 + delta * (15 + delta * (6 + delta)))


class _LogNormal(_Continuous):
    """Lognormal distribution with positive log-space deviation s."""

    def _params(self, s, loc=0, scale=1):
        return s, loc, scale

    def __call__(self, s, loc=0, scale=1):
        """Fix shape, location and scale."""
        return _Frozen(self._kernels, (s, loc, scale))


lognorm = _LogNormal(_Kernels)
