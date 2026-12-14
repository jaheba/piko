"""Kolmogorov and Smirnov survival probabilities and their inverses."""

import math
from functools import lru_cache

from piko.science._tails import _scaled_beta, binomial_log_mass


def _kolmogorov_cdf(y):
    # The transformed theta series converges fastest near zero.
    if y < 0.04:
        return 0.0
    a = -((math.pi / y) ** 2) / 8
    return (
        math.sqrt(math.tau)
        / y
        * sum(math.exp(a * j * j) for j in (1, 3, 5, 7, 9))
    )


def kolmogorov(y):
    if y < 0.85:
        return 1.0 - _kolmogorov_cdf(y)
    q = math.exp(-2.0 * y * y)
    # At the switch q < 0.237. Terms after q**25 are below roundoff.
    return 2 * q * (1 - q**3 + q**8 - q**15 + q**24)


def kolmogi(p):
    if not 0 <= p <= 1:
        return math.nan
    if p == 0:
        return math.inf
    if p == 1:
        return 0.0
    if p < 1e-6:
        return math.sqrt((math.log(2) - math.log(p)) / 2)
    from piko.science.optimize._roots import brentq

    if p > 0.5:
        return brentq(
            lambda y: _kolmogorov_cdf(y) - (1.0 - p), 0.0, 1.0, xtol=1e-16
        )
    return brentq(lambda y: kolmogorov(y) - p, 0.0, 3.0, xtol=1e-16)


@lru_cache(maxsize=32)
def _gram_rule(width):
    # Gaussian summation on equally spaced integers. The monic Gram
    # polynomials on the centered grid scaled by 2/width have a zero
    # diagonal and these three-term recurrence coefficients. Use only
    # blocks >= 128 so Legendre root estimates start near each zero.
    order = 16
    beta = [
        k * k * (1.0 - (k / width) ** 2) / (4 * k * k - 1)
        for k in range(order)
    ]
    norm = math.prod(beta[1:]) * width
    nodes = []
    for i in range(order // 2):
        x = math.cos(math.pi * (i + 0.75) / (order + 0.5))
        for _ in range(10):
            prev, value = 0.0, 1.0
            deriv, slope = 0.0, 0.0
            for b in beta:
                deriv, slope = slope, value + x * slope - b * deriv
                prev, value = value, x * value - b * prev
            step = value / slope
            if abs(step) < 1.0e-16:
                break
            x -= step
        weight = norm / (prev * slope)
        nodes.append(((width - 1 - x * width) / 2, weight))
        nodes.append(((width - 1 + x * width) / 2, weight))
    scale = width / sum(w for _, w in nodes)
    return [(x, w * scale) for x, w in nodes]


def _nodes(stop):
    if stop < 2048:
        for k in range(1, stop):
            yield k, 1.0
        return
    # Keep dense samples near the endpoints, where the factors change
    # most rapidly. Double block widths towards the center, with an
    # upper bound on the stride to resolve narrow far-tail peaks.
    left = 1
    right = stop
    width = 128
    while right - left >= 2 * width:
        if left == 1:
            for j in range(width):
                yield left + j, 1.0
                yield right - 1 - j, 1.0
        else:
            for x, w in _gram_rule(width):
                yield left + x, w
                yield right - 1 - x, w
        left += width
        right -= width
        if width * 32 <= stop:
            width *= 2
    while right - left >= 128:
        width = 1 << ((right - left).bit_length() - 1)
        for x, w in _gram_rule(width):
            yield left + x, w
        left += width
    for j in range(left, right):
        yield j, 1.0


def _smirnov_sum(n, d):
    # Smirnov's positive sum has terms d/p times a binomial mass at k
    # with p=k/n+d. Use the smaller of p and its complement to avoid
    # losing digits near the right endpoint.
    yield math.exp(n * math.log1p(-d))
    shift = n * d
    for k, weight in _nodes(math.ceil(n * (1.0 - d))):
        q = (n - k) / n - d
        if q <= 0:
            continue
        if min(k, n - k) >= 10 and shift < 0.5 * min(k, n - k):
            logmass = _scaled_beta(k, n - k, shift) - math.log(k * (n - k) / n)
            p = k / n + d
        elif q < 0.5:
            logmass = binomial_log_mass(n - k, n, q)
            p = 1.0 - q
        else:
            p = k / n + d
            logmass = binomial_log_mass(k, n, p)
        yield weight * (d / p) * math.exp(logmass)


def smirnov(n, d):
    if not math.isfinite(n) or n < 1 or not 0 <= d <= 1:
        return math.nan
    n = int(n)
    if n * d <= 1:
        return 1.0 - d * math.exp((n - 1) * math.log1p(d))
    if d >= 1.0 - 1 / n:
        return (1.0 - d) ** n
    if n * d * d > 375:
        return 0.0
    if n > 1_000_000:
        return math.exp(-2 * n * (d + 1 / (6 * n)) ** 2)
    return min(1.0, sum(_smirnov_sum(n, d)))


def smirnovi(n, p):
    if not math.isfinite(n) or n < 1 or not 0 <= p <= 1:
        return math.nan
    n = int(n)
    if p in (0.0, 1.0) or n == 1:
        return 1.0 - p
    from piko.science.optimize._roots import brentq

    if 1.0 - p <= math.exp((n - 1) * math.log1p(1 / n)) / n:
        return brentq(
            lambda d: d * math.exp((n - 1) * math.log1p(d)) - (1.0 - p),
            0.0,
            1 / n,
            xtol=5e-324,
        )
    logp = math.log(p)
    if logp <= -n * math.log(n):
        return -math.expm1(logp / n)
    if n > 1_000_000:
        return math.sqrt(-logp / (2 * n)) - 1 / (6 * n)
    # The exponential bound on the one-sided probability brackets the root.
    upper = min(1.0, math.sqrt(-logp / (2 * n)) * 1.000001)

    def residual(d):
        value = smirnov(n, d)
        return math.log(value) - logp if value else -750.0 - logp

    return brentq(residual, 0.0, upper, xtol=1e-18)
