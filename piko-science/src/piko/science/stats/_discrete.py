"""Binomial and Poisson probabilities and integer quantile search."""

import math
from bisect import bisect_left

from piko.science._special import _ndtri
from piko.science._tails import (
    beta_log_tail,
    beta_tail,
    binomial_log_mass,
    gamma_log_factor,
    gamma_log_tail,
    gamma_tail,
)


def _valid(n, p):
    if n == math.inf:
        return p >= 0 and math.isfinite(p)
    return 0 <= p <= 1 and n >= 0 and math.isfinite(n) and n == math.floor(n)


def _poisson_log_mass(k, mu):
    if k == 0:
        return -mu
    if not mu:
        return -math.inf
    return gamma_log_factor(k, mu) - math.log(k)


def mass(k, n, p, loc, *, log):
    z = k - loc
    if not _valid(n, p) or math.isnan(z) or z == n == math.inf:
        return math.nan
    if z < 0 or z > n or z != math.floor(z):
        return -math.inf if log else 0.0
    if n == math.inf:
        value = _poisson_log_mass(z, p)
    else:
        value = binomial_log_mass(z, n, p)
    return value if log else math.exp(value)


def _fair_tail(k, n, upper):
    # For equal odds, favorable outcomes are integer sums of binomial
    # coefficients. Exact counts prevent a one-ulp error from changing
    # the quantile selected at a jump of the CDF.
    width = n - k - 1 if upper else k
    mirrored = width > n // 2
    if mirrored:
        width = n - 1 - width
    term = total = 1
    for i in range(1, width + 1):
        term = term * (n - i + 1) // i
        total += term
    return ((1 << n) - total if mirrored else total) / (1 << n)


def _tail(k, n, p, upper, log=False):
    if k < 0 or k >= n:
        full = (k < 0) == upper
        if log:
            return 0.0 if full else -math.inf
        return float(full)
    if n == math.inf:
        f = gamma_log_tail if log else gamma_tail
        return f(k + 1, p, not upper)
    if p == 0.5 and n <= 128 and not log:
        return _fair_tail(k, int(n), upper)
    f = beta_log_tail if log else beta_tail
    return f(k + 1, n - k, p, not upper)


def probability(x, n, p, loc, *, log, upper):
    z = x - loc
    if not _valid(n, p) or math.isnan(z):
        return math.nan
    k = math.floor(z) if math.isfinite(z) else z
    return _tail(k, n, p, upper, log)


def quantile(q, n, p, loc, *, upper):
    if not _valid(n, p) or not 0 <= q <= 1:
        return math.nan
    if q == 0 or q == 1:
        return loc + (n if (q == 0) == upper else -1.0)
    # For exact integer counts compare the requested rounded tail
    # directly. Rounding a complement can move a jump by one ulp.
    if q > 0.5 and not (p == 0.5 and n <= 128):
        q = 1 - q
        upper = not upper
    if n == math.inf:
        mean = variance = p
    else:
        mean = n * p
        variance = mean * (1 - p)
    if variance == 0:
        return loc + mean

    # Start near the normal approximation, then double the search distance.
    # Bisection finds the first count meeting the discrete quantile bound.
    def reached(k):
        value = _tail(k, n, p, upper)
        return value <= q if upper else value >= q

    offset = math.sqrt(variance) * _ndtri(q)
    guess = round(min(n, max(0.0, mean + (offset if upper else -offset))))
    step = 1
    if reached(guess):
        hi = guess
        lo = hi - step
        while lo >= 0 and reached(lo):
            hi = lo
            step *= 2
            lo = hi - step
        lo = max(-1, lo)
    else:
        lo = guess
        hi = lo + step
        while hi < n and not reached(hi):
            lo = hi
            step *= 2
            hi = lo + step
        hi = min(hi, int(n)) if n != math.inf else hi
    while hi - lo > 1:
        mid = (hi + lo) // 2
        if reached(mid):
            hi = mid
        else:
            lo = mid
    return float(hi + loc)


def batch_quantiles(q, n, p, loc, upper):
    """Reuse a local CDF table for many quantiles of one distribution."""
    if q.size < 32 or not _valid(n, p):
        return None
    mean = p if n == math.inf else n * p
    variance = p if n == math.inf else mean * (1 - p)
    if variance < 0.01 or mean >= 2**52:
        return None
    center = math.floor(mean)
    radius = math.ceil(6 * math.sqrt(variance)) + 2
    # Keep temporary storage bounded even for very dispersed laws. Tiny
    # batches and extreme tails use the single-query search instead.
    if radius > min(65536, 16 * q.size):
        return None
    first = max(0, center - radius)
    last = int(min(n, center + radius))
    table = [0.0] * (last - first + 1)
    middle = center - first
    table[middle] = _tail(center, n, p, False)
    initial = mass(center, n, p, 0.0, log=False)
    value = initial
    for k in range(center, first, -1):
        table[k - first - 1] = table[k - first] - value
        if n == math.inf:
            value *= k / p
        else:
            value *= k * (1 - p) / ((n - k + 1) * p)
    value = initial
    for k in range(center + 1, last + 1):
        if n == math.inf:
            value *= p / k
        else:
            value *= (n - k + 1) * p / (k * (1 - p))
        table[k - first] = table[k - first - 1] + value

    # Recurrences accumulate rounding error. Near a probability jump,
    # check with the same direct tail evaluation as a scalar query.
    margin = 2e-12 + len(table) * 4e-15
    results = []
    for probability in q._flat():
        target = 1 - probability if upper else probability
        i = bisect_left(table, target)
        if (
            i < len(table)
            and margin < target < 1 - margin
            and target < table[i] - margin
            and (table[i - 1] + margin < target if i else first == 0)
        ):
            results.append(float(first + i + loc))
        else:
            results.append(quantile(probability, n, p, loc, upper=upper))
    return results


def support(n, p, loc, *, upper):
    if not _valid(n, p):
        return math.nan
    return float(loc + n if upper else loc)


def moment(n, p, loc, kind):
    if not _valid(n, p):
        return math.nan
    if n == math.inf:
        if kind == "m":
            return loc + p
        if kind == "v":
            return float(p)
        if p == 0:
            return math.inf
        return 1 / math.sqrt(p) if kind == "s" else 1 / p
    if kind == "m":
        return loc + n * p
    variance = n * p * (1 - p)
    if kind == "v":
        return float(variance)
    if not variance:
        return math.nan
    if kind == "s":
        return (1 - 2 * p) / math.sqrt(variance)
    return (1 - 6 * p * (1 - p)) / variance
