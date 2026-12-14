"""One- and two-sample Kolmogorov-Smirnov tests."""

import math
from collections import namedtuple
from functools import lru_cache

from piko.science._axis import independent_vectors, real_array
from piko.science._kolmogorov import kolmogorov, smirnov
from piko.science.stats import _distributions
from piko.science.stats._correlation import _alternative
from piko.science.stats._ks_dist import two_sided
from piko.science.stats._sample import _check_policy, _sample

from piko import np


class KstestResult(namedtuple("KstestResult", "statistic pvalue")):
    """Maximum deviation and p-value with the location and sign of the deviation."""


def _one(row, cdf, args, alternative, method):
    x = sorted(row)
    n = len(x)
    values = real_array(cdf(np.asarray(x), *args))
    if values.shape != (n,):
        raise ValueError("cdf must return one probability per observation")
    plus = minus = -math.inf
    for i, p in enumerate(values._flat()):
        if math.isnan(p):
            return (math.nan,) * 4
        if not 0 <= p <= 1:
            raise ValueError("cdf must return probabilities in [0,1]")
        high = (i + 1) / n - p
        low = p - i / n
        if high > plus:
            plus, positive = high, i
        if low > minus:
            minus, negative = low, i
    if alternative == "greater" or (
        alternative == "two-sided" and plus > minus
    ):
        d, where, sign = plus, x[positive], 1
    else:
        d, where, sign = minus, x[negative], -1
    if alternative != "two-sided":
        p = smirnov(n, d)
    elif method == "asymp":
        p = kolmogorov(math.sqrt(n) * d)
    elif method == "approx":
        p = min(1.0, 2 * smirnov(n, d))
    else:
        p = two_sided(n, d)
    return d, p, where, sign


def _equal_sizes(n, h, both):
    # Reflect paths crossing the boundary. Successive ratios give
    # C(2n,n+jh)/C(2n,n) without evaluating large binomial coefficients.
    term = 1.0
    terms = []
    for j in range(h, n + 1, h):
        for i in range(j - h, j):
            term *= (n - i) / (n + i + 1)
        if not both:
            return term
        terms.append(term)
        if abs(term) < 1e-17:
            break
        term = -term
    return min(1.0, 2 * math.fsum(terms))


def _cutoff(n, m, gap):
    # All paths through this particular boundary point cross, giving a
    # lower bound on the final tail. Ignoring states below bound*1e-18/n
    # loses at most bound*1e-18 since each recurrence is a convex average.
    i = (n - gap // m) // 2
    j = (i * m + gap + n - 1) // n

    def log_choose(a, b):
        return math.lgamma(a + 1) - math.lgamma(b + 1) - math.lgamma(a - b + 1)

    logp = (
        log_choose(i + j, i)
        + log_choose(n + m - i - j, n - i)
        - log_choose(n + m, n)
    )
    return math.exp(logp) * 1e-18 / n


@lru_cache(maxsize=256)
def _exact(n, m, gap, both):
    if not gap:
        return 1.0
    if n == m:
        return _equal_sizes(n, gap // n, both)
    # Condition independent Bernoulli labels with probability n/(n+m)
    # on exactly n successes. This costs a factor at most N+1, since
    # n is the mode. At time t, the prefix and suffix must each deviate
    # by gap/N. Hoeffding on both and 1/t+1/(N-t) >= 4/N give a union
    # bound over N times and both directions, useful for separated data.
    total = n + m
    if 8 * gap**2 / total**3 > 746 + math.log(2 * total * (total + 1)):
        return 0.0
    if gap == n * m:
        return (2 if both else 1) / math.comb(n + m, m)
    # A uniformly shuffled labelling traces a path from (0,0) to (n,m).
    # At (i,j) the last step had type one with probability i/(i+j).
    # Propagate the probability of *crossing*, so tiny tails are not
    # lost to subtraction. Outside the open strip crossing is certain.
    first = (gap + n - 1) // n
    row = [0.0] * first + [1.0] * (m + 1 - first)
    cutoff = _cutoff(n, m, gap) if not both and n > 128 else 0.0
    start = first
    for i in range(1, n + 1):
        stop = min(m + 1, (i * m + gap + n - 1) // n)
        if both:
            start = max(0, (i * m - gap) // n + 1)
            left = 1.0 if start else 0.0
        else:
            # Paths cannot cross the upper boundary with fewer than
            # first observations of the second type.
            # Crossing becomes less likely as i increases. Skip an
            # expanding prefix of states too small to affect the result.
            while start < stop and row[start] < cutoff:
                start += 1
            left = 0.0
        for j in range(start, stop):
            left = (i * row[j] + j * left) / (i + j)
            row[j] = left
    return row[m]


def _difference(x, y, alternative):
    # Only a jump of x can create a new positive maximum, and only a
    # jump of y a new negative one. Consume coincident jumps together.
    n, m = len(x), len(y)
    i = j = 0
    dx, dy = 1 / n, 1 / m
    plus = minus = -math.inf
    while i < n or j < m:
        v = x[i] if j == m or (i < n and x[i] < y[j]) else y[j]
        while i < n and x[i] == v:
            i += 1
        while j < m and y[j] == v:
            j += 1
        # Multiply by reciprocal sample sizes, matching the CDF
        # evaluation order when more than one jump attains the maximum.
        delta = i * dx - j * dy
        if delta > plus:
            plus, positive, high_gap = delta, v, i * m - j * n
        if -delta > minus:
            minus, negative, low_gap = -delta, v, j * n - i * m
    if alternative == "less" or (alternative == "two-sided" and minus > plus):
        return low_gap, negative, -1
    return high_gap, positive, 1


def _two(a, b, alternative, method):
    gap, where, sign = _difference(sorted(a), sorted(b), alternative)
    n, m = sorted((len(a), len(b)), reverse=True)
    both = alternative == "two-sided"
    d = gap / (n * m)
    if method == "exact" or (method == "auto" and n <= 10000):
        p = _exact(n, m, gap, both)
    else:
        size = n * m / (n + m)
        if both:
            effective = round(size)
            p = two_sided(effective, d) if effective else math.nan
        else:
            # Hodges' finite-size correction to the limiting one-sided law.
            z = math.sqrt(size) * d
            p = math.exp(-2 * z * z - 2 * d * (n + 2 * m) / (3 * (n + m)))
    return d, p, where, sign


def _apply(samples, axis, nan_policy, keepdims, kernel):
    _check_policy(nan_policy)
    vectors = independent_vectors(samples, axis)
    columns = [[], [], [], []]
    for rows in zip(*vectors, strict=True):
        data = [_sample(row, nan_policy) for row in rows]
        result = kernel(*data) if all(data) else (math.nan,) * 4
        for col, value in zip(columns, result, strict=True):
            col.append(float(value))
    template = vectors[0]
    template.dtype = "float64"
    d, p, where, sign = [template.reduced(c, keepdims) for c in columns]
    result = KstestResult(d, p)
    result.statistic_location = where
    result.statistic_sign = sign
    return result


def ks_1samp(
    x,
    cdf,
    args=(),
    alternative="two-sided",
    method="auto",
    *,
    axis=0,
    nan_policy="propagate",
    keepdims=False,
):
    """Compare observations against a vectorized continuous CDF."""
    _alternative(alternative)
    if method not in ("auto", "exact", "asymp", "approx"):
        raise ValueError("Unknown one-sample KS method")
    if not callable(cdf):
        raise TypeError("Expected a callable CDF")
    return _apply(
        (x,),
        axis,
        nan_policy,
        keepdims,
        lambda row: _one(row, cdf, args, alternative, method),
    )


def ks_2samp(
    data1,
    data2,
    alternative="two-sided",
    method="auto",
    *,
    axis=0,
    nan_policy="propagate",
    keepdims=False,
):
    """Test whether independent samples have the same continuous distribution."""
    _alternative(alternative)
    if method not in ("auto", "exact", "asymp"):
        raise ValueError("Unknown two-sample KS method")
    return _apply(
        (data1, data2),
        axis,
        nan_policy,
        keepdims,
        lambda a, b: _two(a, b, alternative, method),
    )


def kstest(
    rvs,
    cdf,
    args=(),
    N=20,
    alternative="two-sided",
    method="auto",
    *,
    axis=0,
    nan_policy="propagate",
    keepdims=False,
):
    """Compare observed values to a distribution or second observed sample."""
    if callable(rvs) or isinstance(rvs, str):
        raise NotImplementedError(
            "Expected observations, not a random variate generator"
        )
    if isinstance(cdf, str):
        if cdf.startswith("_") or not isinstance(
            getattr(_distributions, cdf, None), _distributions._Continuous
        ):
            raise ValueError("Unknown continuous distribution")
        cdf = getattr(_distributions, cdf).cdf
    if callable(cdf):
        return ks_1samp(
            rvs,
            cdf,
            args,
            alternative,
            method,
            axis=axis,
            nan_policy=nan_policy,
            keepdims=keepdims,
        )
    return ks_2samp(
        rvs,
        cdf,
        alternative,
        method,
        axis=axis,
        nan_policy=nan_policy,
        keepdims=keepdims,
    )
