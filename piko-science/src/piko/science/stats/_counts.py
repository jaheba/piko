"""Tests for binomial proportions and observed category frequencies."""

import math
import operator
from collections import namedtuple
from dataclasses import dataclass

from piko.science._axis import (
    Vectors,
    paired_sample,
    paired_vectors,
    real_array,
)
from piko.science._beta import beta_inverse
from piko.science._special import _ndtri
from piko.science._tails import beta_tail, binomial_log_mass, gamma_tail
from piko.science.stats._correlation import _alternative, _ConfidenceInterval
from piko.science.stats._sample import _check_policy, _sample


def _cdf(k, n, p):
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    return beta_tail(k + 1, n - k, p, upper=True)


def _at_least(k, n, p):
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    return beta_tail(k, n - k + 1, p)


def _binomial_pvalue(k, n, p, alternative):
    if alternative == "less":
        return _cdf(k, n, p)
    if alternative == "greater":
        return _at_least(k, n, p)
    if k == n * p:
        return 1.0
    if p == 0 or p == 1:
        return 0.0

    def log_mass(i):
        return binomial_log_mass(i, n, p)

    # Count outcomes no more probable than k. Search the opposite side
    # of the mode by bisection instead of scanning all n+1 possible counts.
    cutoff = log_mass(k) + math.log1p(1e-7)
    mode = min(n, math.floor((n + 1) * p))
    if log_mass(mode) <= cutoff:
        return 1.0
    if k < mode:
        lo, hi = mode, n + 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if log_mass(mid) <= cutoff:
                hi = mid
            else:
                lo = mid
        return min(1.0, _cdf(k, n, p) + _at_least(hi, n, p))
    lo, hi = -1, mode
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if log_mass(mid) <= cutoff:
            lo = mid
        else:
            hi = mid
    return min(1.0, _cdf(lo, n, p) + _at_least(k, n, p))


@dataclass(frozen=True)
class BinomTestResult:
    """Observed proportion and exact binomial p-value."""

    k: int
    n: int
    alternative: str
    statistic: float
    pvalue: float

    def proportion_ci(self, confidence_level=0.95, method="exact"):
        """Return a Clopper-Pearson or Wilson interval for the proportion."""
        if not 0 <= confidence_level <= 1:
            raise ValueError("confidence_level must be in [0,1]")
        if method not in ("exact", "wilson", "wilsoncc"):
            raise ValueError("Expected exact, wilson or wilsoncc")
        tail = 1 - confidence_level
        if self.alternative == "two-sided":
            tail /= 2
        if tail == 0:
            return _ConfidenceInterval(0.0, 1.0)
        k, n = self.k, self.n

        def bound(direction):
            if method == "exact":
                if direction < 0:
                    return beta_inverse(k, n - k + 1, tail)
                return beta_inverse(k + 1, n - k, tail, upper=True)
            z = -_ndtri(tail)
            adjusted = (
                k + (0.5 * direction if method == "wilsoncc" else 0)
            ) / n
            margin = z * math.sqrt(n * adjusted * (1 - adjusted) + z * z / 4)
            return (n * adjusted + z * z / 2 + direction * margin) / (
                n + z * z
            )

        low = 0.0 if not k or self.alternative == "less" else bound(-1)
        high = 1.0 if k == n or self.alternative == "greater" else bound(1)
        return _ConfidenceInterval(low, high)


def binomtest(k, n, p=0.5, alternative="two-sided"):
    """Test a number of successes against a hypothesized success probability."""
    k, n = operator.index(k), operator.index(n)
    if n < 1 or not 0 <= k <= n or not 0 <= p <= 1:
        raise ValueError("Require n positive, k in [0,n] and p in [0,1]")
    _alternative(alternative)
    return BinomTestResult(
        k, n, alternative, k / n, _binomial_pvalue(k, n, p, alternative)
    )


_DivergenceResult = namedtuple("Power_divergenceResult", "statistic pvalue")
_POWERS = {
    "pearson": 1,
    "log-likelihood": 0,
    "freeman-tukey": -0.5,
    "mod-log-likelihood": -1,
    "neyman": -2,
    "cressie-read": 2 / 3,
}


def _divergence(observed, expected, power):
    if math.isnan(observed) or math.isnan(expected):
        return math.nan
    if not expected:
        if not observed:
            return math.nan
        if power >= 0:
            return math.inf
        # For a negative exponent (observed / 0)**power tends to zero.
        if power == -1:
            return 0.0
        return -2 * observed / (power * (power + 1))
    if power == 1:
        difference = observed - expected
        return difference * difference / expected
    if power == 0:
        return (
            2 * observed * math.log(observed / expected) if observed else 0.0
        )
    if power == -1:
        return (
            2 * expected * math.log(expected / observed)
            if observed
            else math.inf
        )
    if power < 0 and not observed:
        return math.nan
    return (
        2
        * observed
        * ((observed / expected) ** power - 1)
        / (power * (power + 1))
    )


def _test_counts(
    f_obs, f_exp, ddof, axis, power, nan_policy, keepdims, sum_check
):
    _check_policy(nan_policy)
    if f_exp is None:
        vectors = Vectors(real_array(f_obs), axis)
        expected = None
    else:
        vectors, other = paired_vectors(f_obs, f_exp, axis)
        expected = iter(other)
    statistics, probabilities = [], []
    for observed in vectors:
        if expected is None:
            observed = _sample(observed, nan_policy)
            target = (
                (sum(observed) / len(observed),) * len(observed)
                if observed
                else ()
            )
        else:
            observed, target = paired_sample(
                observed, next(expected), nan_policy
            )
        if any(v < 0 for v in observed) or any(v < 0 for v in target):
            raise ValueError("Category frequencies must be nonnegative")
        if sum_check and expected is not None:
            total, reference = sum(observed), sum(target)
            tolerance = 2**-26 * min(total, reference)
            if abs(total - reference) > tolerance:
                raise ValueError("Observed and expected totals must agree")
        statistic = sum(
            (_divergence(a, b, power) for a, b in zip(observed, target)), 0.0
        )
        if not observed and nan_policy == "propagate" and vectors.length:
            statistic = math.nan
        df = len(observed) - 1 - ddof
        statistics.append(statistic)
        probabilities.append(
            gamma_tail(df / 2, statistic / 2, upper=True)
            if df > 0
            else math.nan
        )
    return _DivergenceResult(
        vectors.reduced(statistics, keepdims),
        vectors.reduced(probabilities, keepdims),
    )


def chisquare(
    f_obs,
    f_exp=None,
    ddof=0,
    axis=0,
    *,
    sum_check=True,
    nan_policy="propagate",
    keepdims=False,
):
    """Apply Pearson's chi-square goodness-of-fit test to category counts."""
    return _test_counts(
        f_obs, f_exp, ddof, axis, 1, nan_policy, keepdims, sum_check
    )


def power_divergence(
    f_obs,
    f_exp=None,
    ddof=0,
    axis=0,
    lambda_=None,
    *,
    nan_policy="propagate",
    keepdims=False,
):
    """Apply the Cressie-Read power divergence test to category counts."""
    if lambda_ is None:
        lambda_ = 1
    elif isinstance(lambda_, str):
        if lambda_ not in _POWERS:
            raise ValueError("Unknown divergence statistic")
        lambda_ = _POWERS[lambda_]
    return _test_counts(
        f_obs, f_exp, ddof, axis, lambda_, nan_policy, keepdims, True
    )
