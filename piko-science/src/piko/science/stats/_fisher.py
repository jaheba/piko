"""Exact conditional probabilities for two-by-two tables."""

import math
from collections import namedtuple

from piko.science._axis import real_array
from piko.science._tails import binomial_log_mass
from piko.science.stats._correlation import _alternative

_Result = namedtuple("SignificanceResult", "statistic pvalue")


def _log_mass(k, r, s, c):
    # Condition two independent binomials on their sum. Matching the
    # aggregate mean to the column count keeps all three logs well scaled.
    p = c / (r + s)
    return (
        binomial_log_mass(k, r, p)
        + binomial_log_mass(c - k, s, p)
        - binomial_log_mass(c, r + s, p)
    )


def _lower(k, r, s, c):
    if k < max(0, c - s):
        return 0.0

    # Work in units of the largest term and walk away from the mode.
    # Each successive probability ratio decreases, so the omitted terms
    # are bounded by the geometric series with the current ratio.
    def terms():
        term = 1.0
        yield term
        for i in range(k, max(0, c - s), -1):
            ratio = i * (s - c + i) / ((r - i + 1) * (c - i + 1))
            term *= ratio
            if term < 1e-17 * (1 - ratio):
                break
            yield term

    return math.exp(_log_mass(k, r, s, c) + math.log(math.fsum(terms())))


def _probability(a, r, s, c, alternative):
    # Use the smaller column as successes. Complementing the column
    # reverses the order of the possible values in the first cell.
    if 2 * c > r + s:
        a, c = r - a, r + s - c
        if alternative != "two-sided":
            alternative = "greater" if alternative == "less" else "less"
    mode = (r + 1) * (c + 1) // (r + s + 2)
    if alternative == "less":
        return (
            _lower(a, r, s, c)
            if a < mode
            else 1.0 - _lower(c - a - 1, s, r, c)
        )
    if alternative == "greater":
        return (
            _lower(c - a, s, r, c)
            if a > mode
            else 1.0 - _lower(a - 1, r, s, c)
        )
    if a == mode:
        return 1.0
    # Place the observation on the left. The other row counts successes
    # in reverse order, so its lower tail gives the opposite extreme.
    if a > mode:
        a, r, s, mode = c - a, s, r, c - mode
    cutoff = _log_mass(a, r, s, c) + 1e-14
    if cutoff >= _log_mass(mode, r, s, c):
        return 1.0
    low, high = max(0, c - r) - 1, c - mode
    while low + 1 < high:
        mid = (low + high) // 2
        if _log_mass(mid, s, r, c) <= cutoff:
            low = mid
        else:
            high = mid
    return min(1.0, _lower(a, r, s, c) + _lower(low, s, r, c))


def fisher_exact(table, alternative=None, *, method=None):
    """Test independence for a two-by-two table with fixed margins."""
    if method is not None:
        raise NotImplementedError("Resampling methods are unsupported")
    table = real_array(table)
    if table.shape != (2, 2):
        raise ValueError("Expected a 2 by 2 table")
    if alternative is None:
        alternative = "two-sided"
    _alternative(alternative)
    if any(v < 0 or v != math.floor(v) for v in table._flat()):
        raise ValueError("Expected nonnegative integer counts")
    a, b, c, d = map(int, table._flat())
    r, s = a + b, c + d
    if not (r and s and a + c and b + d):
        return _Result(math.nan, 1.0)
    odds = a * d / (b * c) if b * c else math.inf
    return _Result(odds, _probability(a, r, s, a + c, alternative))
