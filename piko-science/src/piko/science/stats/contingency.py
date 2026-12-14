"""Marginal frequencies, independence tests and nominal association."""

import math
from collections import namedtuple

from piko.science._axis import real_array
from piko.science.stats._counts import power_divergence

from piko import np

__all__ = ["association", "chi2_contingency", "expected_freq", "margins"]

_Result = namedtuple(
    "Chi2ContingencyResult", "statistic pvalue dof expected_freq"
)


def margins(a):
    """Sum over all but one axis in turn, retaining singleton dimensions."""
    a = real_array(a)
    return [
        np.sum(
            a, axis=tuple(j for j in range(a.ndim) if j != i), keepdims=True
        )
        for i in range(a.ndim)
    ]


def expected_freq(observed):
    """Compute expected counts under mutual independence."""
    a = real_array(observed).astype("float64")
    if a.ndim <= 1:
        return a
    first, *others = margins(a)
    total = sum(first._flat())
    if not total:
        return np.full(a.shape, math.nan)
    expected = first
    for other in others:
        # Divide first to avoid overflow in the product of high margins.
        expected = expected * (other / total)
    return expected


def chi2_contingency(observed, correction=True, lambda_=None, *, method=None):
    """Test independence with optional continuity correction at one degree of freedom."""
    if method is not None:
        raise NotImplementedError("Resampling methods are unsupported")
    a = real_array(observed)
    if not a.size or not a.ndim or any(v < 0 for v in a._flat()):
        raise ValueError("Expected a nonempty array of nonnegative counts")
    expected = expected_freq(a)
    if any(v == 0 for v in expected._flat()):
        raise ValueError("Expected frequencies must be nonzero")
    df = a.size - sum(a.shape) + a.ndim - 1
    if not df:
        return _Result(0.0, 1.0, 0, expected)
    if df == 1 and correction:
        a = a + np.clip(expected - a, -0.5, 0.5)
    stat, p = power_divergence(
        a, expected, ddof=a.size - 1 - df, axis=None, lambda_=lambda_
    )
    return _Result(stat, p, df, expected)


def association(observed, method="cramer", correction=False, lambda_=None):
    """Return Cramér's V, Tschuprow's T or Pearson's contingency coefficient."""
    a = real_array(observed)
    if a.ndim != 2 or a.dtype.kind not in "iu":
        raise ValueError("Expected a two-dimensional array of integer counts")
    result = chi2_contingency(a, correction, lambda_)
    total = sum(a._flat())
    phi = result.statistic / total if total else math.nan
    rows, cols = a.shape
    if method == "pearson":
        return math.sqrt(phi / (1 + phi))
    if method == "cramer":
        factor = min(rows, cols) - 1
    elif method == "tschuprow":
        factor = math.sqrt((rows - 1) * (cols - 1))
    else:
        raise ValueError("Expected 'cramer', 'tschuprow' or 'pearson'")
    return math.sqrt(phi / factor) if factor else math.nan
