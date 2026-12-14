"""Trimming by value limits or sample proportion."""

import math
import operator

from piko.np._array import _result
from piko.science._axis import Reduction, Vectors, real_array
from piko.science._center import centered, deviation_scale
from piko.science.stats._sample import _check_policy, _sample


def _trim(a, limits, inclusive, axis, ddof, nan_policy, keepdims, kind):
    _check_policy(nan_policy)
    a = real_array(a)
    reductions = Reduction(a if a.ndim else a.reshape(1), axis)
    low, high = (None, None) if limits is None else limits
    lower = operator.ge if inclusive[0] else operator.gt
    upper = operator.le if inclusive[1] else operator.lt
    values = []
    found = rejected = missing = False
    for row in reductions:
        sample = _sample(row, nan_policy)
        missing |= len(sample) != len(row)
        available = bool(sample)
        if not sample:
            found = True
        if low is not None:
            sample = [v for v in sample if lower(v, low)]
        if high is not None:
            sample = [v for v in sample if upper(v, high)]
        n = len(sample)
        if not n:
            rejected |= available
            values.append(math.nan)
            continue
        found = True
        if kind == "min":
            value = min(sample)
        elif kind == "max":
            value = max(sample)
        elif kind == "mean":
            value = sum(sample) / n
        elif n <= ddof or not all(map(math.isfinite, sample)):
            value = math.nan
        else:
            _, delta = centered(sample)
            std = deviation_scale(delta, ddof)
            value = (
                std * std
                if kind == "var"
                else std / math.sqrt(n)
                if kind == "sem"
                else std
            )
        values.append(value)
    # With missing values SciPy applies the cutoffs independently to
    # each valid slice, so an entirely excluded slice raises on its own.
    if (values and not found) or (missing and rejected):
        raise ValueError("No array values within given limits")
    if kind in ("min", "max") and (
        a.dtype.kind == "f" or not any(map(math.isnan, values))
    ):
        return _result(
            values,
            reductions.keepdims if keepdims else reductions.outer,
            a.dtype,
        )
    return reductions.reduced(values, keepdims)


def tmean(
    a,
    limits=None,
    inclusive=(True, True),
    axis=None,
    *,
    nan_policy="propagate",
    keepdims=False,
):
    """Average observations within optional lower and upper limits."""
    return _trim(a, limits, inclusive, axis, 0, nan_policy, keepdims, "mean")


def tvar(
    a,
    limits=None,
    inclusive=(True, True),
    axis=0,
    ddof=1,
    *,
    nan_policy="propagate",
    keepdims=False,
):
    """Compute variance after excluding observations outside value limits."""
    return _trim(a, limits, inclusive, axis, ddof, nan_policy, keepdims, "var")


def tstd(
    a,
    limits=None,
    inclusive=(True, True),
    axis=0,
    ddof=1,
    *,
    nan_policy="propagate",
    keepdims=False,
):
    """Compute standard deviation within value limits."""
    return _trim(a, limits, inclusive, axis, ddof, nan_policy, keepdims, "std")


def tsem(
    a,
    limits=None,
    inclusive=(True, True),
    axis=0,
    ddof=1,
    *,
    nan_policy="propagate",
    keepdims=False,
):
    """Compute standard error of the mean within value limits."""
    return _trim(a, limits, inclusive, axis, ddof, nan_policy, keepdims, "sem")


def tmin(
    a,
    lowerlimit=None,
    axis=0,
    inclusive=True,
    nan_policy="propagate",
    *,
    keepdims=False,
):
    """Return the minimum after applying an optional lower cutoff."""
    return _trim(
        a,
        (lowerlimit, None),
        (inclusive, True),
        axis,
        0,
        nan_policy,
        keepdims,
        "min",
    )


def tmax(
    a,
    upperlimit=None,
    axis=0,
    inclusive=True,
    nan_policy="propagate",
    *,
    keepdims=False,
):
    """Return the maximum after applying an optional upper cutoff."""
    return _trim(
        a,
        (None, upperlimit),
        (True, inclusive),
        axis,
        0,
        nan_policy,
        keepdims,
        "max",
    )


def _proportion(a, proportion, axis, left, right):
    a = real_array(a)
    if axis is None:
        a, axis = a.reshape(-1), 0
    vectors = Vectors(a, axis)
    n = vectors.length
    if proportion < 0:
        raise ValueError("Expected a nonnegative proportion")
    cut = min(n, int(proportion * n))
    first = cut if left else 0
    stop = n - cut if right else n
    if first > stop or (left and right and n and first == stop):
        raise ValueError("Proportion too big")
    data = []
    for row in vectors:
        if a.dtype.kind == "f" and any(map(math.isnan, row)):
            ordered = sorted(
                row, key=lambda v: math.inf if math.isnan(v) else v
            )
        else:
            ordered = sorted(row)
        data.extend(ordered[first:stop])
    return vectors.restore(data, stop - first, dtype=a.dtype)


def trim1(a, proportiontocut, tail="right", axis=0):
    """Remove a fraction from one tail of each sample and return sorted values."""
    tail = tail.lower()
    if tail not in ("left", "right"):
        raise ValueError("Expected left or right tail")
    return _proportion(
        a, proportiontocut, axis, tail == "left", tail == "right"
    )


def trimboth(a, proportiontocut, axis=0):
    """Remove the same fraction from both tails and return sorted values."""
    return _proportion(a, proportiontocut, axis, True, True)
