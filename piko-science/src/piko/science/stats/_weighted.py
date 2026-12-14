"""Weighted real means, Shannon entropy and relative entropy."""

import math

from piko.np._dtype import _promote
from piko.science._axis import (
    Vectors,
    paired_sample,
    paired_vectors,
    real_array,
)
from piko.science._special import _entr, _rel_entr
from piko.science.stats._sample import _check_policy

from piko import np


def _divide(x, y):
    if y:
        return x / y
    if not x or math.isnan(x):
        return math.nan
    return math.copysign(math.inf, x)


def _reduce(a, other, axis, policy, keepdims, kernel):
    _check_policy(policy)
    if a.ndim == 0:
        a = a.reshape(1)
    result = []
    if other is None:
        rows = Vectors(a, axis)
        for row in rows:
            if any(map(math.isnan, row)):
                if policy == "raise":
                    raise ValueError("The input contains nan values")
                if policy == "propagate":
                    result.append(math.nan)
                    continue
                row = [x for x in row if not math.isnan(x)]
            result.append(kernel(row, None))
    else:
        rows, others = paired_vectors(a, other, axis, broadcast_samples=True)
        rows.dtype = _promote(rows.dtype, others.dtype)
        for row, weights in zip(rows, others, strict=True):
            if policy == "propagate" and (
                any(map(math.isnan, row)) or any(map(math.isnan, weights))
            ):
                result.append(math.nan)
                continue
            row, weights = paired_sample(row, weights, policy)
            result.append(kernel(row, weights))
    return rows.reduced(result, keepdims)


def _average(values, weights):
    if weights is None:
        return sum(values) / len(values)
    return _divide(math.sumprod(values, weights), sum(weights))


def _mean(row, weights, p):
    if not row or min(row) < 0:
        return math.nan
    if p == 0:
        logs = [math.log(v) if v else -math.inf for v in row]
        try:
            return math.exp(_average(logs, weights))
        except OverflowError:
            return math.inf
    if 0 < abs(p) < 1e-4 and min(row) > 0 and math.isfinite(max(row)):
        # Recover small changes around the geometric mean. Forming x**p
        # directly rounds most terms to one for very small exponents.
        logs = [math.log(v) for v in row]
        middle = _average(logs, weights)
        if math.isfinite(middle):
            offsets = [math.expm1(p * (v - middle)) for v in logs]
            shift = _average(offsets, weights)
            if shift > -1:
                return math.exp(middle + math.log1p(shift) / p)
    # Normalize before exponentiation. The powered terms then lie in
    # [0,1] even for large exponents and widely separated observations.
    scale = max(row) if p > 0 else min(row)
    if p < 0 and scale == 0:
        values = [1 / v if v else math.inf for v in row]
        return _divide(1.0, _average(values, weights))
    if not scale or not math.isfinite(scale):
        scale = 1.0
    if p == 1:
        values = [v / scale for v in row]
    else:
        values = [(v / scale) ** p for v in row]
    mean = _average(values, weights)
    if not mean and p < 0:
        return math.inf
    try:
        return scale * math.pow(mean, 1 / p)
    except ValueError:
        return math.nan
    except OverflowError:
        return math.inf


def pmean(
    a,
    p,
    *,
    axis=0,
    dtype=None,
    weights=None,
    nan_policy="propagate",
    keepdims=False,
):
    """Return a weighted power mean, using the geometric mean at zero."""
    a = real_array(a)
    if dtype is not None:
        if np.dtype(dtype).kind != "f":
            raise NotImplementedError("Expected floating-point dtype")
        a = a.astype(dtype)
    p = float(p)
    if not math.isfinite(p):
        raise ValueError("Expected a finite exponent")
    return _reduce(
        a, weights, axis, nan_policy, keepdims, lambda x, w: _mean(x, w, p)
    )


def gmean(
    a,
    axis=0,
    dtype=None,
    weights=None,
    *,
    nan_policy="propagate",
    keepdims=False,
):
    """Compute a weighted geometric mean of nonnegative observations."""
    return pmean(
        a,
        0,
        axis=axis,
        dtype=dtype,
        weights=weights,
        nan_policy=nan_policy,
        keepdims=keepdims,
    )


def hmean(
    a,
    axis=0,
    dtype=None,
    *,
    weights=None,
    nan_policy="propagate",
    keepdims=False,
):
    """Compute a weighted harmonic mean of nonnegative observations."""
    return pmean(
        a,
        -1,
        axis=axis,
        dtype=dtype,
        weights=weights,
        nan_policy=nan_policy,
        keepdims=keepdims,
    )


def _normalize(row):
    total = sum(row)
    if math.isinf(total) and all(map(math.isfinite, row)):
        scale = max(map(abs, row))
        row = [v / scale for v in row]
        total = sum(row)
    if total:
        return [v / total for v in row]
    return [_divide(v, total) for v in row]


def entropy(
    pk, qk=None, base=None, axis=0, *, nan_policy="propagate", keepdims=False
):
    """Return Shannon entropy or relative entropy after normalizing samples."""
    if base is not None and base <= 0:
        raise ValueError("Logarithm base must be positive")
    divisor = 1.0 if base is None else math.log(base)

    def calculate(p, q):
        p = _normalize(p)
        if q is None:
            value = sum(map(_entr, p))
        else:
            value = sum(map(_rel_entr, p, _normalize(q)))
        return _divide(value, divisor)

    return _reduce(real_array(pk), qk, axis, nan_policy, keepdims, calculate)
