"""Shared policies for univariate sample reductions."""

import math

from piko.science._axis import Vectors, independent_vectors, real_array
from piko.science._center import (
    deviation_scale,
    restore_scale,
    scaled_centered,
)


def _check_policy(policy):
    if policy not in ("propagate", "omit", "raise"):
        raise ValueError("nan_policy must be 'propagate', 'omit' or 'raise'")


def _sample(row, policy):
    if not any(map(math.isnan, row)):
        return row
    if policy == "raise":
        raise ValueError("The input contains nan values")
    if policy == "omit":
        return [v for v in row if not math.isnan(v)]
    return ()


def _deviations(sample, ddof):
    if not sample:
        return math.nan, math.nan, [], 0
    mean, delta, exponent = scaled_centered(sample)
    if not math.isfinite(mean):
        return math.nan, math.nan, [], 0
    return mean, deviation_scale(delta, ddof), delta, exponent


def _mean_std(sample, ddof):
    mean, std, _, exponent = _deviations(sample, ddof)
    return restore_scale(mean, exponent), restore_scale(std, exponent)


def _mean_error(sample, ddof):
    mean, std, _, exponent = _deviations(sample, ddof)
    return restore_scale(mean, exponent), restore_scale(
        std / math.sqrt(len(sample)), exponent
    )


def reduce_samples(a, axis, policy, keepdims, kernel):
    """Call kernel once per valid, nonempty sample and restore dimensions."""
    _check_policy(policy)
    a = real_array(a)
    vectors = Vectors(a if a.ndim else a.reshape(1), axis)
    values = []
    for row in vectors:
        sample = _sample(row, policy)
        values.append(float(kernel(sample)) if sample else math.nan)
    return vectors.reduced(values, keepdims)


def compare_groups(samples, axis, policy, keepdims, kernel, result_type):
    """Evaluate an independent-sample test over broadcast groups."""
    _check_policy(policy)
    if len(samples) < 2:
        raise ValueError("Expected at least two samples")
    groups = independent_vectors(samples, axis)
    statistics, probabilities = [], []
    for rows in zip(*groups, strict=True):
        data = [_sample(row, policy) for row in rows]
        if all(data):
            value, p = kernel(data)
        else:
            value = p = math.nan
        statistics.append(value)
        probabilities.append(p)
    template = groups[0]
    template.dtype = "float64"
    return result_type(
        template.reduced(statistics, keepdims),
        template.reduced(probabilities, keepdims),
    )
