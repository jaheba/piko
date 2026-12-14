"""Bootstrap intervals and jackknife acceleration for real statistics."""

import math
import warnings
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from itertools import batched

from piko.np._array import _view
from piko.science._axis import real_array
from piko.science._center import centered, deviation_scale
from piko.science._special import _ndtr, _ndtri
from piko.science.stats._correlation import _alternative, _ConfidenceInterval
from piko.science.stats._descriptive import _percentile
from piko.science.stats._resampling import Samples, count, random_source

from piko import np


class DegenerateDataWarning(RuntimeWarning):
    """The resampled statistic is too degenerate for the requested interval."""


@dataclass
class BootstrapResult:
    """Confidence limits, resampled statistics and estimated standard error."""

    confidence_interval: _ConfidenceInterval
    bootstrap_distribution: np.ndarray
    standard_error: float | np.ndarray


def _draws(lengths, paired, number, rng):
    populations = [tuple(range(n)) for n in lengths]
    for _ in range(number):
        if paired:
            yield (rng.choices(populations[0], k=lengths[0]),) * len(lengths)
        else:
            yield tuple(
                rng.choices(items, k=len(items)) for items in populations
            )


def _jackknife(lengths, group):
    # For paired observations, omit the same index from every sample.
    base = tuple(range(n) for n in lengths)
    active = base[0 if group is None else group]
    for i in active:
        indices = (*active[:i], *active[i + 1 :])
        if group is None:
            yield (indices,) * len(base)
        else:
            yield (*base[:group], indices, *base[group + 1 :])


def _acceleration(samples, paired):
    # In the independent multi-sample case each group's jackknife
    # influences are weighted by the inverse of that group's size.
    if len(samples.lengths) == 1 and samples.statistic is np.mean:
        # The influence on a sample mean is exactly its centered value.
        # Avoid n leave-one-out evaluations of n-1 observations each.
        influence = [centered(row)[1] for row in samples.rows[0]]
    else:
        influence = [[] for _ in range(samples.size)]
        for group in [None] if paired else range(len(samples.lengths)):
            estimates = samples.distribution(
                _jackknife(samples.lengths, group)
            )
            for values, row in zip(influence, estimates):
                scale = -(len(row) - 1) / len(row)
                values.extend(scale * v for v in centered(row)[1])
    result = []
    for row in influence:
        scale = max(map(abs, row))
        if not scale or not math.isfinite(scale):
            result.append(math.nan)
            continue
        normalized = [v / scale for v in row]
        length = math.sqrt(math.sumprod(normalized, normalized))
        result.append(sum((v / length) ** 3 for v in normalized) / 6)
    return result


def _bca(ordered, observed, acceleration, alpha):
    # The midpoint rank allocates half of the ties to each tail.
    rank = (
        bisect_left(ordered, observed) + bisect_right(ordered, observed)
    ) / 2
    bias = _ndtri(rank / len(ordered))
    if not math.isfinite(bias + acceleration):
        return math.nan, math.nan
    z = _ndtri(alpha)

    def adjust(score):
        delta = bias + score
        denominator = 1 - acceleration * delta
        if not denominator or not math.isfinite(delta):
            return math.nan
        return _ndtr(bias + delta / denominator)

    return adjust(z), adjust(-z)


def _limits(row, observed, acceleration, alpha, method):
    if any(map(math.isnan, row)):
        return math.nan, math.nan
    ordered = sorted(row)
    p, q = alpha, 1 - alpha
    if method == "bca":
        p, q = _bca(ordered, observed, acceleration, alpha)
        if math.isnan(p) or math.isnan(q):
            warnings.warn(
                "Cannot calculate a BCa interval for a degenerate statistic",
                DegenerateDataWarning,
                stacklevel=3,
            )
            return math.nan, math.nan
    low = _percentile(ordered, 100 * p, "linear")
    high = _percentile(ordered, 100 * q, "linear")
    if method == "basic":
        return 2 * observed - high, 2 * observed - low
    return low, high


def bootstrap(
    data,
    statistic,
    *,
    n_resamples=9999,
    batch=None,
    vectorized=None,
    paired=False,
    axis=0,
    confidence_level=0.95,
    alternative="two-sided",
    method="BCa",
    bootstrap_result=None,
    rng=None,
    random_state=None,
):
    """Estimate a percentile, basic or bias-corrected and accelerated interval."""
    samples = Samples(data, statistic, axis, vectorized, batch)
    if paired and len(set(samples.lengths)) != 1:
        raise ValueError("Paired samples must have equal lengths")
    number = count(n_resamples, 0)
    method = method.lower()
    if method not in ("bca", "basic", "percentile"):
        raise ValueError("Expected BCa, basic or percentile")
    alternative = alternative.lower()
    _alternative(alternative)
    if not 0 <= confidence_level <= 1:
        raise ValueError("Expected a confidence level between zero and one")
    alpha = (1 - confidence_level) / (2 if alternative == "two-sided" else 1)
    stream = random_source(rng, random_state)
    prior = None
    if bootstrap_result is not None:
        prior = real_array(bootstrap_result.bootstrap_distribution)
        if prior.ndim == 0 or prior.shape[:-1] != samples.shape:
            raise ValueError(
                "Previous bootstrap distribution has incompatible shape"
            )
    previous = 0 if prior is None else prior.shape[-1]
    if not number + previous:
        raise ValueError("Expected at least one resampled statistic")

    if (
        statistic is np.mean
        and len(samples.lengths) == 1
        and samples.size == 1
        and samples.dtypes[0] not in ("float16", "float32")
    ):
        # Draw directly from the values for a single mean. This consumes
        # the same random stream as drawing indices, with no gather step.
        row = samples.rows[0][0]
        n = len(row)
        distribution = [
            [sum(stream.choices(row, k=n)) / n for _ in range(number)]
        ]
    else:
        draws = _draws(samples.lengths, paired, number, stream)
        distribution = samples.distribution(draws)
    if previous:
        for i, row in enumerate(batched(prior._flat(), previous)):
            distribution[i][:0] = row
    observed = (
        samples.observed() if method != "percentile" else [None] * samples.size
    )
    acceleration = (
        _acceleration(samples, paired)
        if method == "bca"
        else [None] * samples.size
    )
    low, high, stderr = [], [], []
    for row, value, acc in zip(distribution, observed, acceleration):
        lower, upper = _limits(row, value, acc, alpha, method)
        low.append(-math.inf if alternative == "less" else lower)
        high.append(math.inf if alternative == "greater" else upper)
        stderr.append(deviation_scale(centered(row)[1], 1))
    interval = _ConfidenceInterval(samples.result(low), samples.result(high))
    values = (
        distribution[0]
        if samples.size == 1
        else [v for row in distribution for v in row]
    )
    return BootstrapResult(
        interval,
        _view(values, (*samples.shape, previous + number), "float64"),
        samples.result(stderr),
    )
