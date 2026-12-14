"""Parametric comparisons of independent groups."""

import math
from collections import namedtuple
from statistics import median

from piko.science._center import centered
from piko.science._tails import gamma_tail
from piko.science.stats import _f
from piko.science.stats._sample import _mean_std, compare_groups

_Anova = namedtuple("F_onewayResult", "statistic pvalue")
_Bartlett = namedtuple("BartlettResult", "statistic pvalue")
_Levene = namedtuple("LeveneResult", "statistic pvalue")


def _f_tail(f, df1, df2):
    return _f.probability(f, df1, df2, 0.0, 1.0, log=False, upper=True)


def _anova(groups, pooled=True):
    k = len(groups)
    sizes = list(map(len, groups))
    n = sum(sizes)
    if n == k:
        return math.nan, math.nan
    # Translate once across groups to keep differences between means
    # accurate for large common offsets. Scale only at extreme magnitudes.
    origin = groups[0][0]
    largest = max(max(map(abs, row)) for row in groups)
    if not math.isfinite(largest):
        return math.nan, math.nan
    if largest and (largest > 1e140 or largest < 1e-140):
        groups = [[v / largest for v in row] for row in groups]
        origin /= largest
    means, sums = [], []
    for row in groups:
        mean, delta = centered([v - origin for v in row])
        means.append(mean)
        sums.append(math.sumprod(delta, delta))
    if not any(sums):
        if max(means) == min(means):
            return math.nan, math.nan
        return math.inf, 0.0 if pooled else math.nan
    if pooled:
        overall = math.sumprod(means, sizes) / n
        between = sum(
            size * (mean - overall) ** 2 for size, mean in zip(sizes, means)
        )
        f = (between / (k - 1)) / (sum(sums) / (n - k))
        return f, _f_tail(f, k - 1, n - k)

    if not all(sums):
        return math.nan, math.nan
    # Welch weights are inverse variances of the individual sample means.
    weights = [size * (size - 1) / ss for size, ss in zip(sizes, sums)]
    total = sum(weights)
    overall = math.sumprod(means, weights) / total
    between = sum(w * (mean - overall) ** 2 for w, mean in zip(weights, means))
    adjustment = sum(
        (1 - w / total) ** 2 / (size - 1) for w, size in zip(weights, sizes)
    ) / (k * k - 1)
    f = between / ((k - 1) * (1 + 2 * (k - 2) * adjustment))
    return f, _f_tail(f, k - 1, 1 / (3 * adjustment))


def f_oneway(
    *samples, axis=0, equal_var=True, nan_policy="propagate", keepdims=False
):
    """Compare independent means by one-way ANOVA or Welch's ANOVA."""
    if not isinstance(equal_var, bool):
        raise TypeError("equal_var must be boolean")
    return compare_groups(
        samples,
        axis,
        nan_policy,
        keepdims,
        lambda groups: _anova(groups, equal_var),
        _Anova,
    )


def _bartlett(groups):
    df = [len(group) - 1 for group in groups]
    if not all(df):
        return math.nan, math.nan
    std = [_mean_std(row, 1)[1] for row in groups]
    if not all(map(math.isfinite, std)) or not any(std):
        return math.nan, math.nan
    if not all(std):
        return math.inf, 0.0
    # Work with ratios to the largest deviation instead of forming large
    # variances directly. A common scale cancels from the likelihood ratio.
    scale = max(std)
    ratios = [v / scale for v in std]
    total = sum(df)
    pooled = sum(w * r * r for w, r in zip(df, ratios)) / total
    k = len(groups)
    correction = 1 + (sum(1 / v for v in df) - 1 / total) / (3 * (k - 1))
    logs = [
        math.log(r) if r else math.log(v) - math.log(scale)
        for r, v in zip(ratios, std)
    ]
    score = max(
        0.0,
        (total * math.log(pooled) - 2 * math.sumprod(df, logs)) / correction,
    )
    return score, gamma_tail((k - 1) / 2, score / 2, upper=True)


def bartlett(*samples, axis=0, nan_policy="propagate", keepdims=False):
    """Test equality of population variances under normality."""
    return compare_groups(
        samples, axis, nan_policy, keepdims, _bartlett, _Bartlett
    )


def levene(
    *samples,
    center="median",
    proportiontocut=0.05,
    axis=0,
    nan_policy="propagate",
    keepdims=False,
):
    """Compare group spreads using absolute deviations from each center."""
    if center not in ("mean", "median", "trimmed"):
        raise ValueError("Expected mean, median or trimmed center")
    if center == "trimmed" and not 0 <= proportiontocut < 0.5:
        raise ValueError("proportiontocut must be in [0,0.5)")

    def calculate(groups):
        deviations = []
        for row in groups:
            if center == "mean":
                deviations.append(list(map(abs, centered(row)[1])))
                continue
            if center == "trimmed":
                # Only the center is trimmed. The absolute deviations
                # still include every observation in the original group.
                cut = int(len(row) * proportiontocut)
                subset = sorted(row)[cut : len(row) - cut] if cut else row
                middle = sum(subset) / len(subset)
            else:
                middle = median(row)
            deviations.append([abs(v - middle) for v in row])
        return _anova(deviations)

    return compare_groups(
        samples, axis, nan_policy, keepdims, calculate, _Levene
    )
