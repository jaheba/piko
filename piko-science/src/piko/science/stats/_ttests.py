"""Student tests for real samples."""

import math
from collections import namedtuple

from piko.science._axis import (
    Vectors,
    floats,
    independent_vectors,
    paired_sample,
    paired_vectors,
    real_array,
)
from piko.science._center import restore_scale, scale_exponent
from piko.science._probability import student_isf, student_pvalue
from piko.science.stats._correlation import _alternative, _ConfidenceInterval
from piko.science.stats._sample import (
    _check_policy,
    _deviations,
    _mean_std,
    _sample,
)


class TtestResult(namedtuple("TtestResult", "statistic pvalue")):
    """Student test result with degrees of freedom and a confidence interval."""

    def confidence_interval(self, confidence_level=0.95):
        """Return the interval for the mean or difference between means."""
        if not 0 <= confidence_level <= 1:
            raise ValueError("confidence_level must be in [0,1]")
        probability = 1 - confidence_level
        if self._alternative == "two-sided":
            probability /= 2

        def interval(df, mean, se, exponent):
            if math.isnan(df):
                return math.nan, math.nan
            delta = student_isf(probability, df) * se
            low = -math.inf if self._alternative == "less" else mean - delta
            high = math.inf if self._alternative == "greater" else mean + delta
            return restore_scale(low, int(exponent)), restore_scale(
                high, int(exponent)
            )

        if not hasattr(self.df, "shape") or not self.df.shape:
            return _ConfidenceInterval(
                *interval(self.df, self._estimate, self._error, self._exponent)
            )
        lows, highs = [], []
        for df, mean, se, exponent in zip(
            self.df._flat(),
            self._estimate._flat(),
            self._error._flat(),
            self._exponent._flat(),
            strict=True,
        ):
            low, high = interval(df, mean, se, exponent)
            lows.append(low)
            highs.append(high)
        return _ConfidenceInterval(
            floats(lows, self.df.shape), floats(highs, self.df.shape)
        )


def _statistic(difference, error):
    if error:
        return difference / error
    if not difference or math.isnan(difference):
        return math.nan
    return math.copysign(math.inf, difference)


def _results(vectors, estimates, alternative, keepdims, popmean=0):
    # Form the ratio and interval endpoints in scaled units. The mean
    # difference and standard error may each exceed the float range.
    columns = [[] for _ in range(6)]
    for mean, error, df, exponent in estimates:
        statistic = _statistic(mean - restore_scale(popmean, -exponent), error)
        probability = student_pvalue(statistic, df, alternative)
        for column, value in zip(
            columns,
            (statistic, probability, df, mean, error, exponent),
            strict=True,
        ):
            column.append(float(value))
    t, p, df, means, errors, exponents = [
        vectors.reduced(c, keepdims) for c in columns
    ]
    result = TtestResult(t, p)
    result.df = df
    result._alternative = alternative
    result._estimate, result._error = means, errors
    result._exponent = exponents
    return result


def _one_sample(sample, exponent=0):
    if not sample or any(map(math.isnan, sample)):
        return math.nan, math.nan, math.nan, 0
    if len(sample) == 1:
        return float(sample[0]), math.nan, 0, exponent
    mean, std, _, shift = _deviations(sample, 1)
    return (
        mean,
        std / math.sqrt(len(sample)),
        len(sample) - 1,
        exponent + shift,
    )


def _scaled_pair(x, y):
    """Use common units before subtracting observations or pooling errors."""
    largest = max(max(map(abs, x), default=0), max(map(abs, y), default=0))
    exponent = scale_exponent(largest)
    if exponent:
        x = [math.ldexp(v, -exponent) for v in x]
        y = [math.ldexp(v, -exponent) for v in y]
    return x, y, exponent


def ttest_1samp(
    a,
    popmean,
    axis=0,
    nan_policy="propagate",
    alternative="two-sided",
    *,
    keepdims=False,
):
    """Test a sample mean against a scalar population mean."""
    _alternative(alternative)
    _check_policy(nan_policy)
    if not isinstance(popmean, (int, float)):
        raise NotImplementedError("Expected a scalar population mean")
    vectors = Vectors(real_array(a), axis)
    estimates = (_one_sample(_sample(row, nan_policy)) for row in vectors)
    return _results(vectors, estimates, alternative, keepdims, popmean)


def ttest_rel(
    a,
    b,
    axis=0,
    nan_policy="propagate",
    alternative="two-sided",
    *,
    keepdims=False,
):
    """Test whether the mean of paired differences is zero."""
    _alternative(alternative)
    _check_policy(nan_policy)
    xs, ys = paired_vectors(a, b, axis)

    def estimates():
        for left, right in zip(xs, ys, strict=True):
            x, y = paired_sample(left, right, nan_policy)
            x, y, exponent = _scaled_pair(x, y)
            yield _one_sample([u - v for u, v in zip(x, y)], exponent)

    return _results(xs, estimates(), alternative, keepdims)


def _two_samples(mean1, std1, n1, mean2, std2, n2, equal_var):
    difference = mean1 - mean2
    if n1 < 1 or n2 < 1:
        return (math.nan,) * 3
    if equal_var:
        df = n1 + n2 - 2
        if not df:
            return difference, math.nan, 0
        # A singleton contributes no residual sum of squares.
        x = math.sqrt(n1 - 1) * std1 if n1 > 1 else 0.0
        y = math.sqrt(n2 - 1) * std2 if n2 > 1 else 0.0
        error = math.hypot(x, y) * math.sqrt((1 / n1 + 1 / n2) / df)
    elif n1 == 1 or n2 == 1:
        return difference, math.nan, 1
    else:
        x, y = std1 / math.sqrt(n1), std2 / math.sqrt(n2)
        error = math.hypot(x, y)
        # Welch-Satterthwaite with terms scaled before taking fourth powers.
        df = (
            1 / ((x / error) ** 4 / (n1 - 1) + (y / error) ** 4 / (n2 - 1))
            if error
            else 1
        )
    return difference, error, df


def _summary(row, trim):
    n = len(row)
    cut = int(trim * n)
    if cut == 0:
        mean, std = _mean_std(row, 1)
        return mean, std, n
    # Yuen's test combines a trimmed mean and a winsorized variance.
    values = sorted(row)
    middle = values[cut : n - cut]
    values[:cut] = [middle[0]] * cut
    values[-cut:] = [middle[-1]] * cut
    return (
        sum(middle) / len(middle),
        _mean_std(values, 2 * cut + 1)[1],
        len(middle),
    )


def ttest_ind(
    a,
    b,
    *,
    axis=0,
    equal_var=True,
    nan_policy="propagate",
    alternative="two-sided",
    trim=0,
    method=None,
    keepdims=False,
):
    """Compare independent means using pooled or Welch standard errors."""
    _alternative(alternative)
    _check_policy(nan_policy)
    if method is not None:
        raise NotImplementedError("Resampling methods are unsupported")
    if not 0 <= trim < 0.5:
        raise ValueError("trim must be in [0,0.5)")
    xs, ys = independent_vectors((a, b), axis)

    def estimates():
        for x, y in zip(xs, ys, strict=True):
            x, y, exponent = _scaled_pair(
                _sample(x, nan_policy), _sample(y, nan_policy)
            )
            yield (
                *_two_samples(
                    *_summary(x, trim), *_summary(y, trim), equal_var
                ),
                exponent,
            )

    return _results(xs, estimates(), alternative, keepdims)


_FromStats = namedtuple("Ttest_indResult", "statistic pvalue")


def ttest_ind_from_stats(
    mean1,
    std1,
    nobs1,
    mean2,
    std2,
    nobs2,
    equal_var=True,
    alternative="two-sided",
):
    """Test independent means from scalar means, sample deviations and counts."""
    _alternative(alternative)
    left, right, _ = _scaled_pair((mean1, std1), (mean2, std2))
    difference, error, df = _two_samples(
        *left, nobs1, *right, nobs2, equal_var
    )
    t = _statistic(difference, error)
    return _FromStats(t, student_pvalue(t, df, alternative))
