"""Tail probabilities for correlation and Student t tests."""

import math
from functools import lru_cache


def _beta_fraction(a, b, x):
    # DLMF 8.17.22, evaluated with the modified Lentz recurrence.
    # The caller selects the rapidly converging side by symmetry.
    numerator = 1.0
    denominator = 0.0
    result = 1.0
    for m in range(8192):
        k = a + 2 * m
        odd = -(a + m) * (a + b + m) * x / (k * (k + 1))
        even = (m + 1) * (b - m - 1) * x / ((k + 1) * (k + 2))
        previous = result
        for coefficient in (odd, even):
            numerator = (1 + coefficient / numerator) or 1e-300
            denominator = 1 / ((1 + coefficient * denominator) or 1e-300)
            result *= numerator * denominator
        if abs(previous - result) <= 2e-15 * abs(result):
            return 1 / result
    raise ArithmeticError(
        "Incomplete beta continued fraction failed to converge"
    )


@lru_cache(maxsize=128)
def _log_normalizer(a):
    # Avoid subtracting two large, nearly equal log-gamma values.
    if a >= 100:
        return (
            0.5 * math.log(a / math.pi)
            - 1 / (8 * a)
            + 1 / (192 * a**3)
            - 1 / (640 * a**5)
        )
    return math.lgamma(a + 0.5) - math.lgamma(a) - math.lgamma(0.5)


def correlation_pvalue(r, n, alternative, *, regression=False):
    """Compute I_(1-r²)((n-2)/2, 1/2), retaining both tails near |r|=1."""
    if n <= 2 or math.isnan(r):
        return math.nan
    a = (n - 2) / 2
    magnitude = abs(r)
    # Match linregress's 1e-20 guard in the Student t denominator.
    x = (1 - magnitude + (1e-20 if regression else 0.0)) * (1 + magnitude)
    if magnitude == 0 or x == 0:
        two_sided = 1.0 if magnitude == 0 else 0.0
    else:
        two_sided = _half_beta(a, x, magnitude)
    return _tail(r, two_sided, alternative)


def _half_beta(a, x, root_complement):
    # Both x and sqrt(1-x) are supplied so neither endpoint depends on
    # a subtraction between nearly equal floating point numbers.
    complement = root_complement * root_complement
    log_x = math.log1p(-complement) if root_complement < 0.5 else math.log(x)
    factor = math.exp(
        _log_normalizer(a) + a * log_x + math.log(root_complement)
    )
    if x < (a + 1) / (a + 2.5):
        return factor * _beta_fraction(a, 0.5, x) / a
    return 1 - 2 * factor * _beta_fraction(0.5, a, complement)


def _tail(statistic, two_sided, alternative):
    if alternative == "two-sided":
        return two_sided
    if (statistic > 0) == (alternative == "greater"):
        return two_sided / 2
    return 1 - two_sided / 2


def student_pvalue(t, df, alternative):
    """Compute a Student tail directly, even for large finite t."""
    if not df > 0 or math.isnan(t):
        return math.nan
    if t == 0:
        return 1.0 if alternative == "two-sided" else 0.5
    if math.isinf(t):
        return _tail(t, 0.0, alternative)
    if df == 1:
        two_sided = 2 * math.atan2(1.0, abs(t)) / math.pi
    elif df == math.inf:
        two_sided = math.erfc(abs(t) / math.sqrt(2))
    else:
        root = math.sqrt(df)
        length = math.hypot(root, t)
        x = (root / length) ** 2
        if not x:
            return _tail(t, 0.0, alternative)
        two_sided = _half_beta(df / 2, x, abs(t) / length)
    return _tail(t, two_sided, alternative)


@lru_cache(maxsize=128)
def student_isf(probability, df):
    """Invert the upper Student tail, reusing repeated confidence levels."""
    if not df > 0 or not 0 <= probability <= 1:
        return math.nan
    if probability == 0:
        return math.inf
    if probability == 1:
        return -math.inf
    if probability > 0.5:
        return -student_isf(1 - probability, df)
    if probability == 0.5:
        return 0.0

    from piko.science.optimize import brentq

    def objective(t):
        return student_pvalue(t, df, "greater") - probability

    upper = 1.0
    while objective(upper) > 0:
        upper *= 2
    return brentq(objective, 0, upper, xtol=1e-14)
