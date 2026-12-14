"""Inverse regularized beta probabilities on the real unit interval."""

import math

from piko.science._special import _ndtri
from piko.science._tails import beta_log_factor, beta_log_tail, log_beta


def _initial(a, b, log_p, upper):
    total = a + b
    mean = a / total
    if not upper or a < 1:
        # The leading term of the lower tail gives a relative starting
        # point even when the answer is far below machine epsilon.
        lower = math.log1p(-math.exp(log_p)) if upper else log_p
        log_x = (lower + math.log(a) + log_beta(a, b)) / a
        if log_x < math.log(0.25 * mean):
            return math.exp(log_x)
    z = _ndtri(math.exp(log_p))
    sigma = math.sqrt(mean * (1 - mean) / (total + 1))
    guess = mean + (z if upper else -z) * sigma
    if upper and a < 1:
        guess = max(guess, -log_p / total)
    return min(0.5, max(0.25 * mean, guess))


def _solve(a, b, log_p, upper):
    # Solve on [0, 1/2] so both x and 1-x retain relative accuracy.
    x = _initial(a, b, log_p, upper)
    if x == 0:
        return 0.0
    lo, hi = 0.0, 0.5
    for _ in range(100):
        value = beta_log_tail(a, b, x, upper)
        if value == log_p:
            return x
        if (value > log_p) == upper:
            lo = x
        else:
            hi = x
        # Newton update on log probability. The scaled beta density
        # is x(1-x) times the derivative of the lower tail.
        log_ratio = value - beta_log_factor(a, b, x)
        if log_ratio < 700:
            step = (value - log_p) * math.exp(log_ratio) * (1 - x)
            candidate = x * (1 + step if upper else 1 - step)
            if abs(step) < 2e-15 or candidate == x:
                return x
            if lo < candidate < hi:
                x = candidate
                continue
        x = lo + (hi - lo) * 0.5
        if x == lo or x == hi:
            return x
    raise ArithmeticError("Inverse incomplete beta failed to converge")


def beta_quantiles(a, b, p, upper=False):
    """Return a beta quantile and its complement with relative accuracy."""
    if not (a > 0 and b > 0 and 0 <= p <= 1) or a == b == math.inf:
        return math.nan, math.nan
    if p == 0 or p == 1:
        return (1.0, 0.0) if (p == 0) == upper else (0.0, 1.0)
    if math.isinf(a) or math.isinf(b):
        return float(math.isinf(a)), float(math.isinf(b))
    if a == 1:
        value = (math.log(p) if upper else math.log1p(-p)) / b
        return -math.expm1(value), math.exp(value)
    if b == 1:
        value = (math.log1p(-p) if upper else math.log(p)) / a
        return math.exp(value), -math.expm1(value)
    if p > 0.5:
        upper = not upper
        p = 1 - p
    target = math.log(p)
    center = beta_log_tail(a, b, 0.5, upper)
    if target == center:
        return 0.5, 0.5
    if (target > center) == upper:
        x = _solve(a, b, target, upper)
        return x, 1 - x
    y = _solve(b, a, target, not upper)
    return 1 - y, y


def beta_inverse(a, b, p, upper=False):
    """Invert the requested beta tail without rounding a small p away."""
    return beta_quantiles(a, b, p, upper)[0]
