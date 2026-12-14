"""Stable centering for real-valued sample and image statistics."""

import math
import sys


def centered(row):
    """Compute deviations, keeping the residual mean for clustered data."""
    n = len(row)
    mean = sum(row) / n
    if not math.isfinite(mean) and all(map(math.isfinite, row)):
        # Recover when a finite mean has overflowed during summation.
        mean = sum(v / n for v in row)
    delta = [v - mean for v in row]
    # The mean can round to a sample when the spread is small relative
    # to the offset. A second centering pass retains the low-order bits.
    # Check the first deviation to keep this off the usual wide-data path.
    if abs(delta[0]) <= abs(mean) * 0.01 and math.isfinite(mean):
        residual = sum(delta) / n
        if residual and math.isfinite(residual):
            delta = [v - residual for v in delta]
            mean += residual
    return mean, delta


def scale_exponent(largest):
    """Choose a binary scale that keeps fourth powers in range."""
    if largest and not 1e-70 <= largest <= 1e70 and math.isfinite(largest):
        return math.frexp(largest)[1]
    return 0


def scaled_centered(row):
    """Keep scale-free statistics finite even if a deviation would overflow."""
    exponent = scale_exponent(max(map(abs, row)))
    if exponent:
        row = [math.ldexp(x, -exponent) for x in row]
    mean, delta = centered(row)
    return mean, delta, exponent


def restore_scale(value, exponent):
    """Restore the units of a scaled statistic, allowing genuine overflow."""
    if not exponent:
        return value
    try:
        return math.ldexp(value, exponent)
    except OverflowError:
        return math.copysign(math.inf, value)


def deviation_scale(delta, ddof):
    """Compute standard deviation without requiring representable squares."""
    size = len(delta) - ddof
    total = math.sumprod(delta, delta)
    if size <= 0:
        return math.inf if total or any(delta) else math.nan
    variance = total / size
    if sys.float_info.min <= variance < math.inf:
        return math.sqrt(variance)
    # Use a scaled norm only for overflows and subnormal variance.
    largest = max(map(abs, delta))
    if not largest or not math.isfinite(largest):
        return largest
    scaled = [d / largest for d in delta]
    return largest * math.sqrt(math.sumprod(scaled, scaled) / size)
