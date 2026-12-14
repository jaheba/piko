"""Accelerate repeated queries of dense one-dimensional Gaussian mixtures."""

import math
from bisect import bisect_left, bisect_right


def direct(x, sample, weights):
    exp = math.exp
    return math.sumprod(
        weights, [exp(-0.5 * (x - y) * (x - y)) for y in sample]
    )


def _expansion(sample, weights, center):
    # For query offset t and sample offset u from the same center,
    # exp(-(t-u)^2/2) = exp(-t^2/2) exp(-u^2/2) exp(t*u).
    # Retain moments through degree 37. For |t| <= 9.5 and |u| <= 1/2,
    # the relative Taylor remainder is at most exp(4.75)*4.75^38/38!.
    shifts = [x - center for x in sample]
    terms = [w * math.exp(-0.5 * u * u) for w, u in zip(weights, shifts)]
    coefficients = [sum(terms)]
    for i in range(1, 38):
        terms = [v * u for v, u in zip(terms, shifts)]
        coefficients.append(sum(terms) / math.factorial(i))
    coefficients.reverse()
    return coefficients


class Groups:
    """Summarize dense spans of at most one standard deviation."""

    def __init__(self, sample, weights):
        self.groups = []
        self.starts = []
        self.ends = []
        lo = 0
        n = len(sample)
        while lo < n:
            hi = bisect_right(sample, sample[lo] + 1.0, lo + 1)
            if hi - lo < 48:
                # Coalesce consecutive sparse regions for direct evaluation.
                hi = lo + 1
                while hi + 47 < n and sample[hi + 47] - sample[hi] > 1.0:
                    hi += 1
                if hi + 47 >= n:
                    hi = n
                center = 0.0
                coefficients = None
            else:
                center = sample[lo] + 0.5 * (sample[hi - 1] - sample[lo])
                coefficients = _expansion(
                    sample[lo:hi], weights[lo:hi], center
                )
            self.groups.append((lo, hi, center, coefficients))
            self.starts.append(lo)
            self.ends.append(hi)
            lo = hi

    def evaluate(self, x, sample, weights):
        # A single nearby term lower-bounds the density. Because weights
        # sum to one, all omitted terms combined contribute at most
        # exp(-40) times this bound. Keep direct evaluation for far tails.
        pos = bisect_left(sample, x)
        if pos and (
            pos == len(sample) or x - sample[pos - 1] < sample[pos] - x
        ):
            pos -= 1
        distance = x - sample[pos]
        radius = math.sqrt(
            distance * distance + 80 - 2 * math.log(weights[pos])
        )
        lo = bisect_left(sample, x - radius)
        hi = bisect_right(sample, x + radius)
        start = bisect_right(self.ends, lo)
        end = bisect_left(self.starts, hi)
        result = 0.0
        for i, j, center, coefficients in self.groups[start:end]:
            t = x - center
            if coefficients is None or abs(t) > 9.5:
                a, b = max(i, lo), min(j, hi)
                result += direct(x, sample[a:b], weights[a:b])
            else:
                value = 0.0
                for c in coefficients:
                    value = value * t + c
                result += math.exp(-0.5 * t * t) * value
        return result
