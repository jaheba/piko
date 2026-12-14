"""Gaussian mixtures in centered, whitened coordinates."""

import math
from bisect import bisect_left, bisect_right

from piko.science.linalg._matrix import substitute
from piko.science.stats._gaussian import density_exp
from piko.science.stats._gaussian_groups import Groups, direct


def _positive_pairs(points, weights):
    return [(x, w) for x, w in zip(points, weights) if w]


def _whiten(points, center, lower):
    clean = [[v - m for v, m in zip(point, center)] for point in points]
    substitute(lower, clean, True)
    return list(map(tuple, clean))


def _energy(a, b):
    if len(a) == 1:
        d = a[0] - b[0]
    else:
        d = math.dist(a, b)
    return -0.5 * d * d


def _log_sum(values):
    top = max(values)
    if top == -math.inf:
        return top
    return top + math.log(sum(math.exp(x - top) for x in values))


class Mixture:
    """Precompute the shared coordinate transform and log normalization."""

    def __init__(self, points, weights, center, lower):
        self.lower = lower
        self.center = center
        self.log_norm = -0.5 * len(center) * math.log(math.tau) - sum(
            math.log(row[i]) for i, row in enumerate(lower)
        )
        self.norm = density_exp(self.log_norm)
        samples = _whiten(points, center, lower)
        self.pairs = _positive_pairs(samples, weights)
        self.log_pairs = [(p, math.log(w)) for p, w in self.pairs]
        if len(center) == 1:
            self.groups = None
            self.pairs.sort()
            self.locations = [p[0] for p, _ in self.pairs]
            self.weights = [w for _, w in self.pairs]

    def _one(self, x):
        # Exponentials outside 39 standard deviations round to zero.
        sample = self.locations
        start = bisect_left(sample, x - 39)
        end = bisect_right(sample, x + 39)
        return direct(x, sample[start:end], self.weights[start:end])

    def evaluate(self, points, log=False):
        if (
            not log
            and len(self.center) == 1
            and len(self.locations) >= 512
            and len(points) >= 128
            and self.groups is None
        ):
            self.groups = Groups(self.locations, self.weights)
        for point in _whiten(points, self.center, self.lower):
            if log or not math.isfinite(self.norm):
                value = self.log_norm + _log_sum(
                    [lw + _energy(point, y) for y, lw in self.log_pairs]
                )
                yield value if log else density_exp(value)
            elif len(point) == 1:
                if self.groups is None:
                    yield self.norm * self._one(point[0])
                else:
                    yield self.norm * self.groups.evaluate(
                        point[0], self.locations, self.weights
                    )
            else:
                exp = math.exp
                dist = math.dist
                yield self.norm * sum(
                    w * exp(-0.5 * (d := dist(point, y)) * d)
                    for y, w in self.pairs
                )
