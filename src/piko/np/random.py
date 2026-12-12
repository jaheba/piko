"""Sampling from Python's standard-library random generator."""

import math
import random as _random

from piko.np._array import _shape, _view


def _sample(draw, size, dtype):
    if size is None:
        return draw()
    shape = _shape(size)
    return _view([draw() for _ in range(math.prod(shape))], shape, dtype)


class Generator:
    def __init__(self, seed=None):
        self._random = _random.Random(seed)

    def uniform(self, low=0.0, high=1.0, size=None):
        if high < low:
            raise ValueError("high must be at least low")
        return _sample(
            lambda: self._random.uniform(low, high), size, "float64"
        )

    def normal(self, loc=0.0, scale=1.0, size=None):
        if scale < 0:
            raise ValueError("scale must be nonnegative")
        return _sample(lambda: self._random.gauss(loc, scale), size, "float64")

    def integers(self, low, high=None, size=None):
        if high is None:
            low, high = 0, low
        if high <= low:
            raise ValueError("high must be greater than low")
        return _sample(
            lambda: self._random.randrange(low, high), size, "int64"
        )


def default_rng(seed=None):
    return Generator(seed)
