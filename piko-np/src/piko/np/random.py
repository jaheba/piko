"""Sampling from Python's standard-library random generator."""

import math
import random as _random

from piko.np._array import _shape, _view, asarray


def _sample(draw, size, dtype):
    if size is None:
        return draw()
    shape = _shape(size)
    return _view([draw() for _ in range(math.prod(shape))], shape, dtype)


class Generator:
    """Independent stream of samples using Python's random generator."""

    def __init__(self, seed=None):
        """Initialize a private random stream with the optional seed."""
        self._random = _random.Random(seed)

    def uniform(self, low=0.0, high=1.0, size=None):
        """Draw uniform samples between low and high."""
        if high < low:
            raise ValueError("high must be at least low")
        return _sample(
            lambda: self._random.uniform(low, high), size, "float64"
        )

    def normal(self, loc=0.0, scale=1.0, size=None):
        """Draw normal samples with mean loc and standard deviation scale."""
        if scale < 0:
            raise ValueError("scale must be nonnegative")
        return _sample(lambda: self._random.gauss(loc, scale), size, "float64")

    def integers(self, low, high=None, size=None):
        """Draw integers from low inclusive to high exclusive.

        With one bound, draw from zero up to but excluding that bound.
        """
        if high is None:
            low, high = 0, low
        if high <= low:
            raise ValueError("high must be greater than low")
        return _sample(
            lambda: self._random.randrange(low, high), size, "int64"
        )

    def random(self, size=None):
        """Draw uniform samples in [0, 1), or one float without size."""
        return _sample(self._random.random, size, "float64")

    def standard_normal(self, size=None):
        """Draw normal samples with mean zero and variance one."""
        return self.normal(size=size)

    def choice(self, a, size=None, replace=True, p=None):
        """Draw from a vector or from range(a) for an integer a.

        Supply probabilities in p for weighted sampling with replacement. Omit
        size for a single draw.
        """
        if isinstance(a, int):
            values, target = range(a), "int64"
        else:
            data = asarray(a)
            if data.ndim != 1:
                raise ValueError("expected a vector")
            values, target = data.tolist(), data.dtype
        if not values:
            raise ValueError("empty population")

        if p is not None:
            weights = asarray(p)
            if weights.shape != (len(values),):
                raise ValueError("expected one probability per value")
            p = weights.tolist()
            if any(w < 0 for w in p) or not math.isclose(
                sum(p), 1, abs_tol=1e-7
            ):
                raise ValueError("invalid probabilities")
        if not replace:
            if p is not None:
                raise NotImplementedError(
                    "weighted sampling without replacement"
                )
            shape = () if size is None else _shape(size)
            samples = self._random.sample(values, math.prod(shape))
            return (
                samples[0] if size is None else _view(samples, shape, target)
            )

        return _sample(
            lambda: self._random.choices(values, weights=p)[0], size, target
        )

    def dirichlet(self, alpha, size=None):
        """Draw probability vectors using positive concentrations.

        The last axis contains one component per parameter.
        """
        alpha = asarray(alpha)
        if alpha.ndim != 1 or not alpha.size:
            raise ValueError("expected a nonempty vector")
        parameters = alpha.tolist()
        if any(x <= 0 or not math.isfinite(x) for x in parameters):
            raise ValueError("concentrations must be finite and positive")

        shape = () if size is None else _shape(size)
        data = []
        for _ in range(math.prod(shape)):
            # Normalizing independent gamma samples gives a Dirichlet draw.
            row = [self._random.gammavariate(x, 1.0) for x in parameters]
            total = sum(row)
            if not total or not math.isfinite(total):
                raise ArithmeticError("cannot normalize gamma samples")
            data.extend(x / total for x in row)
        return _view(data, shape + alpha.shape, "float64")


def default_rng(seed=None):
    """Create an independent generator backed by Python's random module.

    A fixed seed makes draws reproducible within Piko. NumPy uses a different
    sequence.
    """
    return Generator(seed)


class RandomState(Generator):
    """Generator with the legacy seed, randint, rand, and randn methods."""

    randint = Generator.integers
    random_sample = Generator.random

    def seed(self, seed=None):
        """Restart this random stream with the given seed."""
        self._random.seed(seed)

    def rand(self, *shape):
        """Draw uniform values in [0, 1) with the given dimensions."""
        return self.random(shape or None)

    def randn(self, *shape):
        """Draw standard normal values with the given dimensions."""
        return self.standard_normal(shape or None)


_rng = RandomState()
seed = _rng.seed
random = random_sample = _rng.random
normal = _rng.normal
uniform = _rng.uniform
randint = _rng.randint
choice = _rng.choice
dirichlet = _rng.dirichlet
standard_normal = _rng.standard_normal
rand = _rng.rand
randn = _rng.randn
