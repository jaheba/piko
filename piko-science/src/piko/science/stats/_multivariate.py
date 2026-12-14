"""Gaussian log densities and sampling on affine subspaces."""

import math
import sys
from itertools import batched

from piko.science._axis import floats, real_array
from piko.science.stats._gaussian import (
    density_exp,
    dimensions_to_keep,
    draw_shape,
    finite,
    generator,
    moments,
)

from piko import np


def _parameters(mean, cov):
    c = finite(1.0 if cov is None else cov)
    if mean is None:
        d = 1 if c.ndim < 2 else c.shape[0]
        m = np.zeros(d)
    else:
        m = finite(mean)
        d = m.size
    if not d or m.ndim > 1:
        raise ValueError("Expected a nonempty mean vector")
    if c.ndim == 0:
        c = np.eye(d) * c.item()
    elif c.shape == (d,):
        c = np.eye(d) * c
    if c.shape != (d, d):
        raise ValueError("Covariance shape does not match the mean")
    return m.reshape(d), c


def _squeeze(values, shape):
    shape = tuple(i for i in shape if i != 1)
    return floats(values, shape) if shape else values[0]


def _query_array(x, d):
    a = real_array(x)
    if not a.ndim or (a.ndim == 1 and d == 1):
        a = a.reshape(a.shape + (1,))
    if a.shape[-1] not in (1, d):
        raise ValueError("Expected a final axis matching the mean")
    return a


def _queries(x, d):
    a = _query_array(x, d)
    points = (
        batched(a._flat(), d)
        if a.shape[-1] == d
        else ((x,) * d for x in a._flat())
    )
    return points, a.shape[:-1]


class _FrozenNormal:
    """Multivariate normal with cached spectral factors."""

    def __init__(self, mean, cov, allow_singular, seed):
        from piko.science.linalg import LinAlgError, eigh

        self.mean, self.cov = _parameters(mean, cov)
        self.dim = self.mean.size
        self.allow_singular = allow_singular
        self._random = seed
        self.maxpts = 1000000 * self.dim
        self.abseps = self.releps = 1.0e-5
        self._rectangles = None
        # A common threshold determines the pseudo-determinant, inverse
        # square root, null space and support check for singular inputs.
        values, basis = eigh(self.cov)
        values = values.tolist()
        tolerance = 1.0e6 * sys.float_info.epsilon * max(map(abs, values))
        if min(values) < -tolerance:
            raise ValueError("Covariance must be positive semidefinite")
        self._support_tol = 1000 * tolerance
        self._null = []
        self._whiten = []
        self._color = []
        logs = []
        for value, vector in zip(values, basis.T.tolist()):
            if value <= tolerance:
                if not allow_singular:
                    raise LinAlgError("Covariance must be positive definite")
                self._null.append(vector)
                continue
            root = math.sqrt(value)
            self._whiten.append([v / root for v in vector])
            self._color.append([v * root for v in vector])
            logs.append(math.log(value))
        self._constant = -0.5 * (
            len(logs) * math.log(math.tau) + math.fsum(logs)
        )

    def _log(self, point, mean):
        delta = [x - y for x, y in zip(point, mean)]
        if (
            self._null
            and math.hypot(*(math.sumprod(row, delta) for row in self._null))
            >= self._support_tol
        ):
            return -math.inf
        z = [math.sumprod(row, delta) for row in self._whiten]
        return self._constant - 0.5 * math.sumprod(z, z)

    def _density(self, x, log):
        points, shape = _queries(x, self.dim)
        mean = self.mean.tolist()
        values = [self._log(point, mean) for point in points]
        if not log:
            values = list(map(density_exp, values))
        return _squeeze(values, shape)

    def logpdf(self, x):
        """Return log density, using the pseudo-determinant for singular models."""
        return self._density(x, True)

    def pdf(self, x):
        """Return the density on the support of the distribution."""
        return self._density(x, False)

    def _box(self, x, lower_limit, rng, log):
        from piko.np._array import _broadcast_shape, _result
        from piko.science.stats._normal_box import NormalBox

        if self._rectangles is None:
            self._rectangles = NormalBox(self.cov.tolist())
        if rng is None:
            self._random = generator(self._random)
            rng = self._random
        else:
            rng = generator(rng)
        high = _query_array(x, self.dim)
        low = _query_array(
            -math.inf if lower_limit is None else lower_limit, self.dim
        )
        shape = _broadcast_shape(high, low)[:-1] + (self.dim,)
        mean = self.mean.tolist()
        values = []
        complex_output = False
        for a, b in zip(
            batched(low._broadcast(shape), self.dim),
            batched(high._broadcast(shape), self.dim),
        ):
            left = [x - m for x, m in zip(a, mean)]
            right = [x - m for x, m in zip(b, mean)]
            p = self._rectangles.probability(
                left, right, rng, self.maxpts, self.abseps, self.releps
            )
            if log:
                if p < 0:
                    p = complex(math.log(-p), math.pi)
                    complex_output = True
                else:
                    p = math.log(p) if p else -math.inf
            values.append(p)
        if complex_output:
            return _result(
                values, tuple(n for n in shape[:-1] if n != 1), "complex128"
            )
        return _squeeze(values, shape[:-1])

    def cdf(self, x, *, lower_limit=None, rng=None):
        """Return signed probabilities of boxes with the supplied upper bounds."""
        return self._box(x, lower_limit, rng, False)

    def logcdf(self, x, *, lower_limit=None, rng=None):
        """Return the principal logarithm of each box probability."""
        return self._box(x, lower_limit, rng, True)

    def entropy(self):
        """Return differential entropy on the support."""
        return 0.5 * len(self._whiten) - self._constant

    def marginal(self, dimensions):
        """Retain the requested components in their supplied order."""
        keep = dimensions_to_keep(dimensions, self.dim)
        return _FrozenNormal(
            self.mean[keep],
            self.cov[keep][:, keep],
            self.allow_singular,
            self._random,
        )

    def rvs(self, size=1, random_state=None):
        """Draw samples with components on the last axis."""
        shape = draw_shape(size)
        if random_state is None:
            self._random = generator(self._random)
            rng = self._random
        else:
            rng = generator(random_state)
        count = math.prod(shape)
        rank = len(self._color)
        mean = self.mean.tolist()
        if not rank:
            return _squeeze(mean * count, shape + (self.dim,))
        noise = rng.standard_normal((count, rank))
        rows = list(zip(*self._color))
        values = [
            m + math.sumprod(row, z)
            for z in batched(noise._flat(), rank)
            for m, row in zip(mean, rows)
        ]
        return _squeeze(values, shape + (self.dim,))


class _MultivariateNormal:
    """Multivariate Gaussian distribution with optional singular covariance."""

    def __call__(
        self,
        mean=None,
        cov=1,
        allow_singular=False,
        seed=None,
        *,
        maxpts=None,
        abseps=1.0e-5,
        releps=1.0e-5,
    ):
        """Fix a distribution and reuse its factorization."""
        model = _FrozenNormal(mean, cov, allow_singular, seed)
        if maxpts is not None:
            model.maxpts = maxpts
        model.abseps = abseps
        model.releps = releps
        return model

    def pdf(self, x, mean=None, cov=1, allow_singular=False):
        """Return the multivariate density."""
        return self(mean, cov, allow_singular).pdf(x)

    def logpdf(self, x, mean=None, cov=1, allow_singular=False):
        """Return the log of the multivariate density."""
        return self(mean, cov, allow_singular).logpdf(x)

    def cdf(
        self,
        x,
        mean=None,
        cov=1,
        allow_singular=False,
        maxpts=None,
        abseps=1.0e-5,
        releps=1.0e-5,
        *,
        lower_limit=None,
        rng=None,
    ):
        """Return multivariate cumulative probabilities."""
        return self(
            mean,
            cov,
            allow_singular,
            maxpts=maxpts,
            abseps=abseps,
            releps=releps,
        ).cdf(x, lower_limit=lower_limit, rng=rng)

    def logcdf(
        self,
        x,
        mean=None,
        cov=1,
        allow_singular=False,
        maxpts=None,
        abseps=1.0e-5,
        releps=1.0e-5,
        *,
        lower_limit=None,
        rng=None,
    ):
        """Return logarithms of multivariate cumulative probabilities."""
        return self(
            mean,
            cov,
            allow_singular,
            maxpts=maxpts,
            abseps=abseps,
            releps=releps,
        ).logcdf(x, lower_limit=lower_limit, rng=rng)

    def entropy(self, mean=None, cov=1):
        """Return the differential entropy."""
        return self(mean, cov, True).entropy()

    def marginal(self, dimensions, mean=None, cov=1, allow_singular=False):
        """Return a frozen marginal distribution."""
        return self(mean, cov, allow_singular).marginal(dimensions)

    def rvs(self, mean=None, cov=1, size=1, random_state=None):
        """Draw one or more random samples."""
        return self(mean, cov, True, random_state).rvs(size)

    def fit(self, x, fix_mean=None, fix_cov=None):
        """Fit mean and covariance to observations in rows by maximum likelihood."""
        a = finite(x)
        if a.ndim != 2 or not a.size:
            raise ValueError("Expected a nonempty matrix of observations")
        d = a.shape[1]
        m = None if fix_mean is None else finite(fix_mean)
        if m is not None and m.shape != (d,):
            raise ValueError("Expected a fixed mean vector")
        if fix_cov is None:
            return moments(a.T, mean=m)
        c = finite(fix_cov)
        if c.shape != (d, d) or not all(
            math.isclose(x, y, abs_tol=1.0e-14)
            for x, y in zip(c._flat(), c.T._flat())
        ):
            raise ValueError("Expected a symmetric fixed covariance")
        self(m, c, True)
        return (a.mean(axis=0) if m is None else m), c


multivariate_normal = _MultivariateNormal()
