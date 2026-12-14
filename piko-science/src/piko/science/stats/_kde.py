"""Gaussian kernel density estimation with a shared covariance matrix."""

import math
from bisect import bisect_right
from itertools import accumulate
from operator import index

from piko.science._axis import floats
from piko.science.stats._gaussian import (
    dimensions_to_keep,
    finite,
    generator,
    moments,
)
from piko.science.stats._normal_box import mass

from piko import np


def _matrix(x):
    a = finite(x)
    if a.ndim < 2:
        a = a.reshape(1, a.size)
    if a.ndim != 2:
        raise ValueError("Expected a vector or matrix with samples in columns")
    return a


class gaussian_kde:
    """Estimate a probability density using weighted Gaussian kernels."""

    def __init__(self, dataset, bw_method=None, weights=None):
        """Fit to observations in columns, with one row per variable."""
        from piko.science.linalg import cholesky

        self.dataset = _matrix(dataset)
        self.d, self.n = self.dataset.shape
        if not self.d or self.n < 2 or self.d > self.n:
            raise ValueError(
                "Expected at least two samples and at least as many observations as dimensions"
            )
        if weights is None:
            values = [1.0 / self.n] * self.n
        else:
            w = finite(weights)
            if (
                w.shape != (self.n,)
                or min(w._flat()) < 0
                or max(w._flat()) == 0
            ):
                raise ValueError(
                    "Expected a nonnegative vector of observation weights with positive sum"
                )
            maximum = max(w._flat())
            values = [v / maximum for v in w._flat()]
            total = sum(values)
            values = [v / total for v in values]
        self.weights = floats(values, (self.n,))
        self.neff = 1 / math.sumprod(values, values)
        self._mean, self._cov = moments(self.dataset, weights=values)
        self._lower = cholesky(self._cov, lower=True)
        self._method = "scott"
        self.set_bandwidth(bw_method)

    def scotts_factor(self):
        """Return Scott's bandwidth factor for the effective sample size."""
        return self.neff ** (-1 / (self.d + 4))

    def silverman_factor(self):
        """Return Silverman's multivariate bandwidth factor."""
        return (self.neff * (self.d + 2) / 4) ** (-1 / (self.d + 4))

    def covariance_factor(self):
        """Return the selected multiplier of kernel standard deviations."""
        if self._method == "scott":
            return self.scotts_factor()
        if self._method == "silverman":
            return self.silverman_factor()
        return self._method(self) if callable(self._method) else self._method

    def set_bandwidth(self, bw_method=None):
        """Update the bandwidth while retaining the data covariance."""
        from piko.science.stats._mixture import Mixture

        old = self._method
        if bw_method is not None:
            self._method = bw_method
        try:
            factor = float(self.covariance_factor())
            if not factor > 0 or not math.isfinite(factor):
                raise ValueError("Bandwidth must be finite and positive")
        except TypeError, ValueError, OverflowError:
            self._method = old
            raise
        self.factor = factor
        self.covariance = self._cov * (factor * factor)
        self.cho_cov = self._lower * factor
        self._mix = Mixture(
            self.dataset.T.tolist(),
            self.weights.tolist(),
            self._mean.tolist(),
            self.cho_cov.tolist(),
        )
        self.log_det = -2 * self._mix.log_norm

    @property
    def inv_cov(self):
        """Return the inverse of the kernel covariance."""
        from piko.science.linalg import cho_solve

        return cho_solve((self.cho_cov, True), np.eye(self.d))

    def _query(self, points, log):
        a = _matrix(points)
        if a.shape == (1, self.d):
            a = a.reshape(self.d, 1)
        if a.shape[0] != self.d:
            raise ValueError("Point dimension differs from dataset")
        return floats(
            list(self._mix.evaluate(a.T.tolist(), log)), (a.shape[1],)
        )

    def evaluate(self, points):
        """Evaluate the mixture at the supplied column vectors."""
        return self._query(points, False)

    __call__ = evaluate

    def pdf(self, x):
        """Return the estimated probability density."""
        return self._query(x, False)

    def logpdf(self, x):
        """Return log density using a shifted sum for each query."""
        return self._query(x, True)

    def marginal(self, dimensions):
        """Project the mixture onto a subset of its coordinates."""
        indices = dimensions_to_keep(dimensions, self.d)
        return gaussian_kde(
            self.dataset[indices], bw_method=self.factor, weights=self.weights
        )

    def integrate_box(self, low_bounds, high_bounds, maxpts=None, *, rng=None):
        """Integrate over a box with one pair of limits per variable."""
        from piko.science._axis import real_array
        from piko.science.stats._normal_box import NormalBox

        low, high = real_array(low_bounds), real_array(high_bounds)
        if (
            low.size != self.d
            or high.size != self.d
            or max(low.ndim, high.ndim) > 1
        ):
            raise ValueError("Expected one pair of bounds per variable")
        if self.d == 1:
            return self.integrate_box_1d(low.item(), high.item())
        box = NormalBox(self.covariance.tolist())
        rng = generator(rng)
        total = []
        for point, w in zip(self.dataset.T.tolist(), self.weights._flat()):
            if w:
                a = [x - m for x, m in zip(low._flat(), point)]
                b = [x - m for x, m in zip(high._flat(), point)]
                total.append(w * box.probability(a, b, rng, maxpts))
        return math.fsum(total)

    def integrate_box_1d(self, low, high):
        """Integrate a one-dimensional density between two limits."""
        if self.d != 1:
            raise ValueError("Expected a one-dimensional model")
        sigma = self.cho_cov.item()
        return sum(
            w * mass((low - x) / sigma, (high - x) / sigma)
            for w, x in zip(self.weights._flat(), self.dataset._flat())
        )

    def _overlap(self, cov, points):
        from piko.science.linalg import cholesky
        from piko.science.stats._mixture import Mixture

        lower = cholesky(self.covariance + cov, lower=True)
        kernels = Mixture(
            self.dataset.T.tolist(),
            self.weights.tolist(),
            self._mean.tolist(),
            lower.tolist(),
        )
        return kernels.evaluate(points)

    def integrate_gaussian(self, mean, cov):
        """Integrate against a normal density with the given mean and covariance."""
        m, c = finite(mean), finite(cov)
        if (
            m.size != self.d
            or m.ndim > 2
            or (m.ndim == 2 and 1 not in m.shape)
        ):
            raise ValueError("Mean dimension differs from dataset")
        if self.d == 1 and c.size == 1:
            c = c.reshape(1, 1)
        if c.shape != (self.d, self.d):
            raise ValueError("Covariance shape differs from dataset")
        return next(self._overlap(c, [list(m._flat())]))

    def integrate_kde(self, other):
        """Integrate a product of two kernel density estimates."""
        if self.d != other.d:
            raise ValueError("Datasets must have the same dimension")
        if self.n < other.n:
            return other.integrate_kde(self)
        return math.sumprod(
            other.weights._flat(),
            self._overlap(other.covariance, other.dataset.T.tolist()),
        )

    def resample(self, size=None, seed=None):
        """Draw weighted sample centers plus independent Gaussian perturbations."""
        count = int(self.neff) if size is None else index(size)
        if count < 0:
            raise ValueError("Negative sample size")
        rng = generator(seed)
        if not count:
            return np.empty((self.d, 0))
        # Build the categorical CDF only once for the whole sample.
        cdf = list(accumulate(self.weights._flat()))
        choices = [
            bisect_right(cdf, u * cdf[-1], 0, self.n - 1)
            for u in rng.random(count)._flat()
        ]
        noise = rng.standard_normal((self.d, count))
        return self.dataset[:, choices] + self.cho_cov @ noise
