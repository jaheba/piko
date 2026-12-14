"""Location-scale distributions for real scalar and broadcast parameters."""

import math
from functools import partial

from piko.np._array import _broadcast_shape
from piko.science._axis import floats, real_array
from piko.science.stats import _beta, _discrete, _f, _gamma, _symmetric
from piko.science.stats._sampling import sample


def _evaluate(kernel, *args):
    if all(isinstance(v, (float, int)) for v in args):
        return kernel(*args)
    arrays = [real_array(v) for v in args]
    shape = _broadcast_shape(*arrays)
    values = list(map(kernel, *(a._broadcast(shape) for a in arrays)))
    return floats(values, shape) if shape else values[0]


class _Distribution:
    """Apply scalar distribution kernels to broadcast parameters."""

    def __init__(self, kernels):
        """Keep the same numerical implementation for fixed parameters."""
        self._kernels = kernels

    def rvs(self, *args, size=None, random_state=None, **kwds):
        """Draw samples using an integer seed or a Piko generator."""
        return sample(
            self._kernels, self._params(*args, **kwds), size, random_state
        )

    def cdf(self, x, *args, **kwds):
        """Return the cumulative probability at x."""
        return _evaluate(
            partial(self._kernels.probability, log=False, upper=False),
            x,
            *self._params(*args, **kwds),
        )

    def sf(self, x, *args, **kwds):
        """Return the survival probability above x."""
        return _evaluate(
            partial(self._kernels.probability, log=False, upper=True),
            x,
            *self._params(*args, **kwds),
        )

    def logcdf(self, x, *args, **kwds):
        """Return the natural logarithm of the cumulative probability."""
        return _evaluate(
            partial(self._kernels.probability, log=True, upper=False),
            x,
            *self._params(*args, **kwds),
        )

    def logsf(self, x, *args, **kwds):
        """Return the natural logarithm of the survival probability."""
        return _evaluate(
            partial(self._kernels.probability, log=True, upper=True),
            x,
            *self._params(*args, **kwds),
        )

    def _quantiles(self, q, parameters, upper):
        return _evaluate(
            partial(self._kernels.quantile, upper=upper), q, *parameters
        )

    def ppf(self, q, *args, **kwds):
        """Return the quantile below which probability q lies."""
        return self._quantiles(q, self._params(*args, **kwds), False)

    def isf(self, q, *args, **kwds):
        """Return the quantile above which probability q lies."""
        return self._quantiles(q, self._params(*args, **kwds), True)

    def interval(self, confidence, *args, **kwds):
        """Return the central interval containing the specified probability."""
        if not 0 <= confidence <= 1:
            raise ValueError("confidence must be between zero and one")
        tail = (1 - confidence) / 2
        return self.ppf(tail, *args, **kwds), self.isf(tail, *args, **kwds)

    def stats(self, *args, moments="mv", **kwds):
        """Select mean, variance, skewness and excess kurtosis with mvsk."""
        params = self._params(*args, **kwds)
        results = []
        for kind in "mvsk":
            if kind in moments:
                results.append(
                    _evaluate(
                        partial(self._kernels.moment, kind=kind),
                        *params,
                    )
                )
        return results[0] if len(results) == 1 else tuple(results)

    def mean(self, *args, **kwds):
        """Return the expected value."""
        return self.stats(*args, moments="m", **kwds)

    def var(self, *args, **kwds):
        """Return the variance."""
        return self.stats(*args, moments="v", **kwds)

    def std(self, *args, **kwds):
        """Return the standard deviation."""
        return _evaluate(math.sqrt, self.var(*args, **kwds))

    def median(self, *args, **kwds):
        """Return the median."""
        return self.ppf(0.5, *args, **kwds)

    def support(self, *args, **kwds):
        """Return the lower and upper support limits."""
        return self.interval(1.0, *args, **kwds)


class _Continuous(_Distribution):
    """Continuous distribution with a probability density."""

    def entropy(self, *args, **kwds):
        """Return differential entropy in nats."""
        return _evaluate(self._kernels.entropy, *self._params(*args, **kwds))

    def pdf(self, x, *args, **kwds):
        """Return the probability density."""
        return _evaluate(
            partial(self._kernels.density, log=False),
            x,
            *self._params(*args, **kwds),
        )

    def logpdf(self, x, *args, **kwds):
        """Return the log density without exponentiating first."""
        return _evaluate(
            partial(self._kernels.density, log=True),
            x,
            *self._params(*args, **kwds),
        )


class _Discrete(_Distribution):
    """Probability masses at integer counts shifted by loc."""

    def _quantiles(self, q, parameters, upper):
        if not isinstance(q, (float, int)) and all(
            isinstance(v, (float, int)) for v in parameters
        ):
            q = real_array(q)
            values = _discrete.batch_quantiles(q, *parameters, upper)
            if values is not None:
                return floats(values, q.shape)
        return super()._quantiles(q, parameters, upper)

    def pmf(self, k, *args, **kwds):
        """Return the probability mass at k."""
        return _evaluate(
            partial(self._kernels.mass, log=False),
            k,
            *self._params(*args, **kwds),
        )

    def logpmf(self, k, *args, **kwds):
        """Return the log probability mass at k."""
        return _evaluate(
            partial(self._kernels.mass, log=True),
            k,
            *self._params(*args, **kwds),
        )

    def support(self, *args, **kwds):
        """Return the lower and upper support limits, including loc."""
        params = self._params(*args, **kwds)
        lower = _evaluate(partial(self._kernels.support, upper=False), *params)
        upper = _evaluate(partial(self._kernels.support, upper=True), *params)
        return lower, upper


class _Fixed:
    def rvs(self, size=None, random_state=None):
        """Draw samples using the fixed parameters."""
        return sample(self._kernels, self._parameters, size, random_state)


class _FrozenDiscrete(_Fixed, _Discrete):
    """Count distribution with fixed parameters."""

    def __init__(self, parameters):
        """Store shape and location for subsequent evaluations."""
        super().__init__(_discrete)
        self._parameters = parameters

    def _params(self):
        return self._parameters


class _Binom(_Discrete):
    """Binomial count with n trials and success probability p."""

    def _params(self, n, p, loc=0):
        # The unbounded support is reserved for the Poisson law.
        return _evaluate(lambda v: math.nan if v == math.inf else v, n), p, loc

    def __call__(self, n, p, loc=0):
        """Fix the trial count, probability and location."""
        return _FrozenDiscrete(self._params(n, p, loc))


class _Poisson(_Discrete):
    """Poisson law with nonnegative mean mu."""

    def _params(self, mu, loc=0):
        return math.inf, mu, loc

    def __call__(self, mu, loc=0):
        """Fix the mean and location."""
        return _FrozenDiscrete(self._params(mu, loc))


binom = _Binom(_discrete)
poisson = _Poisson(_discrete)


class _Frozen(_Fixed, _Continuous):
    """Distribution with fixed shape, location and scale parameters."""

    def __init__(self, kernels, parameters):
        """Store shape, location and scale for subsequent evaluations."""
        super().__init__(kernels)
        self._parameters = parameters

    def _params(self):
        return self._parameters


class _Normal(_Continuous):
    """Normal distribution with a location and positive scale."""

    def _params(self, loc=0, scale=1):
        return math.inf, loc, scale

    def __call__(self, loc=0, scale=1):
        """Fix the normal distribution parameters."""
        return _Frozen(self._kernels, self._params(loc, scale))


class _Student(_Continuous):
    """Student distribution with positive degrees of freedom."""

    def _params(self, df, loc=0, scale=1):
        return df, loc, scale

    def __call__(self, df, loc=0, scale=1):
        """Fix degrees of freedom, location and scale."""
        return _Frozen(self._kernels, self._params(df, loc, scale))


class _Gamma(_Continuous):
    """Gamma distribution with positive shape."""

    def _params(self, a, loc=0, scale=1):
        return a, loc, scale

    def __call__(self, a, loc=0, scale=1):
        """Fix shape, location and scale."""
        return _Frozen(self._kernels, self._params(a, loc, scale))


class _ChiSquare(_Continuous):
    """Chi-square distribution with positive degrees of freedom."""

    def _params(self, df, loc=0, scale=1):
        return (
            _evaluate(lambda d: d / 2, df),
            loc,
            _evaluate(lambda s: 2 * s, scale),
        )

    def __call__(self, df, loc=0, scale=1):
        """Fix degrees of freedom, location and scale."""
        return _Frozen(self._kernels, self._params(df, loc, scale))


class _Exponential(_Continuous):
    """Exponential distribution with a location and positive scale."""

    def _params(self, loc=0, scale=1):
        return 1.0, loc, scale

    def __call__(self, loc=0, scale=1):
        """Fix the exponential distribution parameters."""
        return _Frozen(self._kernels, self._params(loc, scale))


class _Beta(_Continuous):
    """Beta distribution with two positive shape parameters."""

    def _params(self, a, b, loc=0, scale=1):
        return a, b, loc, scale

    def __call__(self, a, b, loc=0, scale=1):
        """Fix both shapes, location and scale."""
        return _Frozen(self._kernels, self._params(a, b, loc, scale))


class _F(_Continuous):
    """F distribution with numerator and denominator degrees of freedom."""

    def _params(self, dfn, dfd, loc=0, scale=1):
        return dfn, dfd, loc, scale

    def __call__(self, dfn, dfd, loc=0, scale=1):
        """Fix both degrees of freedom, location and scale."""
        return _Frozen(self._kernels, self._params(dfn, dfd, loc, scale))


beta = _Beta(_beta)
f = _F(_f)
norm = _Normal(_symmetric)
t = _Student(_symmetric)
gamma = _Gamma(_gamma)
chi2 = _ChiSquare(_gamma)
expon = _Exponential(_gamma)
