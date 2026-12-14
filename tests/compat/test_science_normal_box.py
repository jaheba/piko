"""Gaussian rectangular probabilities and signed integration bounds."""

import math

import numpy as np
import pytest
from piko.science.stats import gaussian_kde
from piko.science.stats import multivariate_normal as normal
from scipy import stats


@pytest.mark.parametrize(
    "rho", [-1.0, -0.999999999, -0.9, -0.45, 0.0, 0.5, 0.9, 0.999999999, 1.0]
)
def test_bivariate(rho):
    rng = np.random.default_rng(42)
    cov = [[1.0, rho], [rho, 1.0]]
    a = normal([1, 2], cov, allow_singular=True)
    b = stats.multivariate_normal([1, 2], cov, allow_singular=True)
    q = rng.normal(size=(40, 2)) + [1, 2]
    for low in [None, [-1.0, 2.5]]:
        u = a.cdf(q.tolist(), lower_limit=low)
        v = b.cdf(q, lower_limit=low)
        np.testing.assert_allclose(u.tolist(), v, atol=2.0e-11, rtol=1.0e-10)
    assert a.cdf([1, 2]) == pytest.approx(
        0.25 + math.asin(rho) / math.tau, abs=1.0e-13
    )


def test_logcdf_and_broadcast():
    model = normal([0.0, 0.0], [[1.0, 0.5], [0.5, 1.0]])
    q = [[1.0, 1.0], [-1.0, 1.0]]
    a = model.logcdf(q, lower_limit=[0.0, 0.0])
    b = stats.multivariate_normal.logcdf(
        q, cov=model.cov.tolist(), lower_limit=[0.0, 0.0]
    )
    np.testing.assert_allclose(a.tolist(), b)
    check = normal.logcdf(1.0, lower_limit=0.0)
    assert check == pytest.approx(math.log(stats.norm.cdf(1.0) - 0.5))
    np.testing.assert_allclose(
        normal.cdf([-2.0, 0.0, 1.0]).tolist(), stats.norm.cdf([-2.0, 0.0, 1.0])
    )
    assert normal.cdf(
        [1.0, np.inf], cov=[[1.0, 0.9], [0.9, 1.0]]
    ) == pytest.approx(stats.norm.cdf(1.0))
    assert normal.cdf([1.0, 1.0], cov=[1.0]).shape == (2,)
    assert math.isnan(normal.cdf(math.nan))
    assert normal.cdf([0] * 8, [0] * 8) == pytest.approx(2.0**-8)


@pytest.mark.parametrize("d", [3, 4, 6])
def test_equicorrelated(d):
    # All d independent observations are below a shared standard
    # normal draw with probability 1/(d+1), by exchangeability.
    c = (np.eye(d) + np.ones((d, d))) / 2
    f = normal(cov=c.tolist(), maxpts=40000)
    value = f.cdf([0] * d, rng=42)
    assert value == pytest.approx(1 / (d + 1), abs=2.0e-4)
    assert f.cdf([0] * d, rng=42) == value
    assert math.exp(f.logcdf([0] * d, rng=42)) == pytest.approx(value)


def test_reduced_rank():
    cov = [[1.0, -1.0, 1.0], [-1.0, 1.0, -1.0], [1.0, -1.0, 1.0]]
    f = normal(cov=cov, allow_singular=True)
    assert f.cdf([1, 1, 1]) == pytest.approx(
        stats.norm.cdf(1) - stats.norm.cdf(-1)
    )
    assert f.cdf([1, -3, 1]) == 0
    assert (
        normal.cdf([1, -1], cov=[[1.0, 0.0], [0.0, 0.0]], allow_singular=True)
        == 0.0
    )


@pytest.mark.parametrize("d", [1, 2, 3])
def test_kde_box(d):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(d, 12))
    a = gaussian_kde(x.tolist())
    b = stats.gaussian_kde(x)
    low, high = [-0.2] * d, [1.0] * d
    value = a.integrate_box(low, high, maxpts=4096, rng=42)
    assert value == pytest.approx(
        b.integrate_box(low, high, rng=rng), abs=1.0e-5 if d > 2 else 1.0e-11
    )


def test_conditioning_identity():
    # Integrate the conditional bivariate distribution over the third
    # coordinate independently of the correlation reduction.
    from scipy.integrate import quad

    cov = np.array([[1.0, 0.2, -0.4], [0.2, 1.0, 0.6], [-0.4, 0.6, 1.0]])
    offset = cov[:2, 2]
    conditional = stats.multivariate_normal(
        cov=cov[:2, :2] - np.outer(offset, offset)
    )
    for a, b in [
        ([-1.0, -0.1, -3.0], [0.5, 1.2, 1.0]),
        ([-2.0, -3.0, -4.0], [-1.0, 0.0, -0.5]),
    ]:

        def integrand(z, a=a, b=b):
            shift = z * offset
            p = conditional.cdf(b[:2] - shift, lower_limit=a[:2] - shift)
            return p * math.exp(-0.5 * z * z) / math.sqrt(math.tau)

        expected = quad(integrand, a[-1], b[-1], epsabs=1.0e-13)[0]
        assert normal.cdf(b, cov=cov.tolist(), lower_limit=a) == pytest.approx(
            expected, abs=1.0e-13
        )
