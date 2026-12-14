"""Multivariate normal models and their singular support."""

import numpy as np
import pytest
from piko.science.stats import multivariate_normal as normal
from scipy.stats import multivariate_normal as ref

from piko import np as p


def check(a, b):
    if hasattr(a, "tolist"):
        assert a.shape == np.shape(b)
        a = a.tolist()
    np.testing.assert_allclose(a, b, rtol=2.0e-12, atol=2.0e-13)


@pytest.mark.parametrize("d", [1, 2, 4, 10])
@pytest.mark.parametrize("rank_loss", [0, 1])
def test_gaussian(d, rank_loss):
    rng = np.random.default_rng(42)
    m = rng.normal(size=d)
    a = rng.normal(size=(d, d - rank_loss))
    c = a @ a.T
    f = normal(m.tolist(), c.tolist(), allow_singular=True)
    g = ref(m, c, allow_singular=True)
    check(f.mean, g.mean)
    check(f.cov, g.cov)
    check(f.entropy(), g.entropy())
    check(normal.entropy(m.tolist(), c.tolist()), ref.entropy(m, c))
    for x in [
        m,
        rng.normal(size=(3, 1, 7, d)),
        m + rng.normal(size=(3, 2, d - rank_loss)) @ a.T,
    ]:
        check(f.pdf(x.tolist()), g.pdf(x))
        check(
            normal.logpdf(
                x.tolist(), m.tolist(), c.tolist(), allow_singular=True
            ),
            g.logpdf(x),
        )
    if rank_loss:
        with pytest.raises(ValueError):
            normal(m.tolist(), c.tolist())


@pytest.mark.parametrize(
    "mean,cov",
    [
        (None, None),
        (None, 2.0),
        ([1.0], 1.0),
        ([0.0, 1.0], [2.0, 3.0]),
        (None, [[2.0, 4.0], [1.0, 2.0]]),
    ],
)
def test_parameters(mean, cov):
    f = normal(mean, cov)
    g = ref(mean, cov)
    for x in [1, [1.0], [1.0, 2.0], [[1.0], [2.0]]]:
        check(f.logpdf(x), g.logpdf(x))
        check(normal.pdf(x, mean, cov), g.pdf(x))


@pytest.mark.parametrize("dims", [-1, [1, 0], [0], [-1, 0]])
def test_marginal(dims):
    cov = [[2, 1, 1], [1, 3, 1], [1, 1, 4]]
    a = normal.marginal(dims, cov=cov)
    b = ref.marginal(dims, cov=cov)
    check(a.mean, b.mean)
    check(a.cov, b.cov)
    check(a.pdf(0), b.pdf(0))


@pytest.mark.parametrize("m", [None, [1, 2]])
@pytest.mark.parametrize("c", [None, [[2.0, 1.0], [1.0, 2.0]]])
def test_fit(m, c):
    x = np.random.default_rng(42).normal(size=(140, 2))
    a = normal.fit(x.tolist(), fix_mean=m, fix_cov=c)
    b = ref.fit(x, fix_mean=m, fix_cov=c)
    check(a[0], b[0])
    check(a[1], b[1])


@pytest.mark.parametrize("size", [None, 0, 1, 3, (1, 3), (2, 3)])
@pytest.mark.parametrize("d", [1, 3])
def test_sampling_shape(size, d):
    a = normal.rvs([0] * d, size=size, random_state=42)
    assert getattr(a, "shape", ()) == np.shape(
        ref.rvs([0] * d, size=size, random_state=42)
    )
    b = normal.rvs([0] * d, size=size, random_state=p.random.default_rng(42))
    if isinstance(a, p.ndarray):
        assert a.shape == b.shape and a.tolist() == b.tolist()
    else:
        assert a == b


def test_sampling():
    f = normal([1, 3], [[2, 1], [1, 3]], seed=42)
    samples = np.asarray(f.rvs(20000).tolist())
    np.testing.assert_allclose(
        samples.mean(axis=0), f.mean.tolist(), atol=0.05
    )
    np.testing.assert_allclose(np.cov(samples.T), f.cov.tolist(), atol=0.08)
    assert f.rvs().tolist() != f.rvs().tolist()
    a = normal.rvs([0, 2], [[1, 1], [1, 1]], size=20, random_state=10)
    np.testing.assert_allclose((a[:, 1] - a[:, 0]).tolist(), 2)


def test_validation():
    for m, c in [
        ([1], []),
        ([1, 2], [[2, 0], [0, -1]]),
        ([[1, 2]], 1),
        (None, np.inf),
    ]:
        with pytest.raises(ValueError):
            normal(m, c)
    f = normal([0, 1])
    for dims in [[], [1, -1], 2, [-3], 0.5]:
        with pytest.raises(ValueError):
            f.marginal(dims)
    with pytest.raises(ValueError):
        f.pdf([1, 2, 3])
    with pytest.raises(ValueError):
        normal.fit([[0, 1]], fix_cov=[[1, 3], [2, 1]])
