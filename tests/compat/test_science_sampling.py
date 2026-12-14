"""Sampling contracts and distributional checks with independent RNGs."""

import numpy
import pytest
from piko.science import stats
from scipy import stats as reference

from piko import np


@pytest.mark.parametrize(
    "name,params",
    [
        ("norm", ()),
        ("expon", ()),
        ("gamma", (0.4,)),
        ("chi2", (5,)),
        ("t", (4,)),
        ("beta", (5, 3)),
        ("beta", (0.01, 0.5)),
        ("f", (3, 4)),
        ("lognorm", (0.5,)),
        ("uniform", ()),
        ("cauchy", ()),
        ("laplace", ()),
        ("logistic", ()),
        ("gumbel_r", ()),
        ("gumbel_l", ()),
        ("rayleigh", ()),
        ("halfnorm", ()),
    ],
)
def test_continuous_draws(name, params):
    law = getattr(stats, name)(*params, loc=0, scale=3)
    ref = getattr(reference, name)(*params, loc=0, scale=3)
    draws = law.rvs(4000, random_state=42)
    assert draws.dtype == np.dtype("float64")
    assert (
        draws.tolist()
        == getattr(stats, name)
        .rvs(*params, scale=3, size=4000, random_state=42)
        .tolist()
    )
    assert reference.kstest(draws.tolist(), ref.cdf).statistic < 0.045
    assert isinstance(law.rvs(), float)


@pytest.mark.parametrize(
    "name,args",
    [
        ("poisson", (0.5,)),
        ("poisson", (15.9,)),
        ("poisson", (16,)),
        ("poisson", (450,)),
        ("poisson", (1e6,)),
        ("binom", (25, 0.2)),
        ("binom", (450, 0.45)),
    ],
)
def test_discrete_draws(name, args):
    law = getattr(stats, name)(*args, loc=3)
    ref = getattr(reference, name)(*args, loc=3)
    draws = law.rvs(size=8000, random_state=123)
    assert draws.dtype == np.dtype("int64")
    assert isinstance(law.rvs(), int)
    x = numpy.asarray(draws.tolist())
    assert abs(x.mean() - ref.mean()) < 5 * ref.std() / numpy.sqrt(x.size)
    assert x.var() == pytest.approx(ref.var(), rel=0.1)
    for k in ref.ppf([0.1, 0.25, 0.5, 0.75, 0.9]):
        assert abs(numpy.mean(x <= k) - ref.cdf(k)) < 0.03


@pytest.mark.parametrize("size", [None, (2,), (3, 2), (0, 2), (1, 4, 2)])
def test_sampling_shape(size):
    loc = [[1, 2]]
    expected = reference.norm.rvs(loc=loc, size=size, random_state=42)
    actual = stats.norm.rvs(loc=loc, size=size, random_state=42)
    assert actual.shape == expected.shape
    assert stats.binom.rvs(1, [[1, 0]], size=size).shape == expected.shape
    assert (
        stats.norm.rvs(scale=0, loc=loc, size=size).tolist()
        == numpy.broadcast_to([1, 2], expected.shape).tolist()
    )


def test_sampling_large_shapes():
    values = numpy.array(
        stats.gamma.rvs(1e17, size=10000, random_state=42).tolist()
    )
    assert values.var() == pytest.approx(1e17, rel=0.07)
    assert stats.gamma.rvs(
        1e308, scale=1e-308, random_state=0
    ) == pytest.approx(1)
    assert stats.beta.rvs(1e308, 1e308, random_state=0) == 0.5
    assert stats.beta.rvs(1e-310, 1e-310, random_state=0) in (0, 1)
    with pytest.raises(ValueError, match="int64"):
        stats.poisson.rvs(1e19)
    values = stats.poisson.rvs(1e16, size=100, random_state=0).tolist()
    assert {x % 2 for x in values} == {0, 1}


def test_sampling_stream_and_validation():
    stream = np.random.default_rng(42)
    for law in [
        stats.gamma(-1),
        stats.lognorm(0),
        stats.norm(scale=[1, -1]),
        stats.binom(0.5, 1),
        stats.poisson(-1),
    ]:
        with pytest.raises(ValueError):
            law.rvs(2, random_state=stream)
    with pytest.raises(ValueError, match="size"):
        stats.norm.rvs(loc=[1, 2], size=3, random_state=stream)

    a = stats.norm.rvs(size=3, random_state=stream)
    b = stats.norm().rvs(size=2, random_state=stream)
    assert (
        a.tolist() + b.tolist()
        == np.random.default_rng(42).standard_normal(5).tolist()
    )
    assert stats.poisson.rvs(0) == 0
    assert stats.binom.rvs([0, 5], 1, size=(3, 2)).tolist() == [[0, 5]] * 3
    assert stats.norm.rvs(scale=[0, 0], loc=7).tolist() == [7.0, 7.0]
    assert stats.norm.rvs(scale=0, loc=7) == 7
    assert isinstance(stats.uniform.rvs(size=()), float)
