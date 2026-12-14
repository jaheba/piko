"""Differential entropy of scalar and frozen distributions."""

import math

import numpy
import pytest
from piko.science import stats
from scipy import stats as reference


@pytest.mark.parametrize(
    "name,args",
    [
        ("uniform", ()),
        ("cauchy", ()),
        ("laplace", ()),
        ("logistic", ()),
        ("gumbel_r", ()),
        ("gumbel_l", ()),
        ("rayleigh", ()),
        ("halfnorm", ()),
        ("lognorm", (0.9,)),
        ("norm", ()),
        ("expon", ()),
        ("t", ([0.3, 1, 16, 30, 1e8],)),
        ("chi2", ([1.1, 4, 50, 1000],)),
        ("gamma", ([0.1, 0.5, 2, 12, 30, 1e6],)),
        ("beta", ([0.3, 1, 10, 50], [1, 0.1, 24, 0.3])),
        ("f", ([0.5, 2, 6, 150], 7)),
    ],
)
def test_entropy(name, args):
    dist = getattr(stats, name)
    expected = getattr(reference, name)(*args, loc=4, scale=3).entropy()
    actual = dist(*args, loc=4, scale=3).entropy()
    numpy.testing.assert_allclose(
        actual.tolist() if args and isinstance(args[0], list) else actual,
        expected,
        atol=2e-12,
    )
    assert math.isnan(dist(*[1] * len(args), scale=-1).entropy())


def test_large_shape_entropy():
    h = stats.norm.entropy()
    assert stats.t.entropy(1e200) == pytest.approx(h, abs=1e-13)
    assert stats.gamma.entropy(1e200) == pytest.approx(
        h + math.log(1e100), abs=1e-13
    )
    assert stats.beta.entropy(1e200, 1e200) == pytest.approx(
        h - math.log(8) / 2 - math.log(1e100), abs=2e-13
    )
    assert stats.f.entropy(1e200, 1e200) == pytest.approx(
        h + math.log(2) - math.log(1e100), abs=2e-13
    )
