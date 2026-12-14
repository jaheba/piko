"""Distribution distances, empirical intervals and multiple testing."""

import warnings

import numpy as np
import pytest
from piko.science import stats
from scipy import stats as ref


@pytest.mark.parametrize(
    "data", [[1, 1, 1], [0.2, 0.3, 1.1, 2.1, 0.3], list(range(100)), []]
)
@pytest.mark.parametrize("level", [0, 0.9, 0.95, 1])
@pytest.mark.parametrize("method", ["linear", "log-log"])
def test_empirical(data, level, method):
    actual, expected = stats.ecdf(data), ref.ecdf(data)
    for name in ("cdf", "sf"):
        a, b = getattr(actual, name), getattr(expected, name)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            ci = a.confidence_interval(level, method=method)
            ri = b.confidence_interval(level, method=method)
        for ours, theirs in ((a, b), (ci.low, ri.low), (ci.high, ri.high)):
            np.testing.assert_array_equal(
                ours.quantiles.tolist(), theirs.quantiles
            )
            np.testing.assert_allclose(
                ours.probabilities.tolist(), theirs.probabilities, atol=1e-14
            )
            for x in [0.3, [[0, 0.2, 0.3], [1.5, 50, 100]]]:
                np.testing.assert_allclose(
                    ours.evaluate(x).tolist(), theirs.evaluate(x), atol=1e-14
                )


@pytest.mark.parametrize("name", ["wasserstein_distance", "energy_distance"])
@pytest.mark.parametrize("size", [(10, 10), (1, 4), (25, 1), (1024, 503)])
@pytest.mark.parametrize(
    "weight", [(False, False), (True, False), (True, True)]
)
def test_distance(name, size, weight):
    rng = np.random.default_rng(42)
    a, b = [rng.integers(-20, 20, n).tolist() for n in size]
    x, y = [
        rng.random(n).tolist() if flag else None
        for n, flag in zip(size, weight)
    ]
    assert getattr(stats, name)(a, b, x, y) == pytest.approx(
        getattr(ref, name)(a, b, x, y), rel=1e-12
    )


def test_tiny_masses():
    # The mass at 1 is smaller than the ulp of the total mass.
    assert stats.wasserstein_distance([0, 1], [0], [1, 1e-20]) == 1e-20
    assert stats.wasserstein_distance([0, 1], [0], [1, 5e-324]) == 5e-324


@pytest.mark.parametrize("method", ["bh", "by"])
@pytest.mark.parametrize("axis", [None, 0, 1, -1])
def test_control(method, axis):
    data = np.random.default_rng(22).uniform(0, 0.5, (4, 7, 5))
    data[::2, :, 2] = 0.1
    a = stats.false_discovery_control(data.tolist(), axis=axis, method=method)
    b = ref.false_discovery_control(data, axis=axis, method=method)
    np.testing.assert_allclose(a.tolist(), b)


def test_validation():
    for a in [[np.nan], [np.inf], [[1, 2]]]:
        with pytest.raises(ValueError):
            stats.ecdf(a)
    for kw in [{"method": "invalid"}, {"confidence_level": 2}]:
        with pytest.raises(ValueError):
            stats.ecdf([1, 2]).cdf.confidence_interval(**kw)
    for w in [[1], [0, 0], [-1, 1], [1, np.inf], [1e308, 1e308]]:
        with pytest.raises(ValueError):
            stats.energy_distance([1, 2], [0], w)
    with pytest.raises(ValueError):
        stats.wasserstein_distance([], [1])
    with pytest.raises(ValueError):
        stats.false_discovery_control([0.1, 1.1])
    with pytest.raises(ValueError):
        stats.false_discovery_control([0.1], method="other")
