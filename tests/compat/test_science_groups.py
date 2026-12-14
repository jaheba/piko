"""Independent group tests with ties, missing values and exact tails."""

import warnings
from itertools import combinations

import numpy
import pytest
from piko.science import stats
from scipy import stats as reference

from piko import np


def check(actual, expected):
    for name in ("statistic", "pvalue"):
        value = getattr(actual, name)
        target = getattr(expected, name)
        if isinstance(target, numpy.ndarray):
            assert isinstance(value, np.ndarray)
            assert target.shape == value.shape
            value = value.tolist()
        numpy.testing.assert_allclose(value, target, rtol=3e-12, atol=1e-14)


@pytest.mark.parametrize("method", ["auto", "exact", "asymptotic"])
@pytest.mark.parametrize("alternative", ["less", "greater", "two-sided"])
@pytest.mark.parametrize("continuity", [True, False])
def test_mannwhitneyu(method, alternative, continuity):
    args = {
        "method": method,
        "alternative": alternative,
        "use_continuity": continuity,
    }
    rng = numpy.random.default_rng(42)
    pairs = [
        ([1], [1]),
        ([1, 2], [2, 3]),
        ([1, 2, 3], [2, 4, 5]),
        ([1], [2, 3, 4]),
    ]
    for n, m in ((4, 3), (8, 11), (9, 14), (20, 13)):
        pairs.append((rng.random(n), rng.random(m)))
        pairs.append((rng.integers(0, 5, n), rng.integers(0, 5, m)))
    for x, y in pairs:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            expected = reference.mannwhitneyu(x, y, **args)
        check(stats.mannwhitneyu(x, y, **args), expected)


def test_exact_rank_distribution():
    # Independently enumerate the sample labels for a small population.
    population = range(9)
    sets = list(combinations(population, 4))
    sums = [sum(s) for s in sets]
    for s in sets:
        other = [x for x in population if x not in s]
        result = stats.mannwhitneyu(
            s, other, method="exact", alternative="less"
        )
        assert result.pvalue == pytest.approx(
            sum(k <= sum(s) for k in sums) / len(sets)
        )


@pytest.mark.parametrize("missing", [True, False])
@pytest.mark.parametrize("policy", ["omit", "propagate"])
def test_mixed_ties(missing, policy):
    x = numpy.array([[1.0, 2.0, 3.0], [4, 4, 5], [0.0, 1.0, 2.0]])
    if missing:
        x[-1, 0] = numpy.nan
    y = numpy.array([[4.0, 5.0, 6.0], [6, 7, 8], [4.0, 5.0, 6.0]])
    args = {"axis": -1, "nan_policy": policy}
    check(
        stats.mannwhitneyu(x, y, **args), reference.mannwhitneyu(x, y, **args)
    )


@pytest.mark.parametrize(
    "name", ["ranksums", "mannwhitneyu", "kruskal", "ttest_ind"]
)
@pytest.mark.parametrize("axis", [1, -2, None])
@pytest.mark.parametrize("policy", ["propagate", "omit"])
def test_broadcast_groups(name, axis, policy):
    rng = numpy.random.default_rng(42)
    x, y = rng.random((2, 6, 1)), rng.random((1, 9, 3))
    x[0, 2, 0] = numpy.nan
    kwargs = {"axis": axis, "nan_policy": policy, "keepdims": True}
    check(
        getattr(stats, name)(x, y, **kwargs),
        getattr(reference, name)(x, y, **kwargs),
    )


def test_omission_changes_method():
    x = numpy.arange(10, dtype=float)
    x[:3] = numpy.nan
    y = numpy.arange(10, 21)
    check(
        stats.mannwhitneyu(x, y, nan_policy="omit"),
        reference.mannwhitneyu(x, y, nan_policy="omit"),
    )


def test_multigroup():
    samples = ([1, 1, 1, 3], [1, 1, 3, 4, 4], [1, 2, 3, 3, 4, 5])
    check(stats.kruskal(*samples), reference.kruskal(*samples))
    for sample in samples:
        assert stats.tiecorrect(sample) == pytest.approx(
            reference.tiecorrect(sample)
        )


def test_errors():
    with pytest.raises(ValueError):
        stats.kruskal([1], [1])
    with pytest.raises(ValueError):
        stats.kruskal([1])
    with pytest.raises(ValueError):
        stats.mannwhitneyu([1], [1], method="other")
    with pytest.raises(ValueError):
        stats.mannwhitneyu([1], [1], use_continuity=2)
    with pytest.raises(ValueError):
        stats.ranksums([1, numpy.nan], [2], nan_policy="raise")
