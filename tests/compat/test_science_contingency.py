"""Independence, marginal counts and exact tests against SciPy."""

import numpy as np
import pytest
from piko.science import stats
from scipy import stats as ref


@pytest.mark.parametrize(
    "shape", [(3,), (2, 2), (4, 5), (2, 1, 2), (2, 3, 4, 5)]
)
@pytest.mark.parametrize("correction", [True, False])
@pytest.mark.parametrize(
    "power", [None, "log-likelihood", "cressie-read", 0.5, -1]
)
def test_contingency(shape, correction, power):
    data = np.random.default_rng(42).integers(1, 30, shape)
    table = data.tolist()
    for a, b in zip(
        stats.contingency.margins(table),
        ref.contingency.margins(data),
        strict=True,
    ):
        np.testing.assert_array_equal(a.tolist(), b)
    a = stats.chi2_contingency(table, correction, power)
    b = ref.chi2_contingency(data, correction, power)
    np.testing.assert_allclose(a[:3], b[:3], atol=1e-13)
    np.testing.assert_allclose(a.expected_freq.tolist(), b.expected_freq)
    if len(shape) == 2:
        for method in ["tschuprow", "cramer", "pearson"]:
            assert stats.contingency.association(
                table, method, correction, power
            ) == pytest.approx(
                ref.contingency.association(data, method, correction, power)
            )


@pytest.mark.parametrize("alternative", [None, "greater", "less", "two-sided"])
def test_fisher(alternative):
    rng = np.random.default_rng(43)
    tables = [
        [[0, 0], [1, 1]],
        [[2, 0], [1, 3]],
        [[1, 8], [6, 2]],
        [[5000, 3500], [12, 44]],
        [[500, 500], [500, 500]],
        [[10000, 11111], [10212, 13000]],
    ]
    tables.extend(rng.integers(0, 40, (35, 2, 2)).tolist())
    for table in tables:
        a = stats.fisher_exact(table, alternative)
        b = ref.fisher_exact(table, alternative)
        np.testing.assert_allclose(a, b, rtol=2e-11, atol=1e-305)


def test_errors():
    for table in [[], [[1, 0], [2, 0]], [[-1, 1], [1, 1]]]:
        with pytest.raises(ValueError):
            stats.chi2_contingency(table)
    for table in [[1, 2, 3], [[1, -1], [2, 1]], [[0.5, 1], [1, 1]]]:
        with pytest.raises(ValueError):
            stats.fisher_exact(table)
    for fun in [stats.chi2_contingency, stats.fisher_exact]:
        with pytest.raises(NotImplementedError):
            fun([[1, 2], [3, 4]], method="permutation")
    for data in [[[1.5, 2], [2, 3]], [1, 2, 3]]:
        with pytest.raises(ValueError):
            stats.contingency.association(data)
    with pytest.raises(ValueError):
        stats.contingency.association([[1, 1], [2, 1]], method="other")
