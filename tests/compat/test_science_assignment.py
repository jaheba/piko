"""Rectangular matching, including forbidden edges and ties."""

import math

import numpy
import pytest
from piko.science.optimize import linear_sum_assignment
from scipy.optimize import linear_sum_assignment as reference

from piko import np


@pytest.mark.parametrize(
    "shape", [(0, 3), (4, 0), (1, 9), (15, 2), (7, 7), (15, 30), (21, 17)]
)
@pytest.mark.parametrize("maximize", [False, True])
def test_assignment(shape, maximize):
    rng = numpy.random.default_rng(42)
    for _ in range(10):
        costs = rng.normal(size=shape)
        a = np.array(costs.ravel().tolist()).reshape(shape)
        actual = linear_sum_assignment(a[:, ::-1], maximize=maximize)
        expected = reference(costs[:, ::-1], maximize=maximize)
        for indices, target in zip(actual, expected):
            assert indices.dtype == "int64"
            assert indices.tolist() == target.tolist()


@pytest.mark.parametrize("maximize", [False, True])
def test_forbidden_edges(maximize):
    rng = numpy.random.default_rng(456)
    for _ in range(100):
        costs = rng.integers(-2, 3, (11, 13)).astype(float)
        costs[rng.random(costs.shape) < 0.75] = (
            -math.inf if maximize else math.inf
        )
        try:
            expected = reference(costs, maximize=maximize)
        except ValueError:
            with pytest.raises(ValueError, match="infeasible"):
                linear_sum_assignment(costs.tolist(), maximize=maximize)
            continue
        rows, cols = linear_sum_assignment(costs.tolist(), maximize=maximize)
        assert rows.tolist() == list(range(11))
        assert len(set(cols.tolist())) == 11
        assert (
            costs[rows.tolist(), cols.tolist()].sum() == costs[expected].sum()
        )


def test_extreme_costs():
    _, cols = linear_sum_assignment([[1e308, -1e308], [1e308, -1.1e308]])
    assert cols.tolist() == [0, 1]
    _, cols = linear_sum_assignment([[2**60 + 1, 2**60], [2**60, 2**60]])
    assert cols.tolist() == [1, 0]


def test_constant_matrix():
    rows, cols = linear_sum_assignment(np.ones((6, 7)))
    assert rows.tolist() == cols.tolist() == list(range(6))


@pytest.mark.parametrize(
    "invalid", [[1], [[math.nan]], [[-math.inf]], [[math.inf]]]
)
def test_invalid_assignment(invalid):
    with pytest.raises(ValueError):
        linear_sum_assignment(invalid)
