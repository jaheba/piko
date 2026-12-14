"""Spatial index searches compared with SciPy and brute-force distances."""

import math

import numpy
import pytest
from piko.science.spatial import KDTree
from scipy.spatial import KDTree as Reference
from scipy.spatial.distance import cdist

from piko import np


@pytest.mark.parametrize("p", [1, 2, 3.5, math.inf])
@pytest.mark.parametrize(
    "opts",
    [
        {},
        {"balanced_tree": False},
        {"compact_nodes": False},
        {"compact_nodes": False, "balanced_tree": False},
    ],
)
@pytest.mark.parametrize("k", [1, 3, [1], [4, 2, 2, 1], (2, 1000)])
def test_queries(p, opts, k):
    rng = numpy.random.default_rng(42)
    points = rng.normal(size=(109, 3))
    queries = rng.normal(size=(2, 3, 3))
    tree = KDTree(np.asarray(points)[::-1], leafsize=5, **opts)
    oracle = Reference(points[::-1], leafsize=5, **opts)
    for x in (queries, queries[0, 0]):
        for bound in (0.25, 1.1, math.inf):
            distances, indices = tree.query(
                x, k, p=p, distance_upper_bound=bound
            )
            expected = oracle.query(x, k, p=p, distance_upper_bound=bound)
            if isinstance(indices, np.ndarray):
                assert indices.shape == expected[1].shape
                assert indices.dtype == "int64"
                assert distances.dtype == "float64"
                indices = indices.tolist()
                distances = distances.tolist()
            numpy.testing.assert_allclose(distances, expected[0], rtol=1e-13)
            numpy.testing.assert_array_equal(indices, expected[1])


@pytest.mark.parametrize("p", [1, 2, 3, math.inf])
def test_ball(p):
    rng = numpy.random.default_rng(42)
    points = rng.normal(size=(115, 2))
    x = rng.normal(size=(4, 3, 2))
    radii = numpy.array([[0.0], [0.2], [1.0], [100.0]])
    tree = KDTree(points)
    oracle = Reference(points)
    for count in (True, False):
        actual = tree.query_ball_point(x, radii, p=p, return_length=count)
        expected = oracle.query_ball_point(x, radii, p=p, return_length=count)
        assert actual.shape == expected.shape
        assert actual.tolist() == expected.tolist()
    assert tree.query_ball_point(
        x[0, 0], 0.4, p=p, return_sorted=True
    ) == oracle.query_ball_point(x[0, 0], 0.4, p=p, return_sorted=True)
    other = x.reshape(-1, 2)
    assert tree.query_ball_tree(
        KDTree(other), 0.7, p
    ) == oracle.query_ball_tree(Reference(other), 0.7, p)
    pairs = oracle.query_pairs(0.3, p=p)
    assert tree.query_pairs(0.3, p=p) == pairs
    result = tree.query_pairs(0.3, p=p, output_type="ndarray")
    assert result.shape == (len(pairs), 2)
    assert set(map(tuple, result.tolist())) == pairs


def test_approximation():
    rng = numpy.random.default_rng(9)
    points = rng.random((400, 4))
    x = rng.random((20, 4))
    tree = KDTree(points)
    expected = cdist(x, points)
    d, i = tree.query(x, 7, eps=0.4)
    numpy.testing.assert_allclose(
        d.tolist(),
        numpy.take_along_axis(expected, numpy.array(i.tolist()), axis=1),
    )
    assert numpy.all(d.tolist() <= 1.4 * numpy.sort(expected, axis=1)[:, :7])
    matches = tree.query_ball_point(x, 0.4, eps=0.2)
    for row, hits in zip(expected, matches.tolist(), strict=True):
        assert (
            set(numpy.flatnonzero(row < 0.4 / 1.2))
            <= set(hits)
            <= set(numpy.flatnonzero(row <= 0.4 * 1.2))
        )


def test_empty():
    tree = KDTree(np.empty((0, 3)))
    assert tree.query([0, 1, 2]) == (math.inf, 0)
    assert tree.query_ball_point([1, 2, 3], 0.3) == []
    assert tree.query(np.empty((0, 3)), 5)[0].shape == (0, 5)
    assert tree.query_pairs(1, output_type="ndarray").shape == (0, 2)


def test_ties_and_snapshot():
    points = np.array([[1.0, 2.0], [1, 2], [3, 4], [1, 2]])
    tree = KDTree(points, leafsize=1)
    points[0, 0] = 100.0
    assert tree.query([1, 2], 3)[1].tolist() == [0, 1, 3]
    assert tree.query([1, 2], distance_upper_bound=0) == (math.inf, tree.n)
    assert tree.query_ball_point([1, 2], 0, return_length=True) == 3
    assert tree.query_pairs(0) == {(0, 1), (0, 3), (1, 3)}
    assert tree.mins.tolist() == [1, 2]
    assert tree.maxes.tolist() == [3, 4]
    assert tree.data[0, 0] == 1.0


def test_errors():
    for a in ([[math.nan]], [[math.inf]], [1, 2]):
        with pytest.raises(ValueError):
            KDTree(a)
    tree = KDTree([[0, 1], [1, 1]])
    for opts in ({"k": 0}, {"k": [1, 0]}, {"p": 0.1}):
        with pytest.raises(ValueError):
            tree.query([1, 2], **opts)
    with pytest.raises(ValueError):
        tree.query([1, 2, 3])
    with pytest.raises(ValueError):
        tree.query([math.inf, 0])
    with pytest.raises(ValueError):
        tree.query_ball_point([[0, 0]], [1, 2])
    with pytest.raises(ValueError):
        tree.query_ball_tree(KDTree([[1]]), 2)
    with pytest.raises(NotImplementedError):
        tree.query([0, 1], workers=2)


@pytest.mark.parametrize("p", [1, 2, 3, math.inf])
@pytest.mark.parametrize("weights", [None, "left", "both"])
@pytest.mark.parametrize("same", [True, False])
@pytest.mark.parametrize("cumulative", [True, False])
def test_counts(p, weights, same, cumulative):
    rng = numpy.random.default_rng(42)
    a = rng.random((64, 3))
    b = a if same else rng.random((105, 3))
    first = KDTree(a)
    second = first if same else KDTree(b)
    ref = Reference(a)
    other = ref if same else Reference(b)
    if weights is not None:
        w = rng.normal(size=len(a))
        if weights == "left":
            weights = (w, None)
        else:
            weights = w if same else (w, rng.normal(size=len(b)))
    options = {"p": p, "weights": weights, "cumulative": cumulative}
    radii = [0.0, 0.05, 0.2, 0.2, 0.6, 1.0, 2.0, 3.0]
    if cumulative:
        radii.reverse()
    actual = first.count_neighbors(second, radii, **options)
    expected = ref.count_neighbors(other, radii, **options)
    assert actual.dtype == str(expected.dtype)
    numpy.testing.assert_allclose(actual.tolist(), expected, atol=1e-11)
    assert first.count_neighbors(second, 0.5, **options) == pytest.approx(
        ref.count_neighbors(other, 0.5, **options), abs=1e-10
    )


def test_count_boundaries():
    a = KDTree([[0, 0], [1, 1], [1, 1]], leafsize=1)
    assert a.count_neighbors(a, 0) == 5
    assert a.count_neighbors(a, math.inf) == 9
    assert a.count_neighbors(a, []).shape == (0,)
    with pytest.raises(ValueError):
        a.count_neighbors(a, [1.0, 0.0], cumulative=False)
    with pytest.raises(ValueError):
        a.count_neighbors(a, 1, weights=[1.0, 2.0])
    with pytest.raises(ValueError):
        a.count_neighbors(KDTree([[2, 1]]), 1, weights=[1.0, 2.0, 3.0])


@pytest.mark.parametrize("p", [1, 2, 3.5, math.inf])
@pytest.mark.parametrize("box", [1.0, [1.0, 2.0, 3.0], [1.0, 0.0, 1.0]])
def test_periodic(box, p):
    rng = numpy.random.default_rng(42)
    a = rng.random((120, 3))
    b = rng.random((60, 3))
    x = rng.uniform(-2, 3, (20, 3))
    tree = KDTree(a, leafsize=5, boxsize=box)
    ref = Reference(a, leafsize=5, boxsize=box)
    other = KDTree(b, boxsize=box)
    oracle = Reference(b, boxsize=box)
    for result, expected in zip(
        tree.query(x, 4, p=p), ref.query(x, 4, p=p), strict=True
    ):
        numpy.testing.assert_allclose(result.tolist(), expected, atol=1e-14)
    assert (
        tree.query_ball_point(x, 0.3, p=p).tolist()
        == ref.query_ball_point(x, 0.3, p=p).tolist()
    )
    assert tree.query_pairs(0.3, p) == ref.query_pairs(0.3, p)
    assert tree.query_ball_tree(other, 0.3, p) == ref.query_ball_tree(
        oracle, 0.3, p
    )
    radii = [0.0, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0]
    counts = tree.count_neighbors(other, radii, p)
    numpy.testing.assert_array_equal(
        counts.tolist(), ref.count_neighbors(oracle, radii, p)
    )


def test_periodic_boundaries():
    tree = KDTree([[0.0], [0.25], [0.5], [0.75]], leafsize=1, boxsize=1.0)
    assert tree.query([-0.01])[1] == 0
    assert tree.query_ball_point([1.0], 0.25, return_sorted=True) == [0, 1, 3]
    assert tree.query_pairs(0.25) == {(0, 1), (1, 2), (2, 3), (0, 3)}
    with pytest.raises(ValueError):
        KDTree([[1]], boxsize=1)
    with pytest.raises(ValueError):
        KDTree([[-1]], boxsize=1)
    with pytest.raises(ValueError):
        tree.query_ball_tree(KDTree([[0.0]], boxsize=2), 0.4)
