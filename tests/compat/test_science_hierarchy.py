"""Agglomeration methods and linkage tree operations."""

import numpy as np
import pytest
from piko.science.cluster import hierarchy as h
from scipy.cluster import hierarchy as ref
from scipy.spatial.distance import pdist

METHODS = [
    "single",
    "complete",
    "average",
    "weighted",
    "ward",
    "centroid",
    "median",
]


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("shape", [(2, 3), (7, 1), (24, 3), (37, 10), (80, 2)])
def test_linkage(method, shape):
    x = np.random.default_rng(42).normal(size=shape)
    expected = ref.linkage(x, method)
    for data in [x, pdist(x)]:
        actual = h.linkage(data.tolist(), method)
        np.testing.assert_allclose(actual.tolist(), expected, rtol=2e-12)
        np.testing.assert_allclose(
            getattr(h, method)(data.tolist()).tolist(), expected, rtol=2e-12
        )


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("scale", [1.0e-180, 1.0e180])
def test_dynamic_range(method, scale):
    x = np.random.default_rng(21).normal(size=(11, 4))
    expected = ref.linkage(x, method)
    expected[:, 2] *= scale
    np.testing.assert_allclose(
        h.linkage((x * scale).tolist(), method).tolist(),
        expected,
        rtol=1.0e-12,
    )


@pytest.mark.parametrize(
    "method", ["single", "complete", "average", "weighted", "ward"]
)
def test_tied_distances(method):
    x = [[0, 1], [1, 1], [2, 1], [1, 1.5], [1, 1.5]]
    np.testing.assert_allclose(
        h.linkage(x, method).tolist(), ref.linkage(x, method)
    )
    x = [[1.0, 2.0]] * 12
    np.testing.assert_allclose(
        h.linkage(x, method).tolist(), ref.linkage(x, method)
    )


@pytest.mark.parametrize("metric", ["cityblock", "cosine", "canberra"])
def test_non_euclidean(metric):
    x = np.random.default_rng(123).normal(size=(41, 6))
    for method in ["single", "complete", "average", "weighted"]:
        actual = h.linkage(x.tolist(), method, metric)
        np.testing.assert_allclose(
            actual.tolist(), ref.linkage(x, method, metric), rtol=2.0e-12
        )


def test_errors():
    for x in [
        [],
        [1, 2],
        [[1, 2]],
        [[[1, 2]]],
        [-1, 2, 3],
        [1, np.inf, 2],
        [[1], [np.nan]],
    ]:
        with pytest.raises(ValueError):
            h.linkage(x)
    for method, metric in [("ward", "cityblock"), ("invalid", "euclidean")]:
        with pytest.raises(ValueError):
            h.linkage([[1], [2]], method, metric)
    with pytest.warns(h.ClusterWarning):
        h.linkage([[0, 1], [1, 0]])


@pytest.mark.parametrize("method", METHODS)
def test_tree(method):
    x = np.random.default_rng(42).normal(size=(37, 4))
    z = ref.linkage(x, method)
    data = z.tolist()
    root, nodes = h.to_tree(data, rd=True)
    expected = ref.leaves_list(z).tolist()
    assert root.get_count() == 37
    assert root.get_id() == 72
    assert root.get_left() is nodes[int(z[-1, 0])]
    assert root.get_right() is nodes[int(z[-1, 1])]
    assert root.pre_order() == expected
    assert root.pre_order(lambda node: node.get_id()) == expected
    assert nodes[0].is_leaf() and nodes[0] < root
    assert h.leaves_list(data).tolist() == expected
    assert h.to_tree(data) == root
    assert h.is_valid_linkage(data)
    assert h.num_obs_linkage(data) == len(x)
    assert h.is_monotonic(data) == ref.is_monotonic(z)
    ml = h.to_mlab_linkage(data)
    np.testing.assert_array_equal(ml.tolist(), ref.to_mlab_linkage(z))
    np.testing.assert_array_equal(h.from_mlab_linkage(ml).tolist(), z)
    y = pdist(x)
    assert h.correspond(data, y.tolist())
    assert not h.correspond(data, [1.0, 2.0, 3.0])
    a, b = h.cophenet(data, y.tolist())
    c, d = ref.cophenet(z, y)
    assert a == pytest.approx(c)
    np.testing.assert_array_equal(b.tolist(), d)
    np.testing.assert_array_equal(h.cophenet(data).tolist(), d)
    np.testing.assert_array_equal(h.maxdists(data).tolist(), ref.maxdists(z))


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("depth", [0, 1, 2, 4, 50])
def test_inconsistency(method, depth):
    x = np.random.default_rng(48).normal(size=(29, 3))
    z = ref.linkage(x, method)
    data = z.tolist()
    expected = ref.inconsistent(z, depth)
    actual = h.inconsistent(data, depth)
    assert h.is_valid_im(actual)
    # A singleton has zero spread. SciPy's raw second-moment subtraction
    # can leave a residual of about sqrt(epsilon) times its height.
    singletons = expected[:, 2] == 1
    assert np.all(
        np.abs(expected[singletons, 1]) <= 2.0e-8 * expected[singletons, 0]
    )
    assert np.all(np.asarray(actual.tolist())[singletons, 1] == 0.0)
    expected[singletons, 1] = 0.0
    np.testing.assert_allclose(actual.tolist(), expected, atol=2.0e-12)
    for i in range(4):
        np.testing.assert_allclose(
            h.maxRstat(data, actual, i).tolist(),
            ref.maxRstat(z, expected, i),
            atol=2.0e-12,
        )
    np.testing.assert_allclose(
        h.maxinconsts(data, actual).tolist(),
        ref.maxinconsts(z, expected),
        atol=2.0e-12,
    )


def test_deep_tree():
    n = 4096
    rows = [[0.0, 1.0, 1.0, 2.0]] + [
        [float(n + k - 1), float(k + 1), float(k + 1), float(k + 2)]
        for k in range(1, n - 1)
    ]
    assert h.to_tree(rows).pre_order() == list(range(n))
    assert h.leaves_list(rows).tolist() == list(range(n))


def test_tree_validation():
    for z in [
        [],
        [[1.0, 2.0, 3.0]],
        [[0.0, 0.0, 1.0, 2.0]],
        [[0.0, 1.0, -1.0, 2.0]],
        [[0.0, 2.0, 1.0, 2.0]],
        [[0.0, 1.0, 1.0, 3.0]],
        [[0.0, 1.0, 1.0, 2.0], [0.0, 2.0, 3.0, 3.0]],
        [[0, 1, 2, 2]],
    ]:
        assert not h.is_valid_linkage(z)
        with pytest.raises((TypeError, ValueError)):
            h.is_valid_linkage(z, throw=True)
    with pytest.warns(h.ClusterWarning):
        assert not h.is_valid_linkage([], name="Z", warning=True)
    assert not h.is_valid_im([[1.0, -1.0, 0.0, 0.0]])
    assert not h.is_valid_im([[1, 0, 1, 0]])
    assert not h.is_valid_im([1.0])
    z = h.single([1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        h.inconsistent(z, -1)
    with pytest.raises(ValueError):
        h.maxRstat(z, h.inconsistent(z), 5)
    with pytest.raises(ValueError):
        h.cophenet(z, [1.0])
    with pytest.raises(ValueError):
        h.ClusterNode(1, h.ClusterNode(0))
    assert np.isnan(h.cophenet(z, [1.0, 1.0, 1.0])[0])


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize(
    "criterion,t",
    [
        ("distance", 1.3),
        ("inconsistent", 0.9),
        ("maxclust", 4),
        ("maxclust", 1),
        ("maxclust", 40),
        ("monocrit", 1.3),
        ("maxclust_monocrit", 4),
    ],
)
def test_clusters(method, criterion, t):
    x = np.random.default_rng(42).normal(size=(37, 4))
    z = ref.linkage(x, method)
    kwargs = {}
    if "monocrit" in criterion:
        kwargs["monocrit"] = ref.maxdists(z)
    expected = ref.fcluster(z, t, criterion, **kwargs)
    actual = h.fcluster(
        z.tolist(), t, criterion, **{k: v.tolist() for k, v in kwargs.items()}
    )
    assert h.is_isomorphic(actual, expected.tolist())
    np.testing.assert_array_equal(actual.tolist(), expected)
    if not kwargs:
        result = h.fclusterdata(x.tolist(), t, criterion, method=method)
        assert h.is_isomorphic(result, expected.tolist())
    for a, b in zip(
        h.leaders(z.tolist(), actual), ref.leaders(z, expected), strict=True
    ):
        np.testing.assert_array_equal(a.tolist(), b)


@pytest.mark.parametrize(
    "method", ["single", "complete", "average", "weighted", "ward"]
)
@pytest.mark.parametrize(
    "kw",
    [
        {},
        {"n_clusters": 2},
        {"n_clusters": [23, 12, 4, 1]},
        {"height": 1.5},
        {"height": [0.0, 1.0, 1.5, 2.0, 4.0]},
    ],
)
def test_cuts(method, kw):
    z = ref.linkage(np.random.default_rng(43).normal(size=(23, 3)), method)
    actual = h.cut_tree(z.tolist(), **kw)
    np.testing.assert_array_equal(actual.tolist(), ref.cut_tree(z, **kw))


def test_partition_validation():
    z = h.ward([[0], [1], [6], [8]])
    assert not h.is_isomorphic([1, 1, 2], [0, 1, 1])
    assert h.is_isomorphic([1, 1, 2], [5, 5, 7])
    assert h.cut_tree(z, n_clusters=[]).shape == (4, 0)
    with pytest.raises(ValueError):
        h.cut_tree(z, 2, 1.0)
    with pytest.raises(ValueError):
        h.cut_tree(z, [[2]])
    with pytest.raises(ValueError):
        h.leaders(z, [1, 2, 1, 2])
    with pytest.raises(ValueError):
        h.leaders(z, [1, 2, 3])
    with pytest.raises(ValueError):
        h.is_isomorphic([1], [1, 1])
    for criterion, mono in [
        ("bad", None),
        ("monocrit", None),
        ("monocrit", [1.0, 2.0, 0.0]),
        ("monocrit", [1.0, 2.0]),
    ]:
        with pytest.raises(ValueError):
            h.fcluster(z, 1, criterion, monocrit=mono)
    with pytest.raises(ValueError):
        h.fclusterdata([1, 2], 1)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("n", [2, 4, 7, 9])
def test_optimal_order(method, n):
    x = np.random.default_rng(42).normal(size=(n, 3))
    z = ref.linkage(x, method)
    y = pdist(x)
    a = h.optimal_leaf_ordering(z.tolist(), y.tolist())
    b = h.linkage(x.tolist(), method, optimal_ordering=True)
    leaves = h.leaves_list(a).tolist()
    assert h.leaves_list(b).tolist() == leaves
    np.testing.assert_array_equal(np.array(a.tolist())[:, 2:], z[:, 2:])

    def cost(order):
        return np.linalg.norm(np.diff(x[order], axis=0), axis=1).sum()

    def orders(i):
        if i < n:
            return [[i]]
        left, right = [orders(int(child)) for child in z[i - n, :2]]
        return [
            merged for u in left for v in right for merged in (u + v, v + u)
        ]

    best = min(map(cost, orders(2 * n - 2)))
    assert cost(leaves) == pytest.approx(best, rel=1.0e-13)
    expected = ref.optimal_leaf_ordering(z, y)
    assert cost(leaves) <= cost(ref.leaves_list(expected)) + 1.0e-13


def test_order_validation():
    z = h.single([1.0, 2.0, 3.0])
    for y in [[[0.0], [1.0]], [1.0, 2.0], [1.0, 2.0, np.nan]]:
        with pytest.raises(ValueError):
            h.optimal_leaf_ordering(z, y)


def test_disjoint_sets():
    labels = ["a", "b", "a", None, 31, 43, 17, "c"]
    a, b = h.DisjointSet(labels), ref.DisjointSet(labels)
    assert len(a) == len(b) and list(a) == list(b)
    assert "a" in a
    for i, j in [(1, 0), (3, 4), (3, 0), (5, 6), (5, 1), (4, 6)]:
        x, y = labels[i], labels[j]
        assert a.merge(x, y) == b.merge(x, y)
        assert a.connected(x, y)
        assert a.subsets() == b.subsets()
        assert a.n_subsets == b.n_subsets
        for key in labels:
            assert a[key] == b[key]
            assert a.subset(key) == b.subset(key)
            assert a.subset_size(key) == b.subset_size(key)
    with pytest.raises(KeyError):
        a.merge("missing", None)
    nan = float("nan")
    a.add(nan)
    assert a.merge(nan, 31)
    assert nan in a.subset(31)
