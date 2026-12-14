"""Check scalar distances and pairwise layout against SciPy."""

import numpy
import pytest
from piko.science.spatial import distance
from scipy.spatial import distance as reference

from piko import np

METRICS = (
    "braycurtis",
    "canberra",
    "chebyshev",
    "cityblock",
    "correlation",
    "cosine",
    "euclidean",
    "hamming",
    "jaccard",
    "minkowski",
    "sqeuclidean",
)


@pytest.mark.parametrize("metric", METRICS)
@pytest.mark.parametrize("weighted", [True, False])
def test_distances(metric, weighted):
    rng = numpy.random.default_rng(42)
    a = rng.integers(-5, 5, (8, 9))
    b = rng.integers(-5, 5, (5, 9))
    options = {"w": rng.uniform(0, 1, 9)} if weighted else {}
    if metric == "minkowski":
        options["p"] = 1.5
    x, y = np.asarray(a), np.asarray(b)
    value = getattr(distance, metric)(x[0], y[0], **options)
    expected = getattr(reference, metric)(a[0], b[0], **options)
    assert value == pytest.approx(expected)
    cross = distance.cdist(x[::-1], y, metric, **options)
    numpy.testing.assert_allclose(
        cross.tolist(),
        reference.cdist(a[::-1], b, metric, **options),
        atol=1e-14,
    )
    out = np.zeros(30)[1:-1]
    result = distance.pdist(x, metric, out=out, **options)
    assert result is out
    numpy.testing.assert_allclose(
        result.tolist(), reference.pdist(a, metric, **options), atol=1e-14
    )


@pytest.mark.parametrize("n", [1, 2, 3, 7, 30])
def test_condensed(n):
    v = numpy.arange(n * (n - 1) // 2, dtype="int32")
    full = distance.squareform(np.array(v.tolist(), dtype="int32"))
    assert full.shape == (n, n)
    assert full.dtype == "int32"
    assert full.tolist() == reference.squareform(v).tolist()
    assert distance.squareform(full).tolist() == v.tolist()


def test_metric_callable():
    def first(u, v, scale):
        return abs(u[0] - v[0]) * scale

    x = [[2, 1], [4, 2], [9, 0]]
    assert distance.pdist(x, first, scale=3).tolist() == [6, 21, 15]


def test_empty_and_invalid():
    assert distance.cdist(np.zeros((0, 2)), np.zeros((1, 2))).shape == (0, 1)
    assert distance.pdist(np.zeros((1, 3))).shape == (0,)
    with pytest.raises(ValueError):
        distance.squareform([1, 2])
    with pytest.raises(ValueError):
        distance.squareform([[0, 1], [2, 0]])
    with pytest.raises(ValueError):
        distance.pdist([[1, 2], [2, 3]], w=[1, -1])
    with pytest.raises(ValueError):
        distance.cdist([[1]], [[2, 3]])
    with pytest.raises(ValueError):
        distance.pdist([[1], [2]], out=np.zeros(2))


@pytest.mark.parametrize(
    "name",
    ["dice", "rogerstanimoto", "russellrao", "sokalsneath", "yule", "jaccard"],
)
@pytest.mark.parametrize("weighted", [True, False])
@pytest.mark.parametrize("n", [7, 129])
def test_boolean(name, weighted, n):
    rng = numpy.random.default_rng(42)
    a = rng.random((8, n)) > 0.5
    b = rng.random((5, n)) > 0.5
    w = rng.random(n) if weighted else None
    opts = {} if w is None else {"w": w.tolist()}
    value = getattr(distance, name)(a[0].tolist(), b[0].tolist(), **opts)
    expected = getattr(reference, name)(a[0], b[0], **opts)
    assert value == pytest.approx(expected)
    numpy.testing.assert_allclose(
        distance.cdist(a.tolist(), b.tolist(), name, **opts).tolist(),
        reference.cdist(a, b, name, **opts),
    )
    numpy.testing.assert_allclose(
        distance.pdist(a.tolist(), name, **opts).tolist(),
        reference.pdist(a, name, **opts),
    )


@pytest.mark.parametrize("name", ["mahalanobis", "seuclidean"])
@pytest.mark.parametrize("explicit", [True, False])
def test_scaled_distances(name, explicit):
    rng = numpy.random.default_rng(34)
    x, y = rng.normal(size=(2, 17, 5))
    raw = rng.normal(size=(5, 5))
    if name == "mahalanobis":
        options = {"VI": (raw @ raw.T).tolist()}
    else:
        options = {"V": numpy.var(x, axis=0).tolist()}
    actual = getattr(distance, name)(x[0].tolist(), y[1].tolist(), **options)
    assert actual == pytest.approx(
        getattr(reference, name)(x[0], y[1], **options)
    )
    if not explicit:
        options = {}
    a, b = np.asarray(x), np.asarray(y)
    numpy.testing.assert_allclose(
        distance.pdist(a[::-1], name, **options).tolist(),
        reference.pdist(x[::-1], name, **options),
        rtol=1.0e-12,
    )
    out = np.empty((17, 17))
    assert distance.cdist(a, b, name, out=out, **options) is out
    numpy.testing.assert_allclose(
        out.tolist(), reference.cdist(x, y, name, **options), rtol=1.0e-12
    )


def test_covariance_conditioning():
    rng = numpy.random.default_rng(33)
    x = rng.normal(size=(21, 3))
    x[:, 2] = x[:, 1] + 1e-10 * x[:, 2]
    # Mahalanobis distance is invariant under invertible column operations.
    # Recover the small independent component before centering so that
    # roundoff in the reference QR cannot dominate the error being tested.
    basis = x.copy()
    basis[:, 2] = (x[:, 2] - x[:, 1]) * 1e10
    q, _ = numpy.linalg.qr(basis - basis.mean(axis=0))
    expected = reference.pdist(q) * numpy.sqrt(20.0)
    actual = distance.pdist(x.tolist(), "mahalanobis")
    numpy.testing.assert_allclose(actual.tolist(), expected, atol=2.0e-5)
    assert (
        distance.pdist([[1.0e30], [1], [2]], "seuclidean", V=[1.0])[2] == 1.0
    )


@pytest.mark.parametrize("axis", [0, 1, -1, None])
@pytest.mark.parametrize("base", [None, 2, 10])
@pytest.mark.parametrize("keep", [True, False])
def test_js_distance(axis, base, keep):
    u, v = numpy.random.default_rng(29).uniform(size=(2, 7, 5))
    u[1, :2] = 0
    v[3, 3:] = 0
    expected = reference.jensenshannon(u, v, base, axis=axis, keepdims=keep)
    actual = distance.jensenshannon(
        u.tolist(), v.tolist(), base, axis=axis, keepdims=keep
    )
    numpy.testing.assert_allclose(
        actual.tolist() if hasattr(actual, "tolist") else actual, expected
    )
    numpy.testing.assert_allclose(
        distance.cdist(u.tolist(), v.tolist(), "jensenshannon").tolist(),
        reference.cdist(u, v, "jensenshannon"),
    )


def test_distance_errors():
    for name in ["seuclidean", "mahalanobis"]:
        with pytest.raises(TypeError):
            distance.pdist([[1], [2]], name, invalid=True)
    with pytest.raises(ValueError):
        distance.sokalsneath([False], [False])
    with pytest.raises(ValueError):
        distance.pdist([[1, 2], [3, 4]], "mahalanobis")
    with pytest.raises(ValueError):
        distance.pdist([[1, 2], [3, 4], [5, 6]], "mahalanobis")
    with pytest.raises(ValueError):
        distance.pdist([[1], [2]], "mahalanobis", VI=[1])
    with pytest.raises(ValueError):
        distance.pdist([[1], [2]], "seuclidean", V=[1, 2])
    with pytest.raises(ValueError):
        distance.seuclidean([1], [1], [0.0])
    with pytest.raises(ValueError):
        distance.mahalanobis([1], [2], [[1, 2]])
    assert numpy.isnan(distance.pdist([[0, 1], [0, 2]], "seuclidean")[0])
    assert numpy.isnan(distance.jensenshannon([0, 0], [1, 1]))


def test_validation():
    for n in range(1, 10):
        y = numpy.arange(n * (n - 1) // 2, dtype=float)
        d = reference.squareform(y)
        assert distance.is_valid_y(y.tolist())
        assert distance.is_valid_dm(d.tolist())
        assert distance.num_obs_dm(d.tolist()) == n
        if n > 1:
            assert distance.num_obs_y(y.tolist()) == n
    data = [[0.0, 1.001], [1.0, 0.0]]
    assert not distance.is_valid_dm(data)
    assert distance.is_valid_dm(data, tol=0.01)
    assert not distance.is_valid_y([1, 2])
    for f, arg in [
        (distance.is_valid_dm, [[1]]),
        (distance.is_valid_dm, [1]),
        (distance.is_valid_y, [[1]]),
    ]:
        with pytest.warns(UserWarning, match="invalid"):
            assert not f(arg, warning=True, name="invalid")
        with pytest.raises(ValueError):
            f(arg, throw=True)
    with pytest.raises(ValueError):
        distance.num_obs_y([])


@pytest.mark.parametrize("n,m,k", [(1, 9, 1), (32, 200, 7), (151, 700, 3)])
def test_hausdorff(n, m, k):
    rng = numpy.random.default_rng(42)
    a, b = rng.normal(size=(n, k)), rng.normal(size=(m, k))
    expected = reference.directed_hausdorff(a, b)
    for kw in [{}, {"seed": 3}, {"rng": np.random.default_rng(30)}]:
        assert distance.directed_hausdorff(
            a.tolist(), b.tolist(), **kw
        ) == pytest.approx(expected)
    d, i, j = distance.directed_hausdorff(b.tolist(), b.tolist())
    assert d == 0 and i == j


def test_invalid_point_sets():
    with pytest.raises(ValueError):
        distance.directed_hausdorff([[0, 1]], [[1]])
    with pytest.raises(ValueError):
        distance.directed_hausdorff([[numpy.nan]], [[1]])
    with pytest.raises(TypeError):
        distance.directed_hausdorff([[0]], [[1]], rng=1, seed=1)
