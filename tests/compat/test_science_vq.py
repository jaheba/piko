"""Vector quantization and Lloyd iterations with explicit initial centers."""

import numpy as np
import pytest
from piko.science.cluster import vq
from scipy.cluster import vq as ref

from piko import np as p


@pytest.mark.parametrize("shape", [(100,), (17, 2), (15, 14), (400, 4)])
@pytest.mark.parametrize("k", [3, 24, 301])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_assignment(shape, k, dtype):
    rng = np.random.default_rng(42)
    a = rng.normal(size=shape).astype(dtype)
    b = rng.normal(size=(k,) + shape[1:]).astype(dtype)
    x, y = p.array(a.tolist(), dtype=dtype), p.array(b.tolist(), dtype=dtype)
    labels, distances = vq.vq(x[::-1], y)
    expected, d = ref.vq(a[::-1], b)
    np.testing.assert_array_equal(labels.tolist(), expected)
    np.testing.assert_allclose(distances.tolist(), d, rtol=2.0e-5, atol=1.0e-7)
    assert distances.dtype == dtype
    np.testing.assert_allclose(
        vq.whiten(x).tolist(), ref.whiten(a), rtol=1.0e-6
    )


@pytest.mark.parametrize("shape", [(43,), (37, 2), (25, 9)])
@pytest.mark.parametrize("steps", [1, 2, 7])
def test_lloyd(shape, steps):
    data = np.random.default_rng(21).normal(size=shape)
    initial = data[:5].copy()
    a, b = vq.kmeans2(
        data.tolist(), initial.tolist(), iter=steps, minit="matrix"
    )
    c, d = ref.kmeans2(data, initial, iter=steps, minit="matrix")
    np.testing.assert_allclose(a.tolist(), c, atol=1.0e-13)
    np.testing.assert_array_equal(b.tolist(), d)
    x, dist = vq.kmeans(data.tolist(), initial.tolist(), iter=steps)
    expected, cost = ref.kmeans(data, initial, iter=steps)
    np.testing.assert_allclose(x.tolist(), expected, atol=1.0e-13)
    assert dist == pytest.approx(cost)


@pytest.mark.parametrize("threshold", [0.0, 1.0, 1.0e10])
def test_threshold(threshold):
    data = np.arange(100, dtype=float)
    initial = data[:4].copy()
    x, dist = vq.kmeans(data.tolist(), initial.tolist(), thresh=threshold)
    expected, cost = ref.kmeans(data, initial, thresh=threshold)
    np.testing.assert_allclose(x.tolist(), expected)
    assert dist == pytest.approx(cost)


@pytest.mark.parametrize("method", ["++", "points", "random"])
def test_initialization(method):
    rng = np.random.default_rng(133)
    data = np.vstack(
        [rng.normal(center, 0.2, size=(50, 2)) for center in (-2.0, 2.0)]
    ).tolist()
    a, b = vq.kmeans2(data, 2, minit=method, rng=42)
    c, d = vq.kmeans2(data, 2, minit=method, rng=p.random.default_rng(42))
    assert a.tolist() == c.tolist() and b.tolist() == d.tolist()
    labels, dist = vq.vq(data, a)
    assert b.tolist() == labels.tolist()
    assert dist.mean() < 0.5
    x, cost = vq.kmeans(data, 2, seed=12)
    assert sorted(x[:, 0].tolist()) == pytest.approx([-2.0, 2.0], abs=0.1)
    assert cost == pytest.approx(vq.vq(data, x)[1].mean())


def test_large_values():
    centers, dist = vq.kmeans([1.0e308, 1.0e308], [1.0e308])
    assert centers.tolist() == [1.0e308] and dist == 0.0


def test_constants_and_empty_cluster():
    with pytest.warns(UserWarning):
        assert vq.whiten([3.0, 3.0]).tolist() == [3.0, 3.0]
    x = [0.0, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0]
    guess = [0.0, 0.0, 12.0]
    with pytest.warns(UserWarning):
        centers, labels = vq.kmeans2(x, guess, iter=1)
    assert centers.tolist() == [2.2, 0.0, 10.0]
    assert labels.tolist() == [0, 0, 0, 0, 0, 2, 2]
    with pytest.raises(vq.ClusterError):
        vq.kmeans2(x, guess, missing="raise")
    centers, cost = vq.kmeans(x, guess)
    assert centers.tolist() == [2.2, 10.0]
    assert cost == pytest.approx(1.6)
    labels, _ = vq.vq([0.0, 1.0], [2.0, -2.0, 0.0] * 5)
    assert labels.tolist() == [2, 0]


def test_validation():
    for a, b in [([[1]], [1]), ([1], []), ([np.inf], [1]), ([[1]], [[2, 3]])]:
        with pytest.raises(ValueError):
            vq.vq(a, b)
    for kwargs in [{"minit": "unknown"}, {"missing": "skip"}, {"iter": 0}]:
        with pytest.raises(ValueError):
            vq.kmeans2([1.0, 2.0], 2, **kwargs)
    with pytest.raises(ValueError):
        vq.kmeans([1.0, 2.0], 3)
    with pytest.raises(ValueError):
        vq.kmeans([1.0, 2.0], 2, thresh=-1)
    with pytest.raises(TypeError):
        vq.kmeans([1.0, 2.0], 2, seed=1, rng=2)
