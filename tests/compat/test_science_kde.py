"""Weighted Gaussian density estimation against SciPy."""

import numpy as np
import pytest
from piko.science.stats import gaussian_kde as KDE
from scipy.stats import gaussian_kde as Ref

from piko import np as p


def check(a, b):
    if isinstance(a, p.ndarray):
        assert a.shape == b.shape
        a = a.tolist()
    np.testing.assert_allclose(a, b, rtol=4.0e-12, atol=5.0e-15)


@pytest.mark.parametrize("d", [1, 2, 5])
@pytest.mark.parametrize(
    "bw",
    [
        None,
        "scott",
        "silverman",
        0.26,
        lambda model: model.scotts_factor() * 1.5,
    ],
)
@pytest.mark.parametrize("weighted", [True, False])
def test_estimation(d, bw, weighted):
    rng = np.random.default_rng(42)
    points = rng.normal(size=(d, 71))
    w = rng.random(71).tolist() if weighted else None
    fit = KDE(points.tolist(), bw, w)
    ref = Ref(points, bw, w)
    for attr in (
        "dataset",
        "factor",
        "covariance",
        "weights",
        "neff",
        "inv_cov",
        "cho_cov",
        "log_det",
    ):
        check(getattr(fit, attr), getattr(ref, attr))
    check(fit.covariance_factor(), ref.covariance_factor())
    for x in [
        points[:, 0],
        points[:, :1].T,
        rng.normal(size=(d, 26)),
        points[:, :4] * 100,
    ]:
        check(fit(x.tolist()), ref(x))
        check(fit.pdf(x.tolist()), ref.pdf(x))
        check(fit.logpdf(x.tolist()), ref.logpdf(x))
    fit.set_bandwidth("silverman")
    ref.set_bandwidth("silverman")
    check(fit.evaluate(points.tolist()), ref.evaluate(points))


@pytest.mark.parametrize("d", [1, 2, 5])
def test_integrals(d):
    rng = np.random.default_rng(11)
    x = rng.normal(size=(d, 60))
    y = rng.normal(size=(d, 20))
    w = rng.random(60)
    a = KDE(x.tolist(), weights=w.tolist())
    b = KDE(y.tolist())
    u = Ref(x, weights=w)
    v = Ref(y)
    check(a.integrate_kde(b), u.integrate_kde(v))
    check(b.integrate_kde(a), v.integrate_kde(u))
    check(
        a.integrate_gaussian([1.0] * d, np.eye(d).tolist()),
        u.integrate_gaussian([1.0] * d, np.eye(d)),
    )
    for dims in [[-1], list(reversed(range(d)))]:
        check(a.marginal(dims)(x[dims].tolist()), u.marginal(dims)(x[dims]))
    if d == 1:
        for lo, hi in [(-np.inf, np.inf), (-2, 1.3), (1, -1)]:
            check(a.integrate_box_1d(lo, hi), u.integrate_box_1d(lo, hi))
    else:
        with pytest.raises(ValueError):
            a.integrate_box_1d(0, 1)


def test_one():
    x = [0.0, 1.0, -2.0, 4.0]
    a = KDE(x, weights=[0.0, 1.0, 1.0, 0.0])
    b = Ref([1.0, -2.0])
    check(a(1.0), b(1.0))
    check(a([1.0, -1.0]), b([1.0, -1.0]))
    assert a([]).shape == (0,)
    assert a(1.0e20).item() == 0
    check(a.logpdf(1.0e20), b.logpdf(1.0e20))
    assert a.integrate_box_1d(20, 21) > 0.0
    check(a.integrate_gaussian(1, 2), b.integrate_gaussian(1, 2))


def test_sampling():
    f = KDE(
        [[1.0, 2.0, 3.0, 1.0], [2.0, -1.0, 4.0, 3.0]],
        weights=[1.0, 1.0, 2.0, 0.0],
    )
    assert f.resample(0).shape == (2, 0)
    assert f.resample().shape == (2, int(f.neff))
    a = f.resample(20000, 42)
    assert a.tolist() == f.resample(20000, p.random.default_rng(42)).tolist()
    np.testing.assert_allclose(
        np.mean(a.tolist(), axis=1), [2.25, 2.25], atol=0.05
    )


def test_invalid():
    for x in [[], [1.0], [[1], [2]], [[1, 1, 1], [1, 1, 1]], [1.0, np.inf]]:
        with pytest.raises(ValueError):
            KDE(x)
    for w in [[1.0], [-1.0, 2.0, 1.0], [0, 0, 0], [1, 0, 0]]:
        with pytest.raises(ValueError):
            KDE([1.0, 2.0, 3.0], weights=w)
    a = KDE([1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        a.set_bandwidth("invalid")
    assert a.covariance_factor() == a.factor
    with pytest.raises(ValueError):
        a([[2.0], [1.0]])
    with pytest.raises(ValueError):
        a.integrate_gaussian(1.0, [[1.0, 0.0]])


@pytest.mark.parametrize("bw", [0.01, 0.3, 1.0, 2.0])
def test_grouped_queries(bw):
    # Compare grouped evaluation with independent direct summation for
    # a mix of dense clusters, isolated points, tails and zero weights.
    rng = np.random.default_rng(42)
    x = np.r_[rng.normal(size=2048), rng.normal(size=80) + 10.0, 100.0, -40.0]
    w = rng.random(x.size) ** 5
    w[::17] = 0.0
    model = KDE(x.tolist(), bw, weights=w.tolist())
    q = np.r_[np.linspace(-18, 20, 512), 100.0, -40.0, 1.0e5]
    sigma = np.sqrt(model.covariance.item())
    ds = (q[:, None] - x) / sigma
    expected = (np.exp(-0.5 * ds**2) @ (w / w.sum())) / (
        sigma * np.sqrt(2 * np.pi)
    )
    actual = model(q.tolist())
    np.testing.assert_allclose(
        actual.tolist(), expected, rtol=3e-12, atol=1.0e-300
    )
    # Subsequent scalar queries reuse the prepared groups.
    check(model(0.0), Ref(x, bw, weights=w)(0.0))
    model.set_bandwidth(1.0)
    check(model(q.tolist()), Ref(x, 1.0, weights=w)(q))


def test_repeated_values():
    model = KDE([0.0] * 1024 + [1.0] * 1024, 0.2)
    q = np.linspace(-2.0, 3.0, 200)
    expected = Ref([0.0] * 1024 + [1.0] * 1024, 0.2)(q)
    np.testing.assert_allclose(
        model(q.tolist()).tolist(), expected, rtol=1e-12
    )
