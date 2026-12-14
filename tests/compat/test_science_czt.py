"""Chirp z transforms, repeated sweeps and the roots of unity."""

import cmath
import math

import numpy
import pytest
from piko.science import signal
from scipy import signal as reference


def check(a, b):
    assert a.shape == b.shape
    numpy.testing.assert_allclose(a.tolist(), b, rtol=3e-11, atol=2e-11)


@pytest.mark.parametrize(
    "n,m", [(1, 1), (3, 1), (8, 13), (24, 17), (91, 95), (124, 64), (7, 137)]
)
@pytest.mark.parametrize(
    "w,a",
    [
        (None, 1),
        (None, 1j),
        (cmath.rect(1, -0.23), 1 + 0.03j),
        (cmath.rect(0.9997, -0.07), 1.01),
    ],
)
def test_spirals(n, m, w, a):
    rng = numpy.random.default_rng(42)
    x = rng.normal(size=(n, 3)) + 1j * rng.normal(size=(n, 3))
    plan = signal.CZT(n, m, w, a)
    points = reference.czt_points(m, w, a)
    check(plan.points(), points)
    check(signal.czt_points(m, w, a), points)
    actual = plan(x, axis=0)
    # Independent evaluation avoids the reference transform's rounding
    # amplification when points spiral away from the unit circle.
    expected = points[:, None] ** (-numpy.arange(n)) @ x
    check(actual, expected)
    check(signal.czt(x, m, w, a, axis=0), expected)
    if w is None or abs(w) == 1:
        check(actual, reference.czt(x, m, w, a, axis=0))


@pytest.mark.parametrize(
    "n,m", [(1, 2), (11, 19), (128, None), (127, 12), (140, 256)]
)
@pytest.mark.parametrize("fn", [[23, 6], [-4, 10], 100])
@pytest.mark.parametrize("endpoint", [False, True])
def test_zoom(n, m, fn, endpoint):
    plan = signal.ZoomFFT(n, fn, m, fs=200, endpoint=endpoint)
    x = numpy.random.default_rng(42).normal(size=(3, n))
    expected = reference.zoom_fft(x, fn, m, fs=200, endpoint=endpoint)
    check(plan(x), expected)
    check(signal.zoom_fft(x, fn, m, fs=200, endpoint=endpoint), expected)
    check(
        plan.points(),
        reference.ZoomFFT(n, fn, m, fs=200, endpoint=endpoint).points(),
    )


def test_zoom_resolution():
    n = 8192
    x = numpy.exp(2j * math.pi * (130.25 / n) * numpy.arange(n))
    actual = signal.zoom_fft(x, [130, 131], 101, fs=n, endpoint=True)
    assert abs(actual[25]) == pytest.approx(n, rel=1e-13)
    # The transform sums all measurements for m=1.
    assert signal.czt([1, 2, 3], 1).tolist() == [6]


def test_czt_validation():
    for call in [
        lambda: signal.CZT(0),
        lambda: signal.CZT(1.5),
        lambda: signal.CZT(2, 0),
        lambda: signal.CZT(3, w=0),
        lambda: signal.CZT(4)([1, 2]),
        lambda: signal.czt_points(2, 0),
        lambda: signal.ZoomFFT(3, []),
        lambda: signal.ZoomFFT(2, 1, 1, endpoint=True),
        lambda: signal.ZoomFFT(3, 1, fs=0),
    ]:
        with pytest.raises(ValueError):
            call()
