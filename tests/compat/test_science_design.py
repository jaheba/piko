"""Butterworth filters and direct, root and cascade responses."""

import math

import numpy
import pytest
from piko.science import signal
from scipy import signal as reference

from piko import np


def check(actual, expected, tol=1e-12):
    for value, target in zip(actual, expected, strict=True):
        if isinstance(target, numpy.ndarray):
            assert isinstance(value, np.ndarray)
            assert target.shape == value.shape
            value = value.tolist()
        numpy.testing.assert_allclose(value, target, rtol=tol, atol=tol)


@pytest.mark.parametrize("order", [0, 1, 2, 3, 6, 9])
@pytest.mark.parametrize(
    ("kind", "w"),
    [
        ("low", 0.16),
        ("highpass", 0.63),
        ("band", [0.13, 0.53]),
        ("bandstop", [0.3, 0.7]),
    ],
)
@pytest.mark.parametrize("analog", [True, False])
def test_design(order, kind, w, analog):
    check(signal.buttap(order), reference.buttap(order))
    for output in ("ba", "zpk"):
        args = order, w, kind, analog, output
        check(signal.butter(*args), reference.butter(*args), tol=5e-11)


@pytest.mark.parametrize("kind", ["lowpass", "high", "bandpass", "stop"])
@pytest.mark.parametrize("order", [1, 2, 3, 4, 7])
def test_design_with_fs(kind, order):
    w = 17 if kind in ("lowpass", "high") else [13, 39]
    expected = reference.butter(order, w, kind, output="sos", fs=100)
    actual = signal.butter(order, w, kind, output="sos", fs=100)
    check((actual,), (expected,))
    check(
        signal.freqz_sos(actual, fs=100), reference.freqz_sos(expected, fs=100)
    )


@pytest.mark.parametrize("kind", ["band", "stop"])
def test_symmetric_sections(kind):
    x = numpy.random.default_rng(42).normal(size=1024)
    for n in range(1, 11):
        # Poles at equal radii can lead to different section ordering.
        args = (n, [0.05, 0.95], kind, False, "sos")
        sos = signal.butter(*args)
        expected = reference.butter(*args)
        check(signal.freqz_sos(sos), reference.freqz_sos(expected), tol=1e-10)
        check(
            (signal.sosfilt(sos, x),),
            (reference.sosfilt(expected, x),),
            tol=1e-10,
        )


@pytest.mark.parametrize("whole", [True, False])
@pytest.mark.parametrize("worN", [0, 1, 127, 128, None, [0, 0.3, 1, 2.1], 0.5])
def test_responses(whole, worN):
    b, a = reference.butter(4, 0.44)
    z, p, k = reference.butter(4, 0.44, output="zpk")
    kwargs = {"whole": whole, "worN": worN, "fs": 8}
    check(
        signal.freqz_zpk(z, p, k, **kwargs),
        reference.freqz_zpk(z, p, k, **kwargs),
    )
    for include in (True, False):
        kwargs["include_nyquist"] = include
        check(signal.freqz(b, a, **kwargs), reference.freqz(b, a, **kwargs))
        for taps in (
            numpy.linspace(0, 1, 46),
            numpy.exp(1j * numpy.arange(47)),
        ):
            check(
                signal.freqz(taps, **kwargs), reference.freqz(taps, **kwargs)
            )


def test_callback():
    captured = []
    result = signal.freqz([1, 1], plot=lambda w, h: captured.append((w, h)))
    assert captured[0][0] is result[0]
    assert captured[0][1] is result[1]
    _, response = signal.freqz([1], [1, -1], worN=[0.0])
    assert math.isinf(response[0].real)


def test_errors():
    for order, w in (
        (-1, 0.5),
        (1, [0.1, 0.2]),
        (1, 1),
        (1, 0),
        (2, math.nan),
    ):
        with pytest.raises(ValueError):
            signal.butter(order, w)
    for options in (
        {"analog": True, "fs": 4},
        {"btype": "other"},
        {"output": "other"},
    ):
        with pytest.raises(ValueError):
            signal.butter(1, 0.2, **options)
    with pytest.raises(ValueError):
        signal.butter(1, [0.5, 0.4], "band")
    check(
        (signal.butter(1, 1, analog=True, output="sos"),),
        (reference.butter(1, 1, analog=True, output="sos"),),
    )
    for options in ({"worN": -1}, {"fs": 0}, {"worN": [[1.0, 2.0]]}):
        with pytest.raises(ValueError):
            signal.freqz([1], **options)
    with pytest.raises(ValueError):
        signal.freqz([[1]])
    with pytest.raises(ValueError):
        signal.freqz([])
