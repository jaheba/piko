"""Differential checks of optimal filter lengths and sample-rate conversions."""

import numpy
import pytest
from piko.science import signal
from scipy import signal as reference

from piko import np


def check(actual, expected, *, single=False):
    assert isinstance(actual, np.ndarray)
    assert actual.shape == expected.shape
    assert str(actual.dtype) == str(expected.dtype)
    tol = 3e-6 if single or expected.dtype.char in "fF" else 2e-12
    numpy.testing.assert_allclose(
        actual.tolist(), expected, atol=tol, rtol=tol
    )


@pytest.mark.parametrize("ripple", [8.0, 21.0, 27.0, 50.0, 60.0, -75.0])
def test_kaiser(ripple):
    assert signal.kaiser_beta(ripple) == pytest.approx(
        reference.kaiser_beta(ripple)
    )
    n, beta = signal.kaiserord(ripple, 0.04)
    assert (n, beta) == pytest.approx(reference.kaiserord(ripple, 0.04))
    assert signal.kaiser_atten(n, 0.04) == pytest.approx(
        reference.kaiser_atten(n, 0.04)
    )


@pytest.mark.parametrize("n", [1, 11, 46, 99])
@pytest.mark.parametrize(
    ("edges", "kind"),
    [
        (2, True),
        (2, "highpass"),
        ([1, 4], "bandpass"),
        ([1, 3, 4], "bandstop"),
        ([1, 2, 3, 4], False),
    ],
)
@pytest.mark.parametrize(
    "options", [{}, {"width": 0.3}, {"scale": False, "window": "hann"}]
)
def test_window_design(n, edges, kind, options):
    args = dict(numtaps=n, cutoff=edges, pass_zero=kind, fs=10, **options)
    if n % 2 == 0 and kind == "highpass":
        with pytest.raises(ValueError):
            signal.firwin(**args)
    else:
        check(signal.firwin(**args), reference.firwin(**args))


MODES = ["constant", "edge", "symmetric", "reflect", "wrap", "line", "smooth"]


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("up,down", [(1, 1), (3, 2), (2, 9), (11, 3)])
def test_upfirdn(mode, up, down):
    rng = numpy.random.default_rng(42)
    x = rng.normal(size=(10, 3)) + 1j * rng.normal(size=(10, 3))
    for taps in (rng.normal(size=1), rng.normal(size=6), rng.normal(size=21)):
        kwargs = {
            "up": up,
            "down": down,
            "axis": 0,
            "mode": mode,
            "cval": 0.25,
        }
        actual = signal.upfirdn(taps, np.array(x)[::-1], **kwargs)
        expected = reference.upfirdn(taps, x[::-1], **kwargs)
        check(actual, expected)


@pytest.mark.parametrize(
    "up,down", [(1, 1), (3, 2), (4, 6), (160, 147), (1, 5)]
)
@pytest.mark.parametrize("dtype", ["float64", "float32", "complex64", "int64"])
def test_resample_poly(up, down, dtype):
    x = numpy.arange(80).reshape(2, 40).astype(dtype)
    if x.dtype.kind == "c":
        x.imag = x.real[:, ::-1]
    for window in (
        ("kaiser", 5.0),
        "hann",
        [0.25, 0.25, 0.25, 0.25],
        numpy.ones(3, dtype="float32"),
    ):
        args = {"up": up, "down": down, "axis": -1, "window": window}
        check(
            signal.resample_poly(x, **args), reference.resample_poly(x, **args)
        )


@pytest.mark.parametrize(
    "padtype", [*MODES, "mean", "median", "maximum", "minimum"]
)
def test_poly_extension(padtype):
    x = numpy.random.default_rng(12).normal(size=(41, 2))
    args = {"up": 2, "down": 3, "padtype": padtype}
    if padtype == "constant":
        args["cval"] = 0.75
    check(signal.resample_poly(x, **args), reference.resample_poly(x, **args))


def test_invalid_parameters():
    with pytest.raises(ValueError):
        signal.kaiserord(7.0, 0.1)
    for edges in ([], [1, 2], [-1], [0.5, 0.4], [[0.1, 0.2]], 0.0):
        with pytest.raises(ValueError):
            signal.firwin(5, edges)
    for kwargs in (
        {"pass_zero": "bad"},
        {"pass_zero": "bandpass"},
        {"fs": 0},
    ):
        with pytest.raises(ValueError):
            signal.firwin(5, 0.1, **kwargs)
    with pytest.raises(ValueError):
        signal.firwin(5, [0.1, 0.2], pass_zero="lowpass")
    with pytest.raises(ValueError):
        signal.upfirdn([], [1.0])
    with pytest.raises(ValueError):
        signal.upfirdn([1.0], [1.0], mode="mean")
    with pytest.raises(ValueError):
        signal.resample_poly([1.0], 0, 1)
    with pytest.raises(ValueError):
        signal.resample_poly([1.0], 2, 3, padtype="edge", cval=1.0)
    with pytest.raises(ValueError):
        signal.resample_poly([1.0], 2, 3, padtype="bad")


@pytest.mark.parametrize("domain", ["time", "freq"])
@pytest.mark.parametrize(
    "dtype", ["float64", "complex128", "float32", "complex64"]
)
def test_periodic(domain, dtype):
    rng = numpy.random.default_rng(42)
    for n in (1, 2, 7, 8, 17):
        x = rng.normal(size=(2, n)).astype(dtype)
        if x.dtype.kind == "c":
            x.imag = rng.normal(size=x.shape)
        for m in (1, 2, 7, 8, 15, 16):
            args = {"axis": -1, "domain": domain}
            y = signal.resample(x, m, **args)
            check(y, reference.resample(x, m, **args))


@pytest.mark.parametrize("n", [8, 9])
@pytest.mark.parametrize("dtype", ["float64", "complex64"])
@pytest.mark.parametrize(
    "window", ["hann", ("kaiser", 5.0), lambda f: f**2, None]
)
def test_frequency_window(n, dtype, window):
    x = numpy.arange(n).astype(dtype)
    t = [1.5, 2.25]
    for w in (window, numpy.linspace(-1.0, 1.0, n)):
        y, times = signal.resample(x, 13, t, window=w)
        expected, grid = reference.resample(x, 13, t, window=w)
        # SciPy's transform runs in input precision before windowing
        # can promote the result. Check that result and a double FFT.
        check(y, expected, single=dtype == "complex64")
        if dtype == "complex64" and w is not None:
            accurate = reference.resample(x.astype("complex128"), 13, window=w)
            check(y, accurate)
        check(times, grid)


def test_periodic_errors():
    for kwargs in ({"window": [1.0]}, {"t": [0]}, {"domain": "space"}):
        with pytest.raises(ValueError):
            signal.resample([1, 2], 3, **kwargs)
    with pytest.raises(ValueError):
        signal.resample([], 3)
