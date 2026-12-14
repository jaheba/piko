"""Minimum filter orders, resonators and comb filters."""

import numpy
import pytest
from piko.science import signal
from scipy import signal as reference


@pytest.mark.parametrize(
    "family,name",
    [
        ("butter", "buttord"),
        ("cheby1", "cheb1ord"),
        ("cheby2", "cheb2ord"),
        ("ellip", "ellipord"),
    ],
)
@pytest.mark.parametrize(
    "wp,ws",
    [
        (0.2, 0.3),
        (0.5, 0.3),
        ([0.2, 0.5], [0.12, 0.62]),
        ([0.12, 0.62], [0.2, 0.5]),
        ([0.2, 0.8], [0.3, 0.5]),
    ],
)
@pytest.mark.parametrize(
    "analog,fs", [(True, None), (False, None), (False, 200)]
)
def test_filter_order(family, name, wp, ws, analog, fs):
    if fs:
        wp = numpy.asarray(wp) * fs / 2
        ws = numpy.asarray(ws) * fs / 2
    params = wp, ws, 1.0, 45.0
    n, wn = getattr(signal, name)(*params, analog=analog, fs=fs)
    expected, target = getattr(reference, name)(*params, analog=analog, fs=fs)
    assert n == expected
    stop = numpy.size(wp) == 2 and wp[0] < ws[0]
    # The reference searches for the two balanced edges numerically.
    numpy.testing.assert_allclose(
        wn.tolist() if hasattr(wn, "tolist") else wn,
        target,
        rtol=1e-4 if stop else 5e-13,
    )
    sos = signal.iirdesign(
        *params, analog=analog, ftype=family, output="sos", fs=fs
    )
    edges = numpy.concatenate([numpy.atleast_1d(wp), numpy.atleast_1d(ws)])
    if analog:
        b, a = signal.sos2tf(sos)
        _, response = reference.freqs(b.tolist(), a.tolist(), worN=edges)
    else:
        _, response = reference.freqz_sos(
            numpy.asarray(sos.tolist()), worN=edges, fs=fs or 2
        )
    loss = -20 * numpy.log10(abs(response))
    assert max(loss[: len(edges) // 2]) <= 1 + 1e-6
    assert min(loss[len(edges) // 2 :]) >= 45 - 1e-6


@pytest.mark.parametrize("q", [2, 3, 10, 100])
@pytest.mark.parametrize(
    "freq,fs", [(0.2, 2), (50, 1000), (0.4, 2), (0.25, 2)]
)
def test_resonators(q, freq, fs):
    for name in ("iirnotch", "iirpeak", "iircomb"):
        for options in (
            [
                {"ftype": kind, "pass_zero": flag}
                for kind in ("peak", "notch")
                for flag in (True, False)
            ]
            if name == "iircomb"
            else [{}]
        ):
            actual = getattr(signal, name)(freq, q, fs=fs, **options)
            target = getattr(reference, name)(freq, q, fs=fs, **options)
            for a, b in zip(actual, target, strict=True):
                numpy.testing.assert_allclose(
                    a.tolist(), b, atol=2e-15, rtol=2e-14
                )


def test_order_validation():
    for wp, ws in [
        (0.2, 0.2),
        ([0.2, 0.5], [0.4, 0.6]),
        (0.1, [0.2, 0.3]),
        ([0.4, 0.1], [0.2, 0.3]),
        (0, 1.2),
        (0.1, 1.1),
        ([], []),
    ]:
        with pytest.raises(ValueError):
            signal.iirdesign(wp, ws, 1, 50)
    for kwargs in [{"analog": True, "fs": 1}, {"ftype": "bad"}]:
        with pytest.raises(ValueError):
            signal.iirdesign(0.1, 0.2, 1, 40, **kwargs)
    for call in [
        lambda: signal.iircomb(0.3, 40),
        lambda: signal.iircomb(0, 40),
        lambda: signal.iircomb(0.5, 40, "bad"),
        lambda: signal.iirpeak(1, -1),
        lambda: signal.iirnotch(2, 30),
    ]:
        with pytest.raises(ValueError):
            call()
    with pytest.raises(NotImplementedError):
        signal.iirpeak(0.2, 1, xp=numpy)
