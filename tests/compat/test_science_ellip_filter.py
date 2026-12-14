"""Elliptic analog prototypes and responses."""

import numpy
import pytest
from piko.science import signal
from scipy import signal as reference


@pytest.mark.parametrize("order", [0, 1, 2, 3, 4, 5, 8, 11])
@pytest.mark.parametrize("rp,rs", [(0.5, 50), (0.1, 100), (2, 35)])
def test_ellipap(order, rp, rs):
    z, p, k = signal.ellipap(order, rp, rs)
    ref_z, ref_p, ref_k = reference.ellipap(order, rp, rs)
    for a, b in [(z, ref_z), (p, ref_p)]:
        assert a.shape == b.shape
        numpy.testing.assert_allclose(a.tolist(), b, rtol=3e-10, atol=2e-12)
    assert k == pytest.approx(ref_k, rel=1e-10, abs=0)


@pytest.mark.parametrize("order", [1, 2, 3, 6, 9])
@pytest.mark.parametrize(
    "kind,w",
    [("low", 100), ("high", 200), ("band", [64, 220]), ("stop", [100, 160])],
)
def test_elliptic_response(order, kind, w):
    args = order, 0.5, 60, w, kind
    actual = signal.ellip(*args, fs=1000, output="sos")
    target = reference.ellip(*args, fs=1000, output="sos")
    _, h = signal.freqz_sos(actual)
    _, r = reference.freqz_sos(target)
    numpy.testing.assert_allclose(h.tolist(), r, rtol=1e-9, atol=1e-10)
    _, p, _ = signal.ellip(*args, fs=1000, output="zpk")
    assert max(map(abs, p.tolist())) < 1


def test_invalid_elliptic():
    for order, rp, rs in [
        (-1, 1, 40),
        (1, 0, 20),
        (3, 2, 1),
        (3, 1, 1),
        (5, 1, None),
    ]:
        with pytest.raises(ValueError):
            signal.ellipap(order, rp, rs)
    with pytest.raises(NotImplementedError):
        signal.ellipap(2, 1, 40, xp=numpy)
