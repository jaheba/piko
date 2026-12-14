"""Polynomial roots, analog filters and digital delay."""

import math

import numpy
import pytest
from piko.science import signal
from scipy import signal as reference


def compare(actual, expected, tol=3e-12):
    for a, b in zip(actual, expected, strict=True):
        numpy.testing.assert_allclose(a.tolist(), b, atol=tol, rtol=tol)


@pytest.mark.parametrize("order", [1, 2, 3, 4, 5, 7])
@pytest.mark.parametrize(
    "kind,w", [("low", 3), ("high", 20), ("band", [1, 4]), ("stop", [0.2, 2])]
)
def test_analog_filters(order, kind, w):
    args = (order, 1, 50, w, kind, True)
    b, a = reference.ellip(*args)
    z, p, k = reference.ellip(*args, output="zpk")
    for n in (None, 31, 0, [0.1, 1, 3, 5], 2.5):
        compare(signal.freqs(b, a, n), reference.freqs(b, a, n), 1e-9)
        compare(signal.freqs_zpk(z, p, k, n), reference.freqs_zpk(z, p, k, n))
    for mode, num, den in [("ba", b, a), ("zp", z, p)]:
        compare(
            (signal.findfreqs(num, den, 35, mode),),
            (reference.findfreqs(num, den, 35, mode),),
        )


@pytest.mark.parametrize("order", [1, 2, 3, 4, 5, 6, 7, 9])
def test_recover_roots(order):
    for b, a in [
        reference.butter(order, 0.3),
        reference.ellip(order, 1, 40, 0.4),
    ]:
        z, p, k = signal.tf2zpk(b, a)
        # Repeated roots at -1 are ill-conditioned. Test coefficients
        # and transfer function, independent of particular root ordering.
        compare(signal.zpk2tf(z, p, k), (b, a), 1e-10)
        sos = signal.tf2sos(b, a)
        compare(signal.freqz_sos(sos), reference.freqz(b, a), 1e-8)
    z, p, k = signal.tf2zpk([1, 0, 0], [1, 1j, 0])
    assert z.tolist() == [0, 0] and p.tolist() == [-1j, 0] and k == 1


@pytest.mark.parametrize("whole", [True, False])
@pytest.mark.parametrize("w", [10, 31, 256, [0.1, 0.5, 0.75, 1, 2]])
def test_group_delay(whole, w):
    for system in [
        ([1, 2, 3], [1]),
        ([0, 0, 1], [1]),
        reference.cheby2(4, 30, 0.4),
    ]:
        compare(
            signal.group_delay(system, w, whole, fs=10),
            reference.group_delay(system, w, whole, fs=10),
            2e-8,
        )


def test_normalization_and_errors():
    captured = []
    w, h = signal.freqs([1], [1, 1], plot=lambda *x: captured.append(x))
    assert captured[0][0] is w and captured[0][1] is h
    with pytest.warns(signal.BadCoefficients):
        b, a = signal.normalize([0, 1e-20, 2], [0, 2, 1])
    assert b.tolist() == [1] and a.tolist() == [1, 0.5]
    with pytest.warns(UserWarning):
        assert signal.group_delay(([1, -1], [1]), w=[0])[1][0] == 0
    with pytest.warns(UserWarning):
        assert signal.group_delay(([1, 1], [1]), w=[math.pi])[1][0] == 0
    # An odd type II filter has a transmission zero at Nyquist. The
    # phase derivative is undefined even if roundoff gives finite delay.
    with pytest.warns(UserWarning, match="Singular"):
        assert (
            signal.group_delay(reference.cheby2(3, 30, 0.4), w=[math.pi])[1][0]
            == 0
        )
    with pytest.warns(UserWarning, match="Small denominator"):
        assert signal.group_delay(([0, 1e-30], [1]), w=[0])[1][0] == 1
    for call in [
        lambda: signal.tf2zpk([1], [0]),
        lambda: signal.tf2zpk([math.inf], [1]),
        lambda: signal.findfreqs([1], [1], 5, "other"),
        lambda: signal.freqs([1], [1], -1),
        lambda: signal.freqs([1], [1], [[1]]),
    ]:
        with pytest.raises(ValueError):
            call()
