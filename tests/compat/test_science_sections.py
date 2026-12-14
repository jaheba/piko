"""Interchange between second-order cascades and filter representations."""

import numpy
import pytest
from piko.science import signal
from scipy import signal as reference


def check(actual, expected, atol=2e-12):
    numpy.testing.assert_allclose(
        actual.tolist(), expected, rtol=3e-11, atol=atol
    )


@pytest.mark.parametrize("order", [0, 1, 2, 3, 6, 9])
@pytest.mark.parametrize(
    "analog,pairing",
    [(True, None), (False, None), (False, "keep_odd"), (False, "minimal")],
)
@pytest.mark.parametrize(
    "kind,w",
    [
        ("low", 0.21),
        ("high", 0.7),
        ("band", [0.11, 0.61]),
        ("stop", [0.07, 0.33]),
    ],
)
def test_sections(order, analog, pairing, kind, w):
    for func, args in [
        (reference.butter, ()),
        (reference.cheby1, (2,)),
        (reference.cheby2, (37,)),
    ]:
        z, p, k = func(order, *args, w, kind, analog=analog, output="zpk")
        a = signal.zpk2sos(z, p, k, pairing, analog=analog)
        if (
            analog
            and order == 9
            and kind == "band"
            and func is reference.cheby2
        ):
            # SciPy 1.18 fails to pair a lone real zero in this case.
            expected_tf = reference.zpk2tf(z, p, k)
        else:
            b = reference.zpk2sos(z, p, k, pairing, analog=analog)
            check(a, b)
            expected_tf = reference.sos2tf(b)
        for actual, expected in zip(
            signal.zpk2tf(z, p, k), reference.zpk2tf(z, p, k), strict=True
        ):
            check(actual, expected, atol=1e-10)
        for actual, expected in zip(
            signal.sos2tf(a), expected_tf, strict=True
        ):
            check(actual, expected, atol=1e-10)


@pytest.mark.parametrize("order", [1, 2, 3, 4, 5, 8, 11])
def test_digital_roundtrip(order):
    for kind, w in [
        ("low", 0.2),
        ("band", [0.13, 0.77]),
        ("stop", [0.3, 0.7]),
    ]:
        sos = reference.cheby2(order, 30, w, kind, output="sos")
        z, p, k = signal.sos2zpk(sos)
        assert z.shape == p.shape == (2 * len(sos),)
        _, expected = reference.freqz_sos(sos)
        _, actual = signal.freqz_zpk(z, p, k)
        check(actual, expected)
        _, actual = signal.freqz_sos(signal.zpk2sos(z, p, k))
        check(actual, expected)


def test_complex_coefficients_and_incomplete_rows():
    for z, p in [([1j], [2j, 0]), ([1], []), ([], [])]:
        for actual, expected in zip(
            signal.zpk2tf(z, p, 2), reference.zpk2tf(z, p, 2), strict=True
        ):
            check(actual, expected)
    z, p, k = signal.sos2zpk([[0, 1, -2, 0, 2, 4], [0, 0, 4, 1, 0, 0]])
    assert (
        z.tolist() == [2, 0, 0, 0] and p.tolist() == [-2, 0, 0, 0] and k == 2
    )
    for args in [
        ([1j], [1], 1),
        ([1, 2], [1], 1, "minimal"),
        ([], [2], 1j),
        ([], [], 1, "bad"),
    ]:
        with pytest.raises(ValueError):
            signal.zpk2sos(*args)
    with pytest.raises(ValueError):
        signal.zpk2sos([], [-1], 1, "nearest", analog=True)
    for row in [[[1]], [[1, 2, 3, 0, 0, 0]]]:
        with pytest.raises(ValueError):
            signal.sos2zpk(row)
