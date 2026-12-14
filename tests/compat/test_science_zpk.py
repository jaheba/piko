"""Root-domain transformations of analog filters."""

import numpy
import pytest
from piko.science import signal
from scipy import signal as reference


def check(actual, expected):
    for values, ref in zip(actual[:2], expected[:2], strict=True):
        assert values.shape == ref.shape
        remaining = list(ref)
        for value in values.tolist():
            target = min(remaining, key=lambda r: abs(value - r))
            assert value == pytest.approx(target, abs=1e-13, rel=1e-13)
            remaining.remove(target)
    assert actual[2] == pytest.approx(expected[2], abs=1e-20, rel=2e-13)


@pytest.mark.parametrize(
    "name,args",
    [
        ("lp2lp_zpk", (4,)),
        ("lp2hp_zpk", (2,)),
        ("lp2bp_zpk", (3, 4)),
        ("lp2bs_zpk", (2, 5)),
        ("bilinear_zpk", (20,)),
    ],
)
@pytest.mark.parametrize("n", [0, 1, 2, 3, 6, 9])
def test_root_maps(name, args, n):
    for source in [
        reference.cheb2ap(n, 40),
        reference.buttap(n),
        reference.cheb1ap(n, 0.5),
    ]:
        check(
            getattr(signal, name)(*source, *args),
            getattr(reference, name)(*source, *args),
        )


def test_root_validation():
    for call in [
        lambda: signal.bilinear_zpk([0], [], 1, 2),
        lambda: signal.lp2lp_zpk([], [-1], 1, -1),
        lambda: signal.lp2hp_zpk([0], [-1], 1, 2),
        lambda: signal.lp2bs_zpk([], [-1], 1, 2, 0),
        lambda: signal.bilinear_zpk([], [[1]], 1, 2),
        lambda: signal.bilinear_zpk([], [numpy.inf], 1, 2),
        lambda: signal.bilinear_zpk([], [2], 1, 1),
    ]:
        with pytest.raises(ValueError):
            call()


def test_gain_without_overflow():
    z, p, k = signal.bilinear_zpk([-1000.0] * 150, [-1000.0] * 150, 2, 1.0)
    assert k == pytest.approx(2)
    assert z.tolist() == p.tolist()
