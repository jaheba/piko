"""Chebyshev I and II design and shared frequency substitutions."""

import numpy
import pytest
from piko.science import signal
from scipy import signal as reference


def check(values, ref):
    for v, r in zip(values, ref, strict=True):
        if isinstance(r, numpy.ndarray):
            assert v.shape == r.shape
            v = v.tolist()
        numpy.testing.assert_allclose(v, r, rtol=3e-10, atol=2e-11)


@pytest.mark.parametrize("order", [0, 1, 2, 3, 6, 9])
@pytest.mark.parametrize("family,arg", [("cheby1", 0.5), ("cheby2", 42)])
@pytest.mark.parametrize(
    "kind,w",
    [
        ("low", 0.31),
        ("high", 0.7),
        ("band", [0.11, 0.61]),
        ("stop", [0.07, 0.33]),
    ],
)
@pytest.mark.parametrize("analog", [True, False])
def test_design(order, family, arg, kind, w, analog):
    prototype = "cheb1ap" if family == "cheby1" else "cheb2ap"
    check(
        getattr(signal, prototype)(order, arg),
        getattr(reference, prototype)(order, arg),
    )
    for output in ["ba", "zpk", "sos"]:
        if (
            analog
            and family == "cheby2"
            and kind == "band"
            and order % 2
            and output == "sos"
        ):
            # Use direct expansion because SciPy's pairing fails here.
            actual = signal.sos2tf(
                signal.cheby2(order, arg, w, kind, True, "sos")
            )
            check(actual, reference.cheby2(order, arg, w, kind, True))
            continue
        args = order, arg, w, kind, analog, output
        actual = getattr(signal, family)(*args)
        expected = getattr(reference, family)(*args)
        if output == "sos":
            check((actual,), (expected,))
        elif output == "zpk":
            for v, r in zip(actual[:2], expected[:2], strict=True):
                values = list(v.tolist())
                for root in r:
                    match = min(values, key=lambda x: abs(x - root))
                    assert match == pytest.approx(root, abs=3e-13, rel=1e-12)
                    values.remove(match)
                assert not values
            assert actual[2] == pytest.approx(
                expected[2], abs=1e-20, rel=2e-12
            )
        else:
            check(actual, expected)


@pytest.mark.parametrize("family", ["butter", "cheby1", "cheby2"])
def test_response(family):
    options = {"rp": 1, "rs": 40, "ftype": family, "output": "sos", "fs": 1000}
    actual = signal.iirfilter(7, [40, 200], **options)
    expected = reference.iirfilter(7, [40, 200], **options)
    check(signal.freqz_sos(actual), reference.freqz_sos(expected))


def test_extreme_bandstop():
    # The smaller analog root is lost by direct quadratic subtraction.
    sos = signal.cheby2(1, 111.7, [0.04692, 0.97619], "stop", output="sos")
    _, h = signal.freqz_sos(sos, worN=[0, numpy.pi])
    numpy.testing.assert_allclose(numpy.abs(h.tolist()), 1, atol=1e-9, rtol=0)


def test_design_validation():
    for kwargs in [
        {"ftype": "cheby1"},
        {"ftype": "cheby2"},
        {"rp": -1},
        {"rs": -1},
        {"ftype": "bad"},
    ]:
        with pytest.raises(ValueError):
            signal.iirfilter(4, [0.2, 0.3], **kwargs)
    for func in [signal.cheb1ap, signal.cheb2ap]:
        with pytest.raises(NotImplementedError):
            func(1, 1, xp=numpy)
