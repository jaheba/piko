"""State, shape and boundary behavior of digital filters."""

import numpy
import pytest
from piko.science import signal
from scipy import signal as reference

from piko import np


def check(actual, expected):
    assert isinstance(actual, np.ndarray)
    assert actual.shape == expected.shape
    assert str(actual.dtype) == str(expected.dtype)
    tol = 2e-5 if expected.dtype.char in "fF" else 2e-12
    numpy.testing.assert_allclose(
        actual.tolist(), expected, atol=tol, rtol=tol
    )


@pytest.mark.parametrize("axis", [0, 1, -1])
@pytest.mark.parametrize(
    "dtype", ["float32", "float64", "complex64", "complex128"]
)
@pytest.mark.parametrize("cascade", [False, True])
def test_stateful(axis, dtype, cascade):
    rng = numpy.random.default_rng(42)
    x = rng.normal(size=(5, 7, 9)).astype(dtype)
    if x.dtype.kind == "c":
        x.imag = rng.normal(size=x.shape)
    shape = list(x.shape)
    if cascade:
        args = (reference.butter(5, 0.4, output="sos").astype(dtype),)
        shape[axis] = 2
        shape.insert(0, len(args[0]))
        name = "sosfilt"
    else:
        args = tuple(v.astype(dtype) for v in reference.butter(3, 0.45))
        shape[axis] = 3
        name = "lfilter"
    zi = rng.normal(size=shape).astype(dtype)
    source = np.asarray(x)[:, ::-1, :]
    state = np.asarray(zi)
    expected, final = getattr(reference, name)(*args, x[:, ::-1, :], axis, zi)
    f = getattr(signal, name)
    first, second = [slice(None)] * 3, [slice(None)] * 3
    first[axis], second[axis] = slice(None, 3), slice(3, None)
    left, middle = f(*args, source[tuple(first)], axis, state)
    right, end = f(*args, source[tuple(second)], axis, middle)
    check(left, expected[tuple(first)])
    check(right, expected[tuple(second)])
    check(end, final)
    check(state, zi)
    check(source, x[:, ::-1, :])


@pytest.mark.parametrize(
    ("b", "a"),
    [
        ([1.0], [2.0]),
        ([1.0, 0.4], 1),
        ([1.0, -0.8, 0.2], [1, 0.25]),
        ([1.0 + 2j, 3, 4], [2, 0.1j, -0.5, 0.25]),
        ([0.1] * 9, [1]),
        ([0.5], [1, -0.5]),
    ],
)
def test_linear(b, a):
    x = numpy.arange(36).reshape(3, 12)
    initial = signal.lfilter_zi(b, a)
    expected = reference.lfilter_zi(b, a)
    check(initial, expected)
    check(signal.lfilter(b, a, x), reference.lfilter(b, a, x))
    y, z = signal.lfilter(b, a, x, zi=initial.reshape(1, -1))
    out, final = reference.lfilter(b, a, x, zi=expected[None, :])
    check(y, out)
    check(z, final)


@pytest.mark.parametrize("padtype", ["odd", "even", "constant", None])
@pytest.mark.parametrize("padlen", [0, 1, 7, None])
@pytest.mark.parametrize("order", [1, 2, 5])
def test_padding(order, padtype, padlen):
    x = numpy.random.default_rng(order).normal(size=(41, 3))
    sos = reference.butter(order, 0.36, output="sos")
    b, a = reference.butter(order, 0.36)
    kwargs = {"axis": 0, "padtype": padtype, "padlen": padlen}
    check(signal.sosfilt_zi(sos), reference.sosfilt_zi(sos))
    check(signal.sosfilt(sos, x, axis=0), reference.sosfilt(sos, x, axis=0))
    check(
        signal.sosfiltfilt(sos, x, **kwargs),
        reference.sosfiltfilt(sos, x, **kwargs),
    )
    check(
        signal.filtfilt(b, a, x, **kwargs),
        reference.filtfilt(b, a, x, **kwargs),
    )


@pytest.mark.parametrize("n,m", [(3, 17), (90, 13), (2048, 1024)])
@pytest.mark.parametrize("complex_input", [False, True])
def test_long_fir(n, m, complex_input):
    rng = numpy.random.default_rng(42)
    x = rng.normal(size=n)
    if complex_input:
        x = x + 1j * rng.normal(size=n)
    b = rng.normal(size=m)
    state = rng.normal(size=m - 1)
    y, z = signal.lfilter(b, 1, x, zi=state)
    out, final = reference.lfilter(b, 1, x, zi=state)
    check(y, out)
    check(z, final)


def test_invalid_filters():
    x = [1.0, 2.0, 3.0]
    sos = [[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]]
    for b, a in (([1], [0.0, 1]), ([], 1), (1, []), ([[1.0]], 1)):
        with pytest.raises(ValueError):
            signal.lfilter(b, a, x)
    with pytest.raises(ValueError):
        signal.lfilter_zi([1.0], [1, -1])
    with pytest.raises(ValueError):
        signal.lfilter([1.0, 2.0, 3.0], 1, [x], zi=[0.0, 0.0])
    with pytest.raises(ValueError):
        signal.lfilter([1.0, 2.0, 3.0], 1, [x], zi=[[0.0]])
    with pytest.raises(ValueError):
        signal.sosfilt(sos, x, zi=[0.0, 0.0])
    with pytest.raises(ValueError):
        signal.sosfilt([[0.0] * 6], x)
    with pytest.raises(ValueError):
        signal.sosfilt([1.0, 1.0], x)
    with pytest.raises(ValueError):
        signal.filtfilt(x, 1, x)
    with pytest.raises(ValueError):
        signal.sosfiltfilt(sos, x, padtype="wrap")
    with pytest.raises(NotImplementedError):
        signal.filtfilt(x, 1, x, method="gust")
    with pytest.raises(NotImplementedError):
        signal.lfilter([1], 1, [1, 2])
