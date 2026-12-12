"""Compare the supported array operations with NumPy on CPython."""

import operator

import numpy
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from piko import np


def assert_array(actual, expected):
    if isinstance(expected, numpy.ndarray):
        assert isinstance(actual, np.ndarray)
        assert actual.shape == expected.shape
        assert actual.dtype == expected.dtype.name
        actual = numpy.asarray(actual.tolist()).reshape(actual.shape)
    numpy.testing.assert_allclose(actual, expected, rtol=1e-6, equal_nan=True)


_DTYPES = (
    "bool",
    "int8",
    "int16",
    "int32",
    "int64",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "float16",
    "float32",
    "float64",
)


@pytest.mark.parametrize(
    "op",
    [
        operator.add,
        operator.sub,
        operator.mul,
        operator.truediv,
        operator.floordiv,
        operator.mod,
        operator.pow,
        operator.and_,
        operator.or_,
        operator.ne,
    ],
)
def test_mixed_width_operations(op):
    for left in _DTYPES:
        for right in _DTYPES:
            a = np.array([1, 2], dtype=left)
            b = np.array([2, 1], dtype=right)
            try:
                expected = op(
                    numpy.array([1, 2], dtype=left),
                    numpy.array([2, 1], dtype=right),
                )
            except TypeError:
                with pytest.raises(TypeError):
                    op(a, b)
            else:
                assert_array(op(a, b), expected)


@pytest.mark.parametrize("dtype", _DTYPES)
def test_widths_and_casts(dtype):
    a = np.array([0, 1, 2], dtype=dtype)
    b = numpy.array([0, 1, 2], dtype=dtype)
    assert_array(a, b)
    assert_array(a.astype(np.float32), b.astype(numpy.float32))
    assert_array(a + a, b + b)
    assert_array(np.sqrt(a), numpy.sqrt(b))
    assert_array(a.sum(keepdims=True), b.sum(keepdims=True))


@pytest.mark.parametrize(
    "case",
    [
        lambda m: m.arange(1.0, -0.5, -0.25),
        lambda m: m.linspace(-2, 1, 6, dtype=m.int16),
        lambda m: m.linspace(1, 5, 0),
        lambda m: m.linspace(2, 5, 4, endpoint=False),
        lambda m: m.eye(3, 5, k=1),
        lambda m: m.full((2, 0, 4), 3),
        lambda m: m.array(3.5),
        lambda m: m.array([[], []]),
        lambda m: m.array([[True, 1], [1.5, 3]]),
        lambda m: m.arange(24).reshape(2, 3, 4)[1, ..., ::-2],
        lambda m: (
            m.arange(24).reshape(2, 3, 4).transpose(2, 0, 1).reshape(3, -1)
        ),
        lambda m: m.arange(8).reshape(2, 4)[..., None].squeeze(2),
        lambda m: m.arange(8).reshape(2, 4)[[1, 0, 1]],
        lambda m: m.arange(8).reshape(2, 4)[[True, False]],
        lambda m: m.arange(8).reshape(2, 4).T.ravel(),
        lambda m: m.array([127, -128], dtype=m.int8) + 1,
        lambda m: m.array([255, 0], dtype=m.uint8) ** 2,
        lambda m: m.array([0, 3], dtype=m.uint64) + m.array([-1, 2]),
        lambda m: m.arange(6).reshape(2, 3) @ m.arange(3),
        lambda m: m.arange(3) @ m.arange(6).reshape(3, 2),
        lambda m: m.eye(2) @ m.ones((2, 0)),
        lambda m: m.dot(m.arange(3), m.arange(3)),
        lambda m: m.linalg.norm(m.arange(6).reshape(2, 3), axis=1),
        lambda m: m.sqrt(m.array([-1.0, 0, 4])),
        lambda m: m.log(m.array([-1.0, 0, 1])),
        lambda m: m.exp(m.array([0.0, 1, 1000])),
        lambda m: (
            m.sin(m.linspace(0, 1, 4)) ** 2 + m.cos(m.linspace(0, 1, 4)) ** 2
        ),
        lambda m: m.array([0.0, 1.0, -2.0]) / m.array([0.0, -0.0, 0.0]),
        lambda m: m.isnan(m.array([0.0, m.nan, m.inf])),
        lambda m: m.isfinite(m.array([0.0, m.nan, m.inf])),
        lambda m: m.where(m.eye(3) > 0, m.arange(3), -1),
        lambda m: m.round(m.clip(m.linspace(-2, 2, 7), -1.0, 1.0), 2),
        lambda m: m.unique(m.array([m.nan, 3, 1, m.nan])),
        lambda m: m.concatenate([m.eye(2), m.ones((2, 1))], axis=-1),
        lambda m: m.stack([m.eye(2), m.ones((2, 2))], axis=1),
        lambda m: m.vstack([m.arange(3), m.arange(3)]),
        lambda m: m.hstack([m.arange(3), m.arange(3)]),
    ],
)
def test_arrays(case):
    with numpy.errstate(all="ignore"):
        assert_array(case(np), case(numpy))


@pytest.mark.parametrize("axis", [None, 0, 1, -1])
@pytest.mark.parametrize(
    "op",
    [
        "sum",
        "mean",
        "std",
        "var",
        "min",
        "max",
        "argmax",
        "argmin",
        "nanmean",
        "nansum",
        "median",
        "sort",
        "argsort",
    ],
)
def test_reductions_and_ordering(op, axis):
    def compute(m):
        a = m.array([[9, 2, 4], [3, m.nan, 5]]).T[::-1]
        return getattr(m, op)(a, axis=axis)

    assert_array(compute(np), compute(numpy))


def test_views_and_overlap():
    def compute(m):
        a = m.arange(12).reshape(3, 4)
        a[:, 1:] = a[:, :-1]
        a.T[1::2] += 10
        a[::-1, 0] = m.arange(3)
        mask = (a > 5) & (a != 12)
        selected = a[mask]
        a[mask] = -1
        return a, selected

    for actual, expected in zip(compute(np), compute(numpy), strict=True):
        assert_array(actual, expected)


@settings(max_examples=50)
@given(st.lists(st.integers(0, 4), min_size=1, max_size=4), st.data())
def test_broadcasting_on_strided_views(shape, data):
    other = tuple(data.draw(st.sampled_from([1, n])) for n in shape)

    def compute(m):
        a = m.arange(numpy.prod(shape).item()).reshape(shape)[::-1]
        b = m.ones(other, dtype=m.int32)
        return a + 3 * b, 5 - a, a != b, a.sum(axis=-1, keepdims=True)

    for actual, expected in zip(compute(np), compute(numpy), strict=True):
        assert_array(actual, expected)


def test_numpy_inputs(pk):
    data = numpy.arange(6, dtype=numpy.int16).reshape(2, 3)
    frame = pk.from_numpy(data, schema=["a", "b", "c"])
    assert frame.dtypes == [pk.Int16] * 3
    assert frame.rows() == [(0, 1, 2), (3, 4, 5)]
    assert frame.to_numpy().tolist() == data.tolist()
    assert pk.DataFrame({"n": data[:, 1]}).dtypes == [pk.Int16]
    assert pk.Series(data[0]).to_numpy().tolist() == [0, 1, 2]


def test_numpy_array_protocol():
    for a in (
        np.zeros((2, 0, 3), dtype=np.int16),
        np.array(1.0),
        np.arange(6, dtype=np.float32).reshape(2, 3).T,
    ):
        b = numpy.asarray(a)
        assert_array(a, b)
    b[0, 0] = 100
    assert a[0, 0] == 0
    with pytest.raises(ValueError):
        numpy.asarray(a, copy=False)


@pytest.mark.parametrize("module", [np, numpy])
def test_dataframe_array_operations(piko, module):
    a = module.arange(4, dtype=module.int16)
    frame = piko.DataFrame({"n": a})
    mask = a > 1
    assert frame.filter(mask).rows() == [(2,), (3,)]
    assert frame["n"].filter(mask).to_list() == [2, 3]
    assert frame.select(double=a * 2).rows() == [(0,), (2,), (4,), (6,)]
    result = frame.with_columns(double=a)
    a[2] = 10
    assert result.row(2) == (2, 2)
    with pytest.raises(TypeError):
        frame.filter(a)
