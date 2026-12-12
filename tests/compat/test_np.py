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


@pytest.mark.parametrize("name", _DTYPES)
def test_scalar_types(name):
    dtype = np.dtype(name)
    reference = numpy.dtype(name)
    assert dtype == name
    assert dtype == dtype.type
    assert dtype.name == reference.name
    assert dtype.kind == reference.kind
    assert dtype.itemsize == reference.itemsize
    assert np.dtype(reference) == np.dtype(reference.type) == dtype
    for family in (
        "integer",
        "signedinteger",
        "unsignedinteger",
        "floating",
        "number",
    ):
        assert np.issubdtype(dtype, getattr(np, family)) == numpy.issubdtype(
            reference, getattr(numpy, family)
        )

    value = dtype.type(1.375)
    assert value == reference.type(1.375)
    assert_array(np.full(2, value), numpy.full(2, reference.type(1.375)))


def test_typed_reductions():
    def forecast(m):
        a = m.array([1, 2, 4], dtype=m.float32)
        return m.full((2, 3), a.mean())

    assert_array(forecast(np), forecast(numpy))
    with numpy.errstate(divide="ignore", invalid="ignore"):
        for x in (0, 1, -1):
            assert_array(np.float32(x) / 0, numpy.float32(x) / 0)
            assert_array(x / np.float32(0), x / numpy.float32(0))


@pytest.mark.parametrize(
    "operation",
    [
        lambda m, a: m.append(a, a, axis=1),
        lambda m, a: m.r_[0, a.ravel().astype(float), 1:4],
        lambda m, a: m.expand_dims(a, -2),
        lambda m, a: m.tile(a, (2, 1, 3)),
        lambda m, a: m.tile(a, (0, 2)),
        lambda m, a: m.pad(a, ((0, 1), (2, 0)), constant_values=-2),
        lambda m, a: m.repeat(a, [2, 0, 1], axis=0),
        lambda m, a: m.ones_like(a, dtype=m.float32),
        lambda m, a: m.zeros_like(a),
        lambda m, a: m.diff(a, axis=0, n=2, prepend=0),
        lambda m, a: m.diff(a > 1),
        lambda m, a: m.cumsum(a, axis=0),
        lambda m, a: m.cumsum(a, dtype=m.float32),
        lambda m, a: m.maximum.accumulate(a, axis=-1),
        lambda m, a: m.maximum(a, [2, 0]),
        lambda m, a: m.minimum(a, [2, 0]),
        lambda m, a: a[::-1, m.array([True, False])],
        lambda m, a: a[..., [1, 0, 1]],
        lambda m, a: m.square(a),
        lambda m, a: m.mod(a, 3),
        lambda m, a: m.log10(m.abs(a) + 1),
        lambda m, a: m.interp(a, [-1, 1, 4], [2, 3, 7]),
        lambda m, a: m.flatnonzero(a),
        lambda m, a: m.argwhere(a),
        lambda m, a: a[m.where(a > 0)],
        lambda m, a: a[[[1], [2]], [1, 0]],
        lambda m, a: m.take(a, [[-1], [0]], axis=-1),
        lambda m, a: m.trim_zeros(a.ravel()),
        lambda m, a: m.searchsorted([0, 2, 2, 4, m.nan], a, side="right"),
        lambda m, a: m.searchsorted([0, 2, m.nan], [1, m.inf, m.nan]),
        lambda m, a: m.all(a, axis=0),
        lambda m, a: m.any(a, axis=-1, keepdims=True),
        lambda m, a: m.sum(a, axis=(1, 0), keepdims=True),
        lambda m, a: m.mean(a, axis=(), dtype=m.float32),
    ],
)
def test_timeseries_operations(operation):
    def run(m):
        a = m.array([[0, 4, -1], [2, 1, 0]], dtype=m.int16)
        return operation(m, a.T)

    assert_array(run(np), run(numpy))


@pytest.mark.parametrize("op", ["nan_to_num", "nanmin", "nanmax", "nanmedian"])
def test_missing_values(op):
    def run(m):
        a = m.array([[m.nan, 3.0], [1.0, 2.0]], dtype=m.float32)
        if op == "nan_to_num":
            a[1] = [m.inf, -m.inf]
            return m.nan_to_num(a)
        return getattr(m, op)(a, axis=0)

    assert_array(run(np), run(numpy))


@pytest.mark.parametrize(
    "op",
    [
        lambda m, a: a.mean(axis=1),
        lambda m, a: m.ma.sum(a, axis=0, keepdims=True),
        lambda m, a: a.max(axis=1),
        lambda m, a: m.ma.count(a, axis=0),
        lambda m, a: m.ma.count_masked(a, axis=1),
        lambda m, a: a.compressed(),
        lambda m, a: a.filled(-1),
        lambda m, a: m.sqrt(a - 2),
        lambda m, a: (a + 1) * m.ma.array([1, 2, 3], mask=[0, 1, 0]),
        lambda m, a: a / [1, 0, 2],
    ],
)
def test_masked_arrays(op):
    def run(m):
        a = m.ma.masked_invalid(
            [[1.0, m.nan, 3.0], [m.nan, m.inf, -m.inf], [4.0, 5.0, 6.0]]
        )
        return op(m, a)

    with numpy.errstate(invalid="ignore"):
        actual, expected = run(np), run(numpy)
    assert_array(np.ma.getmaskarray(actual), numpy.ma.getmaskarray(expected))
    if numpy.ma.isMaskedArray(expected):
        assert_array(actual.filled(0), expected.filled(0))
    else:
        assert_array(actual, expected)


def test_external_inputs():
    a = numpy.ma.array([2, 4, 8], mask=[True, False, False], dtype=numpy.int16)
    assert np.ma.array(a).tolist() == [None, 4, 8]
    assert np.mean(a) == 6
    assert_array(np.asarray(a)[a.mask], a.data[a.mask])
    assert_array(
        np.asarray(a).astype(numpy.float32), a.data.astype(numpy.float32)
    )


@pytest.mark.parametrize("op", ["mean", "std", "var"])
def test_masked_float32_width(op):
    def run(m):
        a = m.ma.array(
            [[1, 3], [2, 4]], mask=[[0, 1], [0, 0]], dtype=m.float32
        )
        return getattr(a, op)(axis=0).filled(0)

    assert_array(run(np), run(numpy))


@pytest.mark.parametrize("axis", [0, 1, -1, (0, 1)])
def test_strided_masked_groups(axis):
    def run(m):
        data = m.arange(120).reshape(5, 6, 4)
        masked = m.ma.array(data, mask=data % 3 == 0)
        view = masked[::-1, 1::2, ::2].transpose(2, 0, 1)
        return view.sum(axis=axis).filled(-1), view.count(
            axis=axis, keepdims=True
        )

    for actual, expected in zip(run(np), run(numpy)):
        assert_array(actual, expected)


def test_numeric_vector_storage():
    for values in (
        [],
        [1.0, 2.0, np.float64(3)],
        [np.float32(0.1), np.float32(2)],
        [1.0, True, 2],
    ):
        reference = [
            numpy.dtype(value.dtype.name).type(value)
            if isinstance(value, np.number)
            else value
            for value in values
        ]
        assert_array(np.asarray(values), numpy.asarray(reference))
    for start in [-(1 << 63) - 2, (1 << 63) - 2]:
        expected = [
            (i + (1 << 63)) % (1 << 64) - (1 << 63)
            for i in range(start, start + 4)
        ]
        assert np.arange(start, start + 4).tolist() == expected


@pytest.mark.parametrize(
    "num, endpoint", [(0, True), (1, True), (1, False), (4, True)]
)
@pytest.mark.parametrize("dtype", ["int8", "float32", "complex64"])
def test_linspace_broadcast(num, endpoint, dtype):
    def run(m):
        start = m.array([[-120], [100]], dtype=dtype)
        stop = m.array([120, 100, -100], dtype=dtype)
        return m.linspace(start, stop, num, endpoint, retstep=True, axis=-1)

    for actual, expected in zip(run(np), run(numpy), strict=True):
        assert_array(actual, expected)


@pytest.mark.parametrize("period", [None, 360, -360])
def test_interp_complex(period):
    def run(m):
        x = m.array([[-10, 0, 10], [45, 70, 360]])
        return m.interp(
            x,
            [0, 20, 45],
            [1 + 2j, 3j, 2 - 2j],
            left=-1j,
            right=7,
            period=period,
        )

    assert_array(run(np), run(numpy))


@pytest.mark.parametrize("axis", [None, 0, -1, (0, 2)])
@pytest.mark.parametrize("trim", ["f", "B", "fb"])
def test_trim_strided_axes(axis, trim):
    def run(m):
        a = m.zeros((4, 5, 6))
        a[1, 2, 3] = 1
        a[2, 1, 3] = -1
        return m.trim_zeros(a.T[::-1], trim, axis=axis)

    assert_array(run(np), run(numpy))


@pytest.mark.parametrize(
    "op",
    [
        lambda m, a: m.diff(a, axis=0, prepend=2, append=a[:1]),
        lambda m, a: m.diff(a, n=2, axis=-1, append=0),
        lambda m, a: m.pad(a, ((1,), (2,)), constant_values=((-1, 2), (3, 4))),
        lambda m, a: m.expand_dims(a, (0, -1)),
        lambda m, a: m.hstack([a, a], dtype="float32", casting="safe"),
        lambda m, a: m.vstack([a, a], dtype="uint8", casting="unsafe"),
        lambda m, a: m.median(a, axis=(0, 1), keepdims=True),
    ],
)
def test_strided_array_operations(op):
    def run(m):
        return op(m, m.arange(-3, 3, dtype="int16").reshape(2, 3)[:, ::-1])

    assert_array(run(np), run(numpy))


@pytest.mark.parametrize(
    "op",
    [
        lambda m, a: m.sqrt(a),
        lambda m, a: a + 1j,
        lambda m, a: m.abs(a),
        lambda m, a: m.isfinite(a),
        lambda m, a: m.var(a, axis=0),
        lambda m, a: m.std(a, axis=1),
        lambda m, a: m.linalg.norm(a, axis=0),
        lambda m, a: m.cumsum(a, axis=1),
        lambda m, a: m.median(a, axis=0),
        lambda m, a: m.max(a, axis=0),
        lambda m, a: m.minimum.accumulate(a),
        lambda m, a: m.sort(a),
    ],
)
def test_complex_arrays(op):
    def run(m):
        a = m.array([[3 + 4j, -1j], [3 - 1j, -2 + 2j]], dtype=m.complex64)
        return op(m, a)

    assert_array(run(np), run(numpy))


def test_nan_to_num_components():
    def run(m):
        a = m.array(
            [complex(m.nan, m.inf), complex(-m.inf, m.nan)], dtype=m.complex64
        )
        return m.nan_to_num(a, nan=[-1, 2], posinf=m.nan, neginf=m.inf)

    assert_array(run(np), run(numpy))


def test_fortran_eye():
    a = np.eye(4, 3, k=-1, order="F")
    assert a.flags.f_contiguous and not a.flags.c_contiguous
    assert a.T.flags.c_contiguous and not a.T.flags.f_contiguous
    assert numpy.asarray(a).flags.f_contiguous
    assert_array(a, numpy.eye(4, 3, k=-1, order="F"))


@pytest.mark.parametrize("unit", ["D", "h", "m", "s", "ms", "us"])
def test_temporal_differences_and_medians(unit):
    def run(m):
        dates = m.array([0, 2, 7, 10], dtype=f"datetime64[{unit}]")
        deltas = m.diff(dates)
        values = m.array(
            [[-2, -1], [4, 7], [1, 2]], dtype=f"timedelta64[{unit}]"
        )
        values[2, 0] = "NaT"
        return (
            deltas,
            m.diff(dates, n=2),
            m.median(values, axis=1),
            m.isnat(values),
            m.median(values),
        )

    for actual, expected in zip(run(np), run(numpy), strict=True):
        assert actual.dtype == expected.dtype.name
        numpy.testing.assert_array_equal(numpy.asarray(actual), expected)


@pytest.mark.parametrize("dtype", ["S3", "U3"])
def test_fixed_width_strings(dtype):
    def run(m):
        a = m.array(["hello", "a"], dtype=dtype)
        b = m.array(["longer", "world"], dtype=dtype[0] + "6")
        return m.where([True, False], a, b), m.eye(2, dtype=dtype)

    for actual, expected in zip(run(np), run(numpy), strict=True):
        assert numpy.asarray(actual).dtype == expected.dtype
        numpy.testing.assert_array_equal(numpy.asarray(actual), expected)


def test_object_cells_survive_conversion():
    cell = [1, 2]
    a = np.empty(1, dtype=object)
    a[0] = cell
    external = numpy.asarray(a)
    assert external.shape == (1,)
    assert external[0] is cell
    assert np.asarray(external)[0] is cell


def test_expand_external_view():
    values = numpy.ma.array([1, 2], mask=[True, False])
    expanded = np.expand_dims(values, axis=(0, -1))
    expanded[0, 1, 0] = 4
    assert values.tolist() == [None, 4]
    assert expanded.mask.tolist() == [[[True], [False]]]
