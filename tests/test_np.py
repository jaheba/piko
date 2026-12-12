"""Array ownership, validation, and interchange with Piko."""

import math
import sys
from pathlib import Path

import pytest

from piko import np


def test_core_without_np(piko, monkeypatch):
    # Limit discovery to the core source tree even in an editable workspace.
    monkeypatch.setattr(piko, "__path__", [str(Path(piko.__file__).parent)])
    monkeypatch.delattr(piko, "np")
    monkeypatch.delitem(sys.modules, "piko.np")

    frame = piko.DataFrame({"n": [1, 2]})
    assert frame.rows() == [(1,), (2,)]
    assert "np" not in piko.__all__
    with pytest.raises(ImportError, match="piko-np"):
        from piko import np as arrays  # noqa: F401

    for convert in (
        frame.to_numpy,
        frame["n"].to_numpy,
        lambda: piko.from_numpy([1, 2]),
    ):
        with pytest.raises(ImportError, match="piko-np"):
            convert()


def test_series_calculation(piko):
    assert piko.np is np
    frame = piko.DataFrame({"x": [1.0, 4.0, 9.0]})
    x = frame["x"].to_numpy()
    y = np.sqrt(x) * 2 + 1
    result = frame.with_columns(y=piko.Series(y))
    assert result.rows() == [(1.0, 3.0), (4.0, 5.0), (9.0, 7.0)]
    assert y.mean() == 5
    assert y[y > 3].tolist() == [5.0, 7.0]
    x[0] = y[0] = -1
    assert result.row(0) == (1.0, 3.0)


def test_frame_conversion(piko):
    a = np.arange(6, dtype=np.int16).reshape(2, 3)
    frame = piko.from_numpy(a, schema=["a", "b", "c"])
    assert frame.dtypes == [piko.Int16] * 3
    assert np.asarray(frame).tolist() == a.tolist()
    assert piko.DataFrame(a, orient="col").rows() == [(0, 3), (1, 4), (2, 5)]
    assert piko.DataFrame({"i": a[1]}).schema == {"i": piko.Int16}
    assert piko.Series("a", a[0], dtype=piko.Float32).dtype == piko.Float32
    assert piko.from_numpy(a[:, 1]).rows() == [(1,), (4,)]
    a[0, 0] = 50
    assert frame["a"].to_list() == [0, 3]
    assert frame.to_numpy(dtype=np.float32).dtype == "float32"


def test_nulls_and_empty_axes(piko):
    frame = piko.DataFrame({"a": [1, None], "b": [True, False]})
    values = frame.to_numpy()
    assert values.dtype == np.float64
    assert np.isnan(values).tolist() == [[False, False], [True, False]]
    assert np.nanmean(values, axis=0).tolist() == [1.0, 0.5]
    assert math.isnan(piko.Series(values[:, 0]).item(1))
    with pytest.raises(ValueError):
        frame.to_numpy(dtype=int)
    with pytest.raises(TypeError):
        piko.Series(["text"]).to_numpy()
    for shape in ((0, 3), (3, 0), (0, 0)):
        assert piko.from_numpy(np.zeros(shape)).to_numpy().shape == shape
    assert piko.Series(np.zeros(0, dtype=np.uint8)).dtype == piko.UInt8


def test_array_ownership():
    a = np.arange(6).reshape(2, 3)
    assert np.asarray(a) is a
    assert len(a) == 2 and a.size == 6 and a.ndim == 2
    b = np.array(a)
    c = a.flatten()
    d = a.ravel()
    d[1] = 8
    assert a[0, 1] == 8
    assert b[0, 1] == c[1] == 1
    assert np.array(2).item() == 2
    assert np.array([True])
    assert np.percentile(a, 50) == 3.5
    assert np.array([1.0, 2.0, 3.0]).std(ddof=1) == 1.0


def test_invalid_arrays(piko):
    with pytest.raises(ValueError):
        np.array([[1], [2, 3]])
    with pytest.raises(TypeError):
        np.array(["a"])
    with pytest.raises(OverflowError):
        np.array([256], dtype=np.uint8)
    with pytest.raises(ValueError):
        np.zeros((2, 3)) + np.ones(2)
    with pytest.raises(ValueError):
        np.arange(4).reshape(-1, -1)
    with pytest.raises(ValueError):
        np.arange(4).reshape(3, 2)
    with pytest.raises(ValueError):
        bool(np.ones(2))
    with pytest.raises(IndexError):
        np.arange(4)[np.array([True])]
    with pytest.raises(IndexError):
        np.arange(4)[-5]
    with pytest.raises(ValueError):
        piko.Series(np.ones((2, 3)))
    with pytest.raises(ValueError):
        piko.from_numpy(np.ones((2, 3, 4)))


def test_seeded_sampling():
    rng = np.random.default_rng(42)
    a = rng.integers(2, 10, size=(2, 3))
    assert (
        a.tolist()
        == np.random.default_rng(42).integers(2, 10, (2, 3)).tolist()
    )
    assert a.min() >= 2 and a.max() < 10
    assert rng.normal(size=5).shape == (5,)
    assert 0 <= rng.uniform() < 1


def test_inplace_operations_preserve_aliases():
    a = np.arange(1, 5, dtype=np.int16)
    view = a[1:]
    view **= 2
    view //= 2
    view %= 5
    assert a.tolist() == [1, 2, 4, 3]
    mask = a > 1
    mask_view = mask[1:]
    mask_view &= a[1:] < 4
    assert mask.tolist() == [False, True, False, True]
    with pytest.raises(OverflowError):
        np.ones(3, dtype=np.uint8) + 256


def test_mask_assignment_on_strided_matrix():
    a = np.arange(12).reshape(3, 4)
    a[::-1][[True, False, True]] = [0, 1, 2, 3]
    assert a.tolist() == [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 2, 3]]
    assert a[[]].shape == (0, 4)
    assert np.zeros((2, 0))[[False, True]].shape == (1, 0)


def test_masked_views_and_nullable_columns(piko):
    a = np.ma.array([[1, 2], [3, 4]], dtype=np.int16, mask=[[0, 1], [1, 0]])
    b = a.T[:, 0]
    assert b[1] is np.ma.masked
    assert b.tolist() == [1, None]
    assert piko.Series(b).to_list() == [1, None]
    frame = piko.from_numpy(a)
    assert frame.dtypes == [piko.Int16, piko.Int16]
    assert frame.rows() == [(1, None), (None, 4)]

    saved = b.copy()
    b[0] = np.ma.masked
    b[1] = 9
    assert a.tolist() == [[None, 9], [None, 4]]
    assert np.asarray(a).tolist() == [[1, 9], [3, 4]]
    assert saved.tolist() == [1, None]
    assert frame.rows() == [(1, None), (None, 4)]

    data = np.array(a)
    data[0, 0] = 10
    assert a.data[0, 0] == 1


def test_masked_reductions_and_assignment():
    a = np.ma.masked_invalid([[np.nan, np.inf], [3, 5]])
    assert a[0].mean() is np.ma.masked
    assert a.mean(axis=1).tolist() == [None, 4]
    assert (a + 2).reshape(-1).tolist() == [None, None, 5, 7]
    assert a.count(axis=(0, 1)) == 2

    a[0] = np.ma.array([1, 2], mask=[True, False])
    a += 1
    assert a.tolist() == [[None, 3], [4, 6]]
    assert np.ma.getmaskarray(a).tolist() == [[True, False], [False, False]]


def test_forward_fill():
    values = np.array([3.0, np.nan, np.nan, 2.0, np.nan])
    missing = np.isnan(values)
    valid = np.invert(missing, out=missing)
    assert valid is missing
    index = np.where(valid, np.arange(values.size), 0)
    assert np.maximum.accumulate(index, out=index) is index
    assert values[index].tolist() == [3.0, 3.0, 3.0, 2.0, 2.0]
    assert np.array_equal(values, np.copy(values), equal_nan=True)


def test_coordinates_and_empty_selections():
    a = np.arange(6).reshape(2, 3)
    a[np.where(a % 2 == 0)] = -1
    assert a.tolist() == [[-1, 1, -1], [3, -1, 5]]
    assert np.argwhere(a > 9).shape == (0, 2)
    assert np.argwhere(1).shape == (1, 0)
    assert np.take(a, [], axis=1).shape == (2, 0)
    assert np.repeat(a, 0, axis=0).shape == (0, 3)
    a.sort()
    assert a.tolist() == [[-1, -1, 1], [-1, 3, 5]]
    out = np.empty(2)
    assert a.sum(axis=1, out=out) is out
    assert out.tolist() == [-1, 7]


def test_scalar_width_and_copy():
    a = np.array([1.0, 2.0], dtype=np.float32)
    assert isinstance(a[0], np.float32)
    assert isinstance(a.mean(), np.floating)
    assert a.mean().dtype == a.dtype
    assert type(a[0].item()) is float
    assert a.astype(np.float32, copy=False) is a
    assert a.astype(np.float32) is not a
    assert np.shape(a) == (2,)


def test_sampling():
    rng = np.random.RandomState(42)
    a = rng.randn(2, 3)
    rng.seed(42)
    assert np.array_equal(a, rng.standard_normal((2, 3)))
    assert rng.choice([3, 5], size=4, p=[0.0, 1.0]).tolist() == [5] * 4
    assert sorted(rng.choice(4, 4, replace=False).tolist()) == list(range(4))
    weights = rng.dirichlet([1, 2, 3], size=(2, 4))
    assert weights.shape == (2, 4, 3)
    assert (weights >= 0).all()
    assert weights.sum(axis=-1).ravel().tolist() == pytest.approx([1.0] * 8)


def test_array_validation():
    with pytest.raises(ValueError):
        np.ma.array([1, 2], mask=[0, 1, 1])
    with pytest.raises(ValueError):
        np.ones((2, 2)).sum(axis=(1, -1))
    with pytest.raises(ValueError):
        np.maximum.accumulate([1, 2], out=np.empty((2, 2)))
    with pytest.raises(ValueError):
        np.repeat([1], -1)
    with pytest.raises(ValueError):
        np.pad([1], (-1, 1))
    with pytest.raises(IndexError):
        np.take([1, 2], [-3])
    with pytest.raises(ValueError):
        np.searchsorted([1], 0, side="both")
    with pytest.raises(ValueError):
        np.random.choice([1, 2], p=[-1.0, 2.0])
    with pytest.raises(ValueError):
        np.random.dirichlet([0, 2])


def test_masked_sequence_and_shape_functions():
    a = np.ma.array([1, np.ma.masked, 3])
    assert np.reshape(a, (1, 3)).tolist() == [[1, None, 3]]
    stacked = np.ma.array([a, a[::-1]])
    assert np.transpose(stacked).tolist() == [[1, 3], [None, None], [3, 1]]


def test_coordinate_assignment_checks_bounds_before_writing():
    a = np.arange(12).reshape(3, 4)
    original = a.copy()
    with pytest.raises(IndexError):
        a[[0, 1], [1, 4]] = -1
    assert np.array_equal(a, original)
    with pytest.raises(IndexError):
        a[[-4], [1, 2]] = 5
    assert np.array_equal(a, original)

    view = a[::-1, ::-1]
    view[[0, -1], [0, -1]] = [20, 10]
    assert (a[0, 0], a[-1, -1]) == (10, 20)
    assert view[[0], [1, -1]].tolist() == [10, 8]
    assert view[[], []].shape == (0,)


def test_singleton_strides_and_overlapping_output():
    a = np.array([3, 1, 7, 2, 0])
    window = a[1:4][None, :, None]
    window.ravel()[0] = 4
    assert a.tolist() == [3, 4, 7, 2, 0]
    np.maximum.accumulate(a[:-1], out=a[1:])
    assert a.tolist() == [3, 3, 4, 7, 7]
    np.minimum.accumulate(a, out=a[::-1])
    assert a.tolist() == [3] * 5


def test_masked_broadcast_owns_its_mask():
    a = np.ma.array([[1], [4]], mask=[[0], [1]])
    result = a + np.arange(3)
    assert result.tolist() == [[1, 2, 3], [None, None, None]]
    result[1, 0] = 9
    assert a[1, 0] is np.ma.masked
    squared = np.square(a)
    squared[0, 0] = np.ma.masked
    assert a[0, 0] == 1


def test_trim_views_and_sequences():
    a = np.zeros((3, 4))
    a[1, 1:3] = 1
    view = np.trim_zeros(a)
    assert view.shape == (1, 2)
    view[0, 0] = 3
    assert a[1, 1] == 3
    assert np.trim_zeros(np.zeros((3, 4)), axis=-1).shape == (3, 0)
    assert np.trim_zeros([0, 2, 0]) == [2]
    assert np.trim_zeros((0, 2, 0)) == (2,)


def test_axis_errors():
    for call in [
        lambda: np.expand_dims([1], 2),
        lambda: np.diff([1], axis=-2),
        lambda: np.trim_zeros([1], axis=1),
        lambda: np.median([1], axis=(2,)),
    ]:
        with pytest.raises(
            np.exceptions.AxisError, match="out of bounds"
        ) as error:
            call()
        assert isinstance(error.value, IndexError)
        assert isinstance(error.value, ValueError)
    with pytest.raises(ValueError, match="repeated"):
        np.expand_dims([1], (0, -3))


def test_object_storage(piko):
    token = object()
    a = np.empty(2, dtype=object)
    assert a.tolist() == [None, None]
    a[0] = token
    assert a[0] is token
    assert np.take(a, 0) is token
    assert np.where([True, False], a, None).tolist() == [token, None]
    assert np.pad(a, 1, constant_values=None).tolist() == [
        None,
        token,
        None,
        None,
    ]
    for values in (a, np.array([1j, 2j])):
        with pytest.raises(TypeError):
            piko.Series(values)
        with pytest.raises(TypeError):
            piko.from_numpy(values)


def test_nan_to_num_copy_and_mask():
    a = np.ma.array([np.nan, 3.0, np.inf], mask=[True, False, False])
    result = np.nan_to_num(a, posinf=5)
    assert result.tolist() == [None, 3.0, 5.0]
    assert math.isinf(a[2])
    view = a[::-1]
    assert np.nan_to_num(view, copy=False, posinf=2) is view
    assert a.tolist() == [None, 3.0, 2.0]


def test_diff_boundaries():
    a = np.ma.array([1, 4, 7], mask=[True, False, False])
    assert np.diff(a, n=0) is a
    assert np.diff(a, prepend=0, append=9).tolist() == [None, None, 3, 2]
    with pytest.raises(ValueError):
        np.diff(1)
    with pytest.raises(ValueError):
        np.diff([1], prepend=[[2]])


def test_median_output():
    a = np.arange(6).reshape(2, 3)
    out = np.zeros(4)[::2]
    assert np.median(a, axis=1, out=out, overwrite_input=True) is out
    assert out.tolist() == [1, 4]
    with pytest.raises(ValueError):
        np.median(a, out=out)


def test_scalar_buffer():
    class Scalar:
        def __init__(self, data):
            self.__array_interface__ = {
                "shape": (),
                "typestr": ">i2",
                "data": data,
                "version": 3,
            }

    assert np.linspace(Scalar(b"\x00\x05"), 7, 3).tolist() == [5, 6, 7]
    with pytest.raises(TypeError):
        np.asarray(Scalar((0, True)))


def test_casting_and_where():
    with pytest.raises(TypeError):
        np.vstack([[1.5], [2]], dtype=int)
    with pytest.raises(TypeError):
        np.hstack(
            [np.array([3], dtype=np.int16)], dtype=np.int8, casting="safe"
        )
    assert np.where(True, 2, None).shape == ()
    with pytest.raises(OverflowError):
        np.where(False, 256, np.array([1], dtype=np.uint8))


def test_date_differences():
    from datetime import timedelta

    a = np.array(["2024-02-28", "2024-03-01", None], dtype="M8[D]")
    delta = np.diff(a)
    assert delta.dtype == "timedelta64[D]"
    assert delta.tolist() == [timedelta(days=2), None]
    assert np.isnat(np.median(delta))
    assert np.diff(a[:0]).dtype == "timedelta64[D]"
    with pytest.raises(TypeError):
        np.isnat(np.arange(2))
    with pytest.raises(TypeError):
        np.array([0], dtype="datetime64[ns]")
