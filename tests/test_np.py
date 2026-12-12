"""Array ownership, validation, and interchange with Piko."""

import math

import pytest

from piko import np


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
