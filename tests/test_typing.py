"""Type-check these calls against the installed wheels and exercise them in pytest."""

from io import BytesIO
from typing import assert_type

import piko.parquet as pq

import piko as pk
from piko import np, selectors


def test_frame_types() -> None:
    frame = pk.DataFrame({"n": [1, 2], "name": ["a", "b"]})
    column = assert_type(frame["n"], pk.Series)
    assert_type(column == 1, pk.Series)
    assert_type(pk.col("n") != 0, pk.Expr)
    assert_type(column[1:], pk.Series)
    assert_type(frame[:, "name"], pk.Series)
    assert_type(frame[["n"]], pk.DataFrame)
    assert_type(frame.to_dict()["n"], pk.Series)
    assert_type(pk.concat([column, column]), pk.Series)
    assert_type(pk.concat([frame, frame]), pk.DataFrame)
    assert_type(selectors.numeric() | selectors.string(), pk.Selector)

    label = (
        pk.when(pk.col("n") > 1).then(pk.lit("big")).otherwise(pk.lit("small"))
    )
    assert_type(label.str.to_uppercase(), pk.Expr)
    query = (
        frame.lazy()
        .with_columns(label=label)
        .group_by("label")
        .agg(pk.col("n").sum())
    )
    assert_type(query, pk.LazyFrame)
    assert_type(query.collect(), pk.DataFrame)


def test_array_types() -> None:
    a = assert_type(np.arange(6, dtype=np.float64).reshape(2, 3), np.ndarray)
    assert_type(a.dtype, np.dtype)
    assert_type(a.dtype.type, type)
    assert_type(np.float64(1).dtype, np.dtype)
    assert_type(a == 0, np.ndarray)
    assert_type(a.shape, tuple[int, ...])
    assert_type(a[:, 0], np.ndarray)
    assert_type(a.T + 1, np.ndarray)
    assert_type(np.maximum(a, 2), np.ndarray)
    assert_type(np.take(a, [0, 1]), np.ndarray)
    assert_type(np.where(a > 0, a, 0), np.ndarray)
    assert_type(np.sum(a, axis=0, keepdims=True), np.ndarray)
    assert_type(np.linalg.norm(a), np.floating)
    assert_type(np.ma.masked_invalid(a), np.ma.MaskedArray)
    rng = np.random.default_rng(42)
    assert_type(rng.normal(), float)
    assert_type(rng.normal(size=3), np.ndarray)
    assert_type(pk.from_numpy(a).to_numpy(), np.ndarray)
    assert_type(pk.Series(a.ravel()).to_numpy(), np.ndarray)


def test_parquet_types() -> None:
    frame = pk.DataFrame({"n": [1, 2]})
    data = assert_type(pq.write_parquet(frame, compression="zstd"), bytes)
    assert_type(frame.write_parquet(), bytes)
    assert_type(pq.write_parquet(frame, BytesIO()), None)
    assert_type(frame.write_parquet(BytesIO()), None)
    assert_type(pq.read_parquet(data), pk.DataFrame)
    assert_type(pk.read_parquet(data), pk.DataFrame)
    assert_type(pq.scan_parquet(data), pk.LazyFrame)
