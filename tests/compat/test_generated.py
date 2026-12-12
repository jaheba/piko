"""Generate small typed frames and compare public operations with Polars."""

import polars
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import piko

integer = st.integers(-100, 100)
nullable_int = st.none() | integer
records = st.lists(
    st.tuples(
        st.sampled_from([None, "a", "b"]),
        nullable_int,
        st.none() | st.lists(nullable_int, max_size=5),
    ),
    max_size=20,
)


@given(records, integer, st.sampled_from(["sum", "min", "max", "count"]))
@settings(deadline=None, derandomize=True)
def test_generated_grouped_expressions(rows, threshold, reduction):
    def compute(api):
        frame = api.DataFrame(
            rows,
            schema={
                "g": api.String,
                "x": api.Int64,
                "items": api.List(api.Int64),
            },
            orient="row",
        )
        x = api.col("x")
        selected = frame.filter(x.ge(threshold) | x.is_null()).with_columns(
            score=x.fill_null(0) + api.col("items").list.len().cast(api.Int64)
        )
        return (
            selected.group_by("g", maintain_order=True)
            .agg(
                result=getattr(api.col("score"), reduction)(),
                items=api.col("items"),
            )
            .rows()
        )

    assert compute(piko) == compute(polars)


@given(
    st.lists(nullable_int, max_size=35),
    st.integers(1, 12),
    st.booleans(),
    st.integers(0, 2),
    st.data(),
)
@settings(deadline=None, derandomize=True)
def test_generated_rolling_values(raw, width, center, ddof, data):
    minimum = data.draw(st.integers(0, width), label="min_samples")
    values = [None if value is None else value / 8 for value in raw]
    options = {"window_size": width, "center": center, "min_samples": minimum}
    left = piko.Series(values, dtype=piko.Float64)
    right = polars.Series(values, dtype=polars.Float64)
    for op in ("rolling_sum", "rolling_mean", "rolling_std"):
        kwargs = {**options, "ddof": ddof} if op == "rolling_std" else options
        actual = getattr(left, op)(**kwargs).to_list()
        expected = getattr(right, op)(**kwargs).to_list()
        assert actual == pytest.approx(expected, abs=1e-10)


join_rows = st.lists(
    st.tuples(st.none() | st.integers(0, 3), nullable_int), max_size=25
)


@given(
    join_rows,
    join_rows,
    st.booleans(),
)
@settings(deadline=None, derandomize=True)
def test_generated_equality_and_range_joins(left, right, inclusive):
    def compute(api):
        def frame(rows, key, value, index):
            return api.DataFrame(
                {
                    key: [g for g, _ in rows],
                    value: [v for _, v in rows],
                    index: list(range(len(rows))),
                },
                schema={key: api.Int64, value: api.Int64, index: api.Int64},
            )

        a = frame(left, "g", "x", "i")
        b = frame(right, "h", "y", "j")
        x, y = api.col("x"), api.col("y")
        bound = y.ge(x) if inclusive else x.lt(y)
        return (
            a.join_where(b, bound, api.col("g").eq(api.col("h")))
            .select("i", "j")
            .sort("i", "j")
            .rows()
        )

    assert compute(piko) == compute(polars)


@given(
    st.lists(
        st.tuples(st.integers(0, 4), nullable_int), min_size=1, max_size=50
    ),
    st.integers(1, 16),
    st.integers(-12, 12),
    st.sampled_from(["right", "left", "both", "none"]),
)
@settings(deadline=None, derandomize=True)
def test_generated_time_window_reductions(records, width, offset, closed):
    def compute(api):
        t = 0
        ticks = []
        for step, _ in records:
            t += step
            ticks.append(t)
        frame = api.DataFrame(
            {"t": ticks, "x": [v for _, v in records]},
            schema={"t": api.Int64, "x": api.Int64},
        )
        x = api.col("x")
        return (
            frame.rolling(
                "t", period=f"{width}i", offset=f"{offset}i", closed=closed
            )
            .agg(
                lo=x.min(),
                hi=x.max(),
                avg=x.mean(),
                middle=x.median(),
                upper=x.quantile(0.75, interpolation="higher"),
            )
            .rows()
        )

    assert compute(piko) == compute(polars)


@given(join_rows, st.integers(-10, 10), st.integers(0, 25), st.booleans())
@settings(deadline=None, derandomize=True)
def test_generated_lazy_alias_filter_and_top_k(rows, threshold, k, descending):
    def compute(api):
        data = {
            "id": list(range(len(rows))),
            "bucket": [key for key, _ in rows],
            "x": [value for _, value in rows],
        }
        schema = {name: api.Int64 for name in data}
        frame = api.DataFrame(data, schema=schema)

        def pipeline(source):
            return (
                source.with_columns(
                    score=api.col("x") * 2, key=api.col("bucket")
                )
                .select("id", "score", "key")
                .filter(api.col("key").ge(threshold))
                .sort(
                    "score",
                    descending=descending,
                    nulls_last=True,
                    maintain_order=True,
                )
                .head(k)
            )

        expected = pipeline(frame)
        csv = frame.write_csv().encode()
        for source in (frame.lazy(), api.scan_csv(csv, schema=schema)):
            query = pipeline(source)
            assert list(query.collect_schema().items()) == list(
                expected.schema.items()
            )
            assert query.collect().rows() == expected.rows()
        return expected.rows()

    assert compute(piko) == compute(polars)


@given(
    join_rows,
    join_rows,
    st.sampled_from(["inner", "left", "right", "full", "semi", "anti"]),
    st.booleans(),
    st.booleans(),
)
@settings(deadline=None, derandomize=True)
def test_generated_join_projections(left, right, how, coalesce, nulls_equal):
    def compute(api):
        def frame(rows):
            return api.DataFrame(
                rows,
                schema={"key": api.Int64, "value": api.Int64},
                orient="row",
            )

        a, b = frame(left), frame(right)
        options = {
            "how": how,
            "on": "key",
            "coalesce": coalesce,
            "nulls_equal": nulls_equal,
            "maintain_order": "left_right",
            "suffix": "_lookup",
        }
        names = ["key", "value" if how in ("semi", "anti") else "value_lookup"]
        if not coalesce and how not in ("semi", "anti"):
            names.append("key_lookup")
        expected = a.join(b, **options).select(names)
        query = a.lazy().join(b.lazy(), **options).select(names)
        assert list(query.collect_schema().items()) == list(
            expected.schema.items()
        )
        assert query.collect().rows() == expected.rows()
        return expected.rows()

    assert compute(piko) == compute(polars)
