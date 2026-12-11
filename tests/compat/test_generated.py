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
