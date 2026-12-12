"""Generate small typed frames and compare public operations with Polars."""

import operator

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


def _integer_bounds(dtype):
    bits = int(dtype.split("Int")[1])
    if dtype.startswith("U"):
        return 0, (1 << bits) - 1
    half = 1 << (bits - 1)
    return -half, half - 1


_integer_names = tuple(
    f"{kind}{bits}"
    for kind in ("Int", "UInt")
    for bits in (8, 16, 32, 64, 128)
)
_float_names = ("Float16", "Float32", "Float64")
_numeric_names = _integer_names + _float_names


@given(
    st.sampled_from(_numeric_names),
    st.lists(
        st.tuples(
            st.none() | st.integers(0, 3), st.none() | st.integers(0, 12)
        ),
        max_size=25,
    ),
    st.integers(1, 8),
    st.booleans(),
    st.integers(0, 2),
    st.data(),
)
@settings(deadline=None, derandomize=True, max_examples=150)
def test_generated_numeric_grouped_windows(
    dtype, rows, width, center, ddof, data
):
    order = list(data.draw(st.permutations(range(len(rows))), label="order"))
    minimum = data.draw(st.integers(0, width), label="min_samples")
    values = [value for _, value in rows]
    if dtype in _float_names:
        values = [None if x is None else x / 4 for x in values]

    def compute(api):
        frame = api.DataFrame(
            {"g": [g for g, _ in rows], "x": values, "i": order},
            schema={"g": api.Int8, "x": getattr(api, dtype), "i": api.Int64},
        )
        x = api.col("x")
        grouped = frame.group_by("g", maintain_order=True).agg(
            total=x.sum(),
            avg=x.mean(),
            middle=x.median(),
            spread=x.std(ddof=ddof),
        )
        # Polars 2.2.0 plans partitioned Float16 statistics as Float16
        # but produces Float64. Widen its input to avoid a runtime panic.
        stats = (
            x.cast(api.Float64) if api is polars and dtype == "Float16" else x
        )
        options = {
            "window_size": width,
            "min_samples": minimum,
            "center": center,
        }
        windows = frame.select(
            total=x.sum().over("g"),
            prefix=x.cum_sum().over("g", order_by="i"),
            avg=stats.rolling_mean(**options).over("g", order_by="i"),
            spread=stats.rolling_std(ddof=ddof, **options).over(
                "g", order_by="i"
            ),
        )
        return grouped, windows

    for actual, expected in zip(compute(piko), compute(polars), strict=True):
        assert actual.schema == {
            name: str(t) for name, t in expected.schema.items()
        }
        for name in actual.columns:
            assert actual[name].to_list() == pytest.approx(
                expected[name].to_list(), abs=1e-10
            )


def _numbers(dtype):
    if dtype in _float_names:
        return st.floats(width=int(dtype[5:]))
    low, high = _integer_bounds(dtype)
    edges = [low, low + 1, high - 1, high, 0, 1]
    return st.sampled_from(edges) | st.integers(low, high)


def _numeric_result(series):
    # Compare NaNs and the sign of zero without losing integer precision.
    return str(series.dtype), [
        v.hex() if type(v) is float else v for v in series.to_list()
    ]


@pytest.mark.parametrize("how", ["vertical_relaxed", "diagonal_relaxed"])
def test_relaxed_concat_numeric_boundaries(how):
    # Cover all ordered dtype pairs with one concatenation per library.
    inputs = {
        "Boolean": [True, False, None],
        "Null": [None] * 3,
        "String": ["a", "b", None],
    }
    for dtype in _integer_names:
        low, high = _integer_bounds(dtype)
        inputs[dtype] = [low, high, None]
    for dtype in _float_names:
        inputs[dtype] = [0.1, -0.0, None]

    def combine(api):
        batches = []
        for side in (0, 1):
            columns = {}
            for left in inputs:
                for right in inputs:
                    dtype = (left, right)[side]
                    name = f"{left}_{right}"
                    columns[name] = api.Series(
                        name, inputs[dtype], dtype=getattr(api, dtype)
                    )
            batches.append(api.DataFrame(columns))
        result = api.concat(batches, how=how)
        return {name: _numeric_result(result[name]) for name in result.columns}

    assert combine(piko) == combine(polars)


@pytest.mark.parametrize("left", _numeric_names)
@pytest.mark.parametrize("right", _numeric_names)
def test_numeric_join_key_promotion(left, right):
    def frame(api, dtype):
        if dtype in _float_names:
            values = [-0.0, 0.1, None, float("nan"), float("inf")]
        else:
            low, high = _integer_bounds(dtype)
            values = [low, 1, None, high]
        return api.DataFrame({"k": values}, schema={"k": getattr(api, dtype)})

    options = {
        "on": "k",
        "how": "full",
        "coalesce": True,
        "nulls_equal": True,
        "maintain_order": "left_right",
    }
    a, b = frame(piko, left), frame(piko, right)
    try:
        expected = frame(polars, left).join(frame(polars, right), **options)
    except polars.exceptions.SchemaError:
        with pytest.raises(TypeError, match="join key"):
            a.join(b, **options)
        with pytest.raises(TypeError, match="join key"):
            a.lazy().join(b.lazy(), **options).collect_schema()
        return

    query = a.lazy().join(b.lazy(), **options).select("k")
    assert query.collect_schema() == {"k": str(expected.schema["k"])}
    for result in (a.join(b, **options), query.collect()):
        assert _numeric_result(result["k"]) == _numeric_result(expected["k"])


@given(st.sampled_from(_numeric_names), st.data())
@settings(deadline=None, derandomize=True, max_examples=150)
def test_generated_numeric_casts(source, data):
    values = data.draw(st.lists(st.none() | _numbers(source), max_size=10))

    def convert(api):
        column = api.Series("x", values, dtype=getattr(api, source))
        return {
            name: _numeric_result(
                column.cast(getattr(api, name), strict=False)
            )
            for name in _numeric_names
        }

    assert convert(piko) == convert(polars)


@given(
    st.sampled_from(_integer_names),
    st.sampled_from(_integer_names),
    st.sampled_from(["add", "sub", "mul", "floordiv", "mod"]),
    st.data(),
)
@settings(deadline=None, derandomize=True, max_examples=250)
def test_generated_integer_promotion(left, right, op, data):
    apply = getattr(operator, op)
    a = data.draw(_numbers(left), label="a")
    b = data.draw(_numbers(right), label="b")

    def calculate(api):
        frame = api.DataFrame(
            {"a": [a, None], "b": [b, b]},
            schema={"a": getattr(api, left), "b": getattr(api, right)},
        )
        return frame.select(apply(api.col("a"), api.col("b"))).to_series()

    expected = calculate(polars)
    low, high = _integer_bounds(str(expected.dtype))
    # Polars wraps overflow, while Piko checks the exact result. Inputs
    # outside the common signed dtype become null before arithmetic.
    if (
        low <= a <= high
        and low <= b <= high
        and (b or op not in ("floordiv", "mod"))
        and not low <= apply(a, b) <= high
    ):
        with pytest.raises(OverflowError):
            calculate(piko)
        return
    assert _numeric_result(calculate(piko)) == _numeric_result(expected)


@given(
    st.sampled_from(_float_names),
    st.lists(
        st.none() | st.floats(-100, 100, width=32), min_size=2, max_size=12
    ),
    st.sampled_from([-1.3, 0.1, 0.3, 1.5, 3.0, -0.0]),
)
@settings(deadline=None, derandomize=True)
def test_generated_float_division(dtype, values, divisor):
    def compute(api):
        frame = api.DataFrame(
            {"a": values, "b": [divisor] * len(values)},
            schema={"a": getattr(api, dtype), "b": getattr(api, dtype)},
        )
        a, b = api.col("a"), api.col("b")
        result = frame.select(
            ratio=a / b,
            quotient=a // b,
            remainder=a % b,
            scalar_ratio=a / divisor,
            scalar_quotient=a // divisor,
            scalar_remainder=a % divisor,
        )
        return [_numeric_result(result[name]) for name in result.columns]

    assert compute(piko) == compute(polars)
