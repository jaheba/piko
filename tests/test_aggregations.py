from datetime import datetime
from math import copysign, isnan, sqrt

from tests._assertions import error_message


def test_horizontal_extrema_coalesce_and_boolean_flags(pk):
    frame = pk.DataFrame(
        {
            "number": [None, 2, None, 4],
            "fallback": [3, 5, None, 1],
            "valid": [True, None, None, False],
        }
    )
    numbers = pk.all().exclude("valid")
    result = frame.select(
        first=pk.coalesce(numbers),
        low=pk.min_horizontal(numbers),
        high=pk.max_horizontal(numbers),
        complete=pk.all_horizontal("valid", pk.col("number").is_not_null()),
        flagged=pk.any_horizontal("valid", pk.col("fallback").gt(4)),
    )
    assert result.rows() == [
        (3, 3, 3, False, True),
        (2, 2, 5, None, True),
        (None, None, None, False, None),
        (4, 1, 4, False, False),
    ]
    assert frame.select(numbers).min_horizontal().name == "min"
    assert frame.select(numbers).max_horizontal().to_list() == [3, 5, None, 4]
    assert frame.head(0).select(
        pk.coalesce(numbers), pk.max_horizontal(numbers).alias("max")
    ).schema == {"number": pk.Int64, "max": pk.Int64}


def test_horizontal_extrema_promote_winning_integer_values(pk):
    f = pk.DataFrame(
        {
            "n": [2**53 + 1, None, 2, None],
            "x": [float(2**53), -0.5, None, None],
        }
    )
    result = f.select(
        low=pk.min_horizontal("n", "x"), high=pk.max_horizontal("n", "x")
    )
    assert result.schema == {"low": pk.Float64, "high": pk.Float64}
    assert result.rows() == [
        (float(2**53), float(2**53)),
        (-0.5, -0.5),
        (2.0, 2.0),
        (None, None),
    ]


def test_grouped_distinct_after_column_comparison(pk):
    f = pk.DataFrame(
        {
            "g": ["a", "a", "a", "a", "b", "b"],
            "x": [2, 2, None, 3, 5, 1],
            "y": [1, 0, 0, None, 3, 2],
            "label": [None, "x", "miss", "miss", None, "miss"],
        }
    )
    result = (
        f.filter(pk.col("x").gt(pk.col("y")))
        .group_by("g", maintain_order=True)
        .agg(n=pk.col("label").n_unique())
    )
    assert result.rows() == [("a", 2), ("b", 1)]


def test_conditional_chains_and_text_composition(pk):
    frame = pk.DataFrame(
        {
            "number": [4, 1, 1, None],
            "name": ["x", "x", "y", "x"],
            "active": [True, False, None, None],
        }
    )
    number = pk.col("number")
    bucket = (
        pk.when(number.gt(3), name="x")
        .then(pk.lit("high"))
        .when([number.gt(0), pk.col("name").eq("x")])
        .then(number)
    )
    assert frame.select(
        bucket=bucket,
        final=bucket.otherwise(pk.lit("other")),
        key=pk.concat_str(pk.all(), separator=":", ignore_nulls=True),
    ).rows() == [
        ("high", "high", "4:x:true"),
        ("1", "1", "1:x:false"),
        (None, "other", "1:y"),
        (None, "other", "x"),
    ]


def test_concat_str_formats_numeric_and_temporal_values(pk):
    frame = pk.DataFrame(
        {
            "number": [1.5, -1.2e-5, 1e-6, float("nan")],
            "time": [datetime(2025, 1, 1), None, None, None],
        }
    )
    labels = frame.select(
        pk.concat_str(pk.all(), separator="|", ignore_nulls=True)
    )
    assert labels.to_series().to_list() == [
        "1.5|2025-01-01 00:00:00.000000",
        "-0.000012",
        "1e-6",
        "NaN",
    ]


def test_when_predicate_column_constraint(pk):
    frame = pk.DataFrame({"predicate": [True, False, None]})
    assert frame.select(
        yes=pk.when(predicate=True).then(1).otherwise(0),
        no=pk.when(predicate=False).then(1).otherwise(0),
    ).rows() == [(1, 0), (0, 1), (0, 0)]


def test_when_accepts_legacy_predicate_keyword(piko):
    frame = piko.DataFrame({"n": [2, 0]})
    expr = piko.when(predicate=piko.col("n").gt(0)).then("n")
    assert frame.select(expr).rows() == [(2,), (None,)]


def test_existing_reductions_handle_nulls_and_empty_inputs(pk):
    frame = pk.DataFrame({"team": ["a", "a", "b"], "score": [2, None, None]})
    score = pk.col("score")
    reductions = [
        score.sum().alias("total"),
        score.mean().alias("mean"),
        score.count().alias("present"),
        pk.len().alias("rows"),
        score.min().alias("low"),
        score.max().alias("high"),
    ]

    assert frame.select(reductions).rows() == [(2, 2.0, 1, 3, 2, 2)]
    assert frame.head(0).select(reductions).rows() == [
        (0, None, 0, 0, None, None)
    ]
    grouped = frame.group_by("team", maintain_order=True).agg(reductions)
    assert grouped.rows() == [
        ("a", 2, 2.0, 1, 2, 2, 2),
        ("b", 0, None, 0, 1, None, None),
    ]
    empty = frame.head(0).group_by("team", maintain_order=True).agg(reductions)
    assert empty.schema == grouped.schema
    assert empty.rows() == []


def test_integer_sum_checks_the_final_total(piko):
    largest = 2**63 - 1
    frame = piko.DataFrame(
        {"team": ["a"] * 4, "value": [largest, 1, None, -1]}
    )
    total = piko.col("value").sum()

    assert frame.select(total).rows() == [(largest,)]
    assert frame.group_by("team").agg(total).rows() == [("a", largest)]
    assert "signed 64 bits" in error_message(
        OverflowError, lambda: frame.head(3).select(total)
    )
    assert "signed 64 bits" in error_message(
        OverflowError, lambda: frame.head(3).group_by("team").agg(total)
    )


def test_group_by_scalar_float_keeps_first_key_and_group_order(piko):
    frame = piko.DataFrame(
        {
            "key": [None, float("nan"), -0.0, float("nan"), 0.0, None, 2.0],
            "index": list(range(7)),
        }
    )

    grouped = frame.group_by("key").agg("index")
    empty = frame.head(0).group_by("key").agg("index")
    null_group, nan_group, zero_group, other_group = grouped.rows()

    assert null_group == (None, [0, 5])
    assert isnan(nan_group[0]) and nan_group[1] == [1, 3]
    assert copysign(1.0, zero_group[0]) == -1.0
    assert zero_group == (0.0, [2, 4])
    assert other_group == (2.0, [6])
    assert (
        empty.schema
        == grouped.schema
        == {
            "key": piko.Float64,
            "index": "List(Int64)",
        }
    )
    assert empty.rows() == []


def test_min_and_max_preserve_scalar_types(pk):
    frame = pk.DataFrame(
        {
            "rank": [None, 3, -2],
            "label": ["z", None, "a"],
            "flag": [True, None, False],
            "missing": [None, None, None],
        }
    )

    minimum = frame.min()
    maximum = frame.max()

    assert minimum.rows() == [(-2, "a", False, None)]
    assert maximum.rows() == [(3, "z", True, None)]
    assert minimum.schema == maximum.schema == frame.schema
    for result in (frame.head(0).min(), frame.head(0).max()):
        assert result.schema == frame.schema
        assert result.rows() == [(None, None, None, None)]
    assert pk.DataFrame({}).min().shape == (1, 0)
    assert pk.DataFrame({}).max().shape == (1, 0)


def test_group_min_and_max_keep_schema_and_handle_null_groups(pk):
    frame = pk.DataFrame(
        {
            "team": ["b", "a", "b"],
            "score": [4.5, None, -1.0],
            "label": ["z", None, "a"],
        }
    )
    grouped = frame.group_by("team", maintain_order=True)
    empty = frame.head(0).group_by("team", maintain_order=True)

    assert grouped.min().rows() == [("b", -1.0, "a"), ("a", None, None)]
    assert grouped.max().rows() == [("b", 4.5, "z"), ("a", None, None)]
    for result in (grouped.min(), grouped.max(), empty.min(), empty.max()):
        assert result.schema == frame.schema
    assert empty.min().rows() == empty.max().rows() == []


def test_float_min_and_max_ignore_nan_when_a_number_exists(pk):
    nan = float("nan")
    frame = pk.DataFrame({"score": [None, nan, 7.5, -2.0, nan]})
    score = pk.col("score")
    reductions = [score.min().alias("low"), score.max().alias("high")]

    assert frame.select(reductions).rows() == [(-2.0, 7.5)]
    low, high = frame.head(2).select(reductions).rows()[0]
    assert isnan(low)
    assert isnan(high)


def test_list_min_and_max_compare_elements_in_order(pk):
    nan = float("nan")
    frame = pk.DataFrame({"score": [[1.0], [1.0, None], [nan], [None], None]})
    score = pk.col("score")
    minimum, maximum = frame.select(
        score.min().alias("low"), score.max().alias("high")
    ).rows()[0]

    assert minimum == [None]
    assert len(maximum) == 1 and isnan(maximum[0])
    assert frame.head(2).select(score.max()).rows() == [([1.0, None],)]


def test_select_first_and_last_handle_null_boundaries_and_empty_frames(pk):
    frame = pk.DataFrame(
        {"value": [None, 3, 5, None], "items": [None, [], [None], None]}
    )
    value = pk.col("value")
    items = pk.col("items")
    reductions = [
        value.first().alias("first"),
        value.last().alias("last"),
        value.first(ignore_nulls=True).alias("first_valid"),
        value.last(ignore_nulls=True).alias("last_valid"),
        items.first(ignore_nulls=True).alias("first_items"),
        items.last(ignore_nulls=True).alias("last_items"),
    ]

    result = frame.select(reductions)
    assert result.rows() == [(None, None, 3, 5, [], [None])]
    assert result.schema["first"] == result.schema["last"] == pk.Int64
    assert result.schema["first_items"] == frame.schema["items"]
    assert result.schema["last_items"] == frame.schema["items"]
    for subset in (frame.head(0), frame.head(1)):
        empty = subset.select(reductions)
        assert empty.rows() == [(None, None, None, None, None, None)]
        assert empty.schema == result.schema


def test_group_first_and_last_respect_input_order_and_null_option(pk):
    frame = pk.DataFrame(
        {
            "team": ["b", "a", "b", "a", "b", "b"],
            "rank": [None, None, 8, None, 2, None],
            "name": ["z", None, None, None, "a", "q"],
        }
    )
    grouped = frame.group_by("team", maintain_order=True)

    assert grouped.first().rows() == [("b", None, "z"), ("a", None, None)]
    assert grouped.last().rows() == [("b", None, "q"), ("a", None, None)]
    assert grouped.first(ignore_nulls=True).rows() == [
        ("b", 8, "z"),
        ("a", None, None),
    ]
    assert grouped.last(ignore_nulls=True).rows() == [
        ("b", 2, "q"),
        ("a", None, None),
    ]
    empty = frame.head(0).group_by("team", maintain_order=True)
    for result in (empty.first(), empty.last(ignore_nulls=True)):
        assert result.schema == frame.schema
        assert result.rows() == []


def test_first_and_last_keep_nan_when_ignoring_nulls(pk):
    frame = pk.DataFrame(
        {"value": [None, float("nan"), 1.0, float("nan"), None]}
    )
    value = pk.col("value")
    result = frame.select(
        value.first(ignore_nulls=True).alias("first"),
        value.last(ignore_nulls=True).alias("last"),
    )
    first, last = result.rows()[0]
    assert isnan(first)
    assert isnan(last)


def test_literal_reductions_have_one_input_per_group_or_frame(pk):
    frame = pk.DataFrame({"group": ["b", "a", "b"]})
    value = pk.lit(2) + 1
    expressions = (
        value.sum().alias("total"),
        value.count().alias("count"),
        value.mean().alias("mean"),
        value.min().alias("min"),
        value.max().alias("max"),
        pk.lit(None).count().alias("null_count"),
    )
    expected = (3, 1, 3.0, 3, 3, 0)
    assert frame.select(*expressions).rows() == [expected]
    assert frame.head(0).select(*expressions).rows() == [expected]
    grouped = frame.group_by("group", maintain_order=True).agg(*expressions)
    assert grouped.rows() == [("b", *expected), ("a", *expected)]


def test_first_and_last_of_a_literal_on_an_empty_frame(pk):
    frame = pk.DataFrame({})
    value = pk.lit("constant")
    result = frame.select(
        value.first().alias("first"), value.last().alias("last")
    )
    assert result.rows() == [("constant", "constant")]
    assert result.schema == {"first": pk.String, "last": pk.String}


def test_n_unique_counts_nulls_and_normalizes_floats_in_scalars_and_lists(pk):
    nan = float("nan")
    frame = pk.DataFrame(
        {
            "team": ["b", "b", "a", "a", "b", "b", "b", "b"],
            "number": [nan, nan, None, None, -0.0, 0.0, None, None],
            "items": [[None], [], None, None, [nan], [nan], [-0.0], [0.0]],
        }
    )
    result = frame.select(
        pk.col("number").n_unique(),
        pk.col("items").n_unique(),
        pk.col("number").is_null().n_unique().alias("null_states"),
    )
    assert result.rows() == [(3, 5, 2)]

    grouped = frame.group_by("team", maintain_order=True).n_unique()
    assert grouped.columns == ["team", "number", "items"]
    assert grouped.rows() == [("b", 3, 4), ("a", 1, 1)]


def test_n_unique_counts_literal_on_empty_frame_and_zero_for_empty_column(pk):
    frame = pk.DataFrame({"team": ["a"], "value": [1]})
    empty = frame.head(0)
    result = empty.select(
        pk.col("value").n_unique(),
        pk.lit(None).n_unique().alias("constant"),
    )
    assert result.rows() == [(0, 1)]
    grouped = empty.group_by("team").n_unique()
    assert grouped.schema == frame.group_by("team").n_unique().schema
    assert grouped.rows() == []


def test_n_unique_uses_index_dtype(pk):
    frame = pk.DataFrame({"value": [1, 1, None]})
    result = frame.select(pk.col("value").n_unique())
    assert result.schema == {"value": pk.UInt32}


def test_median_and_quantile_interpolations_skip_nulls(pk):
    frame = pk.DataFrame({"value": [4, None, 1, 3, 2, None]})
    value = pk.col("value")
    methods = (
        "nearest",
        "higher",
        "lower",
        "midpoint",
        "linear",
        "equiprobable",
    )
    result = frame.select(
        value.median().alias("median"),
        *(value.quantile(0.25, method).alias(method) for method in methods),
    )

    assert result.rows() == [(2.5, 2.0, 2.0, 1.0, 1.5, 1.75, 1.0)]
    assert list(result.schema.values()) == [pk.Float64] * 7
    ties = frame.select(value.quantile(0.5).alias("nearest"))
    assert ties.rows() == [(3.0,)]


def test_quantile_list_and_grouped_fraction_expression(pk):
    frame = pk.DataFrame(
        {
            "team": ["b", "a", "a", "b", "b", "c"],
            "value": [3.0, 10.0, 14.0, None, 7.0, 4.0],
            "fraction": [0.25, 0.75, 0.75, 0.25, 0.25, None],
        }
    )
    value = pk.col("value")

    assert frame.select(
        value.quantile([1.0, None, 0.0, 0.5], "linear")
    ).rows() == [([14.0, None, 3.0, 7.0],)]
    assert frame.select(value.quantile([])).rows() == [([],)]
    assert frame.head(0).select(value.quantile([0.0, 1.0])).rows() == [
        ([None, None],)
    ]
    grouped = frame.group_by("team", maintain_order=True).agg(
        value.quantile(pk.col("fraction").first(), "linear")
    )
    assert grouped.rows() == [("b", 4.0), ("a", 13.0), ("c", None)]


def test_median_and_quantile_handle_empty_boolean_and_nan_columns(pk):
    nan = float("nan")
    frame = pk.DataFrame(
        {
            "value": [nan, 2.0, 1.0],
            "flag": [True, False, None],
            "missing": [None] * 3,
        }
    )
    expressions = (
        pk.col("value").median(),
        pk.col("flag").quantile(0.5, "linear"),
        pk.col("missing").median(),
    )
    assert frame.select(*expressions).rows() == [(2.0, 0.5, None)]
    empty = frame.head(0).select(*expressions)
    assert empty.rows() == [(None, None, None)]
    assert empty.schema == {
        "value": pk.Float64,
        "flag": pk.Float64,
        "missing": pk.Null,
    }
    value = pk.col("value")
    high = frame.select(value.quantile(1.0)).rows()[0][0]
    assert isnan(high)


def test_dataframe_median_and_quantile_preserve_column_layout(pk):
    frame = pk.DataFrame(
        {"label": ["x", "y"], "value": [1, 4], "flag": [True, False]}
    )
    median = frame.median()
    quantile = frame.quantile(0.5)

    assert median.rows() == [(None, 2.5, 0.5)]
    assert median.schema == {
        "label": pk.String,
        "value": pk.Float64,
        "flag": pk.Float64,
    }
    assert quantile.rows() == [(None, 4.0, None)]
    assert quantile.schema == {
        "label": pk.String,
        "value": pk.Float64,
        "flag": pk.Boolean,
    }


def test_quantile_rejects_invalid_fractions_and_interpolation(piko):
    value = piko.col("value")
    for fraction in (-0.1, 1.1, float("nan")):
        assert "between 0 and 1" in error_message(
            ValueError, lambda fraction=fraction: value.quantile(fraction)
        )
    assert "numeric" in error_message(TypeError, lambda: value.quantile(True))
    assert "interpolation" in error_message(
        ValueError, lambda: value.quantile(0.5, "invalid")
    )


def test_grouped_quantiles_require_scalar_fractions(piko):
    frame = piko.DataFrame({"g": [1, 1], "value": [2, None]})
    value = piko.col("value")
    for source in (value, value.abs(), value.drop_nulls()):
        expr = source.quantile([0.5]).alias("q")
        assert frame.select(expr).rows() == [([2.0],)]
        for plan in (frame.group_by("g"), frame.rolling("g", period="1i")):
            assert "scalar" in error_message(
                TypeError, lambda plan=plan, expr=expr: plan.agg(expr)
            )
        assert "scalar" in error_message(
            TypeError, lambda expr=expr: frame.select(expr.over("g"))
        )
        empty = frame.head(0).select(expr.over("g"))
        assert empty.schema == {"q": piko.List(piko.Float64)}


def test_reused_grouping_preserves_row_order_across_reductions(pk):
    data = pk.DataFrame({"g": ["a", "b", "a", "b"], "v": [9, 2, 1, 8]})
    plan = data.group_by("g", maintain_order=True)
    v = pk.col("v")
    assert plan.agg(v.median()).rows() == [("a", 5.0), ("b", 5.0)]
    assert plan.agg(first=v.first(), items=v).rows() == [
        ("a", 9, [9, 1]),
        ("b", 2, [2, 8]),
    ]


def test_group_counts_and_tail_preserve_interleaved_key_order(pk):
    data = pk.DataFrame(
        {"g": ["b", None, "a", "b", "a", None, "b"], "i": list(range(7))}
    )
    plan = data.group_by("g", maintain_order=True)
    assert plan.len(name="rows").rows() == [("b", 3), (None, 2), ("a", 2)]
    assert plan.tail(2)["i"].to_list() == [3, 6, 1, 5, 2, 4]
    assert plan.head(0).schema == data.schema
    assert (
        data.group_by("g", "i", maintain_order=True).len()["len"].to_list()
        == [1] * 7
    )


def test_group_std_and_var_use_non_null_counts_and_ddof(pk):
    frame = pk.DataFrame(
        {"team": ["b", "a", "b", "c", "b"], "score": [2, 5, None, None, 4]}
    )
    score = pk.col("score")
    reductions = (
        score.var().alias("sample_var"),
        score.std().alias("sample_std"),
        score.var(ddof=0).alias("population_var"),
        score.std(ddof=0).alias("population_std"),
    )
    result = frame.group_by("team", maintain_order=True).agg(*reductions)

    assert result.rows() == [
        ("b", 2.0, sqrt(2), 1.0, 1.0),
        ("a", None, None, 0.0, 0.0),
        ("c", None, None, None, None),
    ]
    empty = (
        frame.head(0).group_by("team", maintain_order=True).agg(*reductions)
    )
    assert empty.schema == result.schema
    assert empty.rows() == []


def test_integer_mean_preserves_small_terms_during_cancellation(piko):
    large = 2**62
    frame = piko.DataFrame({"value": [large, None, 1, -large]})
    assert frame.select(piko.col("value").mean()).rows() == [(1 / 3,)]


def test_integer_variance_preserves_unit_differences(piko):
    large = 2**62
    frame = piko.DataFrame({"value": [large, None, large + 1]})
    assert frame.var().rows() == [(0.5,)]
    assert frame.std().rows() == [(sqrt(0.5),)]


def test_int128_group_and_window_statistics_preserve_small_differences(piko):
    high = 2**127 - 1
    frame = piko.DataFrame(
        {"g": [1, 2, 1, 2], "x": [high, high, high - 1, -high - 1]},
        schema={"g": piko.Int8, "x": piko.Int128},
    )
    x = piko.col("x")
    # Rounding to Float64 before grouping would lose both the unit
    # difference in the first group and the cancellation in the second.
    groups = frame.group_by("g", maintain_order=True).agg(
        spread=x.std(ddof=0), avg=x.mean(), middle=x.median()
    )
    assert groups["spread"][0] == 0.5
    assert groups.rows()[1][2:] == (-0.5, -0.5)

    windows = frame.select(
        spread=x.rolling_std(2, ddof=0).over("g"),
        avg=x.rolling_mean(2).over("g"),
    )
    assert windows["spread"][2] == 0.5
    assert windows["avg"][3] == -0.5


def test_int64_quantiles_round_after_interpolation(piko):
    values = piko.Series("x", [-(2**63), None, 2**63 - 1])
    assert values.median() == -0.5
    frame = values.to_frame().with_columns(g=piko.lit("group"))
    assert frame.group_by("g").agg(piko.col("x").median()).rows() == [
        ("group", -0.5)
    ]
    assert frame.select(
        piko.col("x").quantile([0.25, 0.75], interpolation="midpoint")
    ).item() == [-0.5, -0.5]
    for mode in ("nearest", "lower", "higher", "equiprobable", "linear"):
        assert (
            type(frame.select(piko.col("x").quantile(0, mode)).item()) is float
        )


def test_quantile_interpolation_at_float_extremes(piko):
    frame = piko.DataFrame({"value": [-1e308, 1e308]})
    assert frame.median().rows() == [(0.0,)]
    result = frame.quantile(0.25, interpolation="linear").rows()[0][0]
    assert abs(result / 1e308 + 0.5) < 1e-15

    for sign in (-1, 1):
        frame = piko.DataFrame({"value": [sign * 1e308, sign * 1.1e308]})
        midpoint = frame.quantile(0.25, interpolation="midpoint").rows()[0][0]
        assert abs(midpoint / 1e308 - sign * 1.05) < 1e-15


def test_quantile_interpolation_with_negative_infinity(pk):
    frame = pk.DataFrame({"value": [float("-inf"), 0.0]})
    assert isnan(frame.median().rows()[0][0])
    assert frame.quantile(0.25, interpolation="midpoint").rows() == [
        (float("-inf"),)
    ]


def test_std_and_var_preserve_small_spread_at_large_offsets(pk):
    frame = pk.DataFrame({"value": [1e16, 1e16 + 2.0, 1e16 + 4.0]})
    value = pk.col("value")

    result = frame.select(value.var().alias("var"), value.std().alias("std"))
    assert result.rows() == [(4.0, 2.0)]


def test_std_and_var_handle_nonfinite_values_and_empty_columns(pk):
    frame = pk.DataFrame(
        {"value": [float("inf"), None], "missing": [None, None]}
    )
    value = pk.col("value")
    result = frame.select(
        value.var(ddof=0).alias("var"),
        value.std(ddof=0).alias("std"),
        pk.col("missing").std(ddof=0),
    )
    variance, deviation, missing = result.rows()[0]

    assert isnan(variance) and isnan(deviation)
    assert missing is None
    assert result.schema == {
        "var": pk.Float64,
        "std": pk.Float64,
        "missing": pk.Null,
    }
    expressions = (
        value.var().alias("var"),
        value.std().alias("std"),
        pk.lit(2.0).var(ddof=0).alias("literal"),
    )
    assert frame.select(*expressions).rows() == [(None, None, 0.0)]
    assert frame.head(0).select(*expressions).rows() == [(None, None, 0.0)]


def test_dataframe_std_and_var_preserve_column_layout(pk):
    frame = pk.DataFrame(
        {"label": ["x", "y"], "value": [1, 5], "flag": [True, False]}
    )
    variance = frame.var(ddof=0)
    deviation = frame.std(ddof=0)

    assert variance.rows() == [(None, 4.0, 0.25)]
    assert deviation.rows() == [(None, 2.0, 0.5)]
    assert (
        variance.schema
        == deviation.schema
        == {
            "label": pk.String,
            "value": pk.Float64,
            "flag": pk.Float64,
        }
    )


def test_std_and_var_validate_ddof(piko):
    value = piko.col("value")
    assert "ddof" in error_message(OverflowError, lambda: value.var(-1))
    assert "ddof" in error_message(OverflowError, lambda: value.std(256))
    assert "ddof" in error_message(TypeError, lambda: value.std(1.0))


def test_group_all_and_any_distinguish_nulls_from_decisive_values(pk):
    frame = pk.DataFrame(
        {
            "team": ["a", "b", "c", "a", "b", "c"],
            "flag": [True, False, None, None, None, None],
        }
    )
    flag = pk.col("flag")
    reductions = (
        flag.all().alias("all"),
        flag.any().alias("any"),
        flag.all(ignore_nulls=False).alias("all_known"),
        flag.any(ignore_nulls=False).alias("any_known"),
    )
    grouped = frame.group_by("team", maintain_order=True).agg(*reductions)
    assert grouped.rows() == [
        ("a", True, True, None, True),
        ("b", False, False, False, None),
        ("c", True, False, None, None),
    ]
    assert list(grouped.schema.values()) == [pk.String] + [pk.Boolean] * 4
    empty = frame.head(0).group_by("team").agg(*reductions)
    assert empty.schema == grouped.schema
    assert empty.rows() == []


def test_all_and_any_distinguish_empty_columns_and_null_values(pk):
    frame = pk.DataFrame({"flag": [None, None]})
    flag = pk.col("flag")
    reductions = (
        flag.all().alias("all"),
        flag.any().alias("any"),
        flag.all(ignore_nulls=False).alias("all_known"),
        flag.any(ignore_nulls=False).alias("any_known"),
    )

    result = frame.select(*reductions)
    assert result.rows() == [(True, False, None, None)]
    assert list(result.schema.values()) == [pk.Boolean] * 4
    assert frame.head(0).select(*reductions).rows() == [
        (True, False, True, False)
    ]

    literal = pk.lit(False)
    assert pk.DataFrame({}).select(
        literal.all().alias("all"), literal.any().alias("any")
    ).rows() == [(False, False)]


def test_all_and_any_accept_numeric_and_computed_boolean_values(pk):
    frame = pk.DataFrame({"value": [0.0, -0.0, float("nan"), None]})
    value = pk.col("value")
    result = frame.select(
        value.all(ignore_nulls=False).alias("all_nonzero"),
        value.any(ignore_nulls=False).alias("any_nonzero"),
        value.eq(0).any().alias("has_zero"),
    )
    assert result.rows() == [(False, True, True)]


def test_all_and_any_reject_unsupported_operands_and_null_options(piko):
    frame = piko.DataFrame({"label": ["x"], "flags": [[True]]})
    label = piko.col("label")
    flags = piko.col("flags")
    assert "Boolean" in error_message(
        TypeError, lambda: frame.select(label.all())
    )
    assert "Boolean" in error_message(
        TypeError, lambda: frame.select(flags.any())
    )
    assert "ignore_nulls" in error_message(
        TypeError, lambda: flags.any(ignore_nulls=1)
    )


def test_any_evaluates_computed_operands_after_a_true_value(piko):
    frame = piko.DataFrame({"value": [1, 2**63 - 1]})
    succeeds = (piko.col("value") + 1).gt(0)
    assert "signed 64 bits" in error_message(
        OverflowError, lambda: frame.select(succeeds.any())
    )


def test_grouped_expressions_use_same_arithmetic_as_projections(pk):
    from math import isinf

    frame = pk.DataFrame(
        {"tag": ["a", "a", "b"], "n": [6, 1, 4], "d": [0, 3, 3]}
    )
    n, d = pk.col("n"), pk.col("d")
    result = frame.group_by("tag", maintain_order=True).agg(
        rate=n.sum() / d.first(),
        quotient=n.sum() // 3,
        remaining=(n % d).sum(),
    )
    rows = result.rows()
    assert rows[0][0] == "a"
    assert isinf(rows[0][1]) and rows[0][1] > 0
    assert rows[0][2:] == (2, 1)
    assert rows[1] == ("b", 4 / 3, 1, 1)


def test_additional_reductions_include_group_relative_indices(pk):
    frame = pk.DataFrame({"g": ["a", "b", "a", "a"], "x": [3, None, 2, 7]})
    x = pk.col("x")
    result = frame.group_by("g", maintain_order=True).agg(
        n=x.len(),
        empty=x.is_empty(),
        missing=x.has_nulls(),
        nulls=x.null_count(),
        product=x.product(),
        bits=x.bitwise_and(),
        union=x.bitwise_or(),
        xor=x.bitwise_xor(),
        largest=x.arg_max(),
        smallest=x.arg_min(),
        collected=x.implode(),
        distinct=x.approx_n_unique(),
        low=x.nan_min(),
        high=x.nan_max(),
    )
    assert result.rows() == [
        ("a", 3, False, False, 0, 42, 2, 7, 6, 2, 1, [3, 2, 7], 3, 2, 7),
        (
            "b",
            1,
            False,
            True,
            1,
            1,
            None,
            None,
            None,
            None,
            None,
            [None],
            1,
            None,
            None,
        ),
    ]


def test_reductions_over_centered_values(pk):
    frame = pk.DataFrame({"team": ["a", "a", "b"], "x": [1.0, 3.0, 5.0]})
    x = pk.col("x")
    centered = x - x.mean()
    squared_deviation = (centered * centered).sum()
    assert frame.select(squared_deviation).rows() == [(8.0,)]
    assert frame.group_by("team", maintain_order=True).agg(
        squared_deviation
    ).rows() == [("a", 2.0), ("b", 0.0)]
    assert frame.select(squared_deviation.over("team")).rows() == [
        (2.0,),
        (2.0,),
        (0.0,),
    ]


def test_value_counts_composes_with_struct_unnest_and_grouping(pk):
    data = pk.DataFrame(
        {"team": ["b", "b", "a", "a", "a"], "item": ["x", "x", "y", None, "y"]}
    )
    x = pk.col("item")
    counts = (
        data.select(x.value_counts(normalize=True, name="share"))
        .unnest("item")
        .sort("item")
    )
    assert counts.rows() == [(None, 0.2), ("x", 0.4), ("y", 0.4)]
    assert data["item"].value_counts(name="n").sort("item").rows() == [
        (None, 1),
        ("x", 2),
        ("y", 2),
    ]
    grouped = data.group_by("team", maintain_order=True).agg(
        hist=x.value_counts(sort=True)
    )
    assert grouped["hist"].to_list() == [
        [{"item": "x", "count": 2}],
        [{"item": "y", "count": 2}, {"item": None, "count": 1}],
    ]


def test_top_and_bottom_rows_match_multi_key_order(pk):
    frame = pk.DataFrame(
        {
            "id": ["a", "b", "c", "d", "e"],
            "score": [3, None, 2, 1, 3],
            "cost": [2, 5, 1, 4, 6],
        }
    )
    keys = [pk.col("score") * 2, "cost"]
    assert frame.top_k(3, by=keys, reverse=[False, True])["id"].to_list() == [
        "a",
        "e",
        "c",
    ]
    assert frame.bottom_k(3, by=keys, reverse=[False, True])[
        "id"
    ].to_list() == ["d", "c", "e"]
    assert frame.top_k(0, by="score").schema == frame.schema
    assert frame.bottom_k(8, by="score").height == 5


def test_ranked_selection_within_groups_uses_scalar_k(pk):
    frame = pk.DataFrame(
        {
            "region": ["x", "y", "x", "x", "y"],
            "id": ["a", "b", "c", "d", "e"],
            "score": [8, 1, 4, 8, 3],
            "cost": [3, 5, 5, 2, 3],
        }
    )
    item = pk.col("id")
    score = pk.col("score")
    selection = [
        item.top_k_by(["score", "cost"], 2, reverse=[False, True]).alias(
            "top"
        ),
        item.bottom_k_by(["score", "cost"], pk.len()).alias("bottom"),
        score.top_k(1).alias("max"),
    ]
    result = frame.group_by("region", maintain_order=True).agg(selection)
    assert result.rows() == [
        ("x", ["d", "a"], ["c", "d", "a"], [8]),
        ("y", ["e", "b"], ["b", "e"], [3]),
    ]
    assert (
        frame.head(0).group_by("region").agg(selection).schema == result.schema
    )


def test_sort_positions_can_gather_values_and_keep_nulls_at_the_end(pk):
    frame = pk.DataFrame(
        {"n": [5, None, 8, 3, 5], "id": ["a", "b", "c", "d", "e"]}
    )
    values = frame["n"]
    indices = values.arg_sort(descending=True, nulls_last=True)
    assert indices.to_list() == [2, 0, 4, 3, 1]
    assert values.gather(indices).to_list() == [8, 5, 5, 3, None]
    assert values.sort(nulls_last=True).to_list() == [3, 5, 5, 8, None]

    n = pk.col("n")
    result = frame.select(
        order=n.arg_sort(nulls_last=True),
        ids=pk.col("id").gather(n.arg_sort(nulls_last=True)),
        sorted=n.sort(nulls_last=True),
    )
    assert result.rows() == [
        (3, "d", 3),
        (0, "a", 5),
        (4, "e", 5),
        (2, "c", 8),
        (1, "b", None),
    ]
    assert values.top_k(3).sort().to_list() == [5, 5, 8]
    assert values.bottom_k(3).sort().to_list() == [3, 5, 5]


def test_top_k_preserves_tie_order_and_validates_key_directions(piko):
    frame = piko.DataFrame(
        {"n": [None, 1, 1, None], "id": ["a", "b", "c", "d"]}
    )
    assert frame.top_k(1, by="n")["id"].to_list() == ["b"]
    assert frame.bottom_k(3, by="n")["id"].to_list() == ["b", "c", "a"]
    assert frame.select(
        piko.col("id").top_k_by(piko.all(), 2, reverse=[False, True])
    ).rows() == [("b",), ("c",)]
    assert "reverse must have one value" in error_message(
        ValueError, lambda: frame.top_k(1, by="n", reverse=[False, True])
    )
    assert "scalar integer k" in error_message(
        TypeError, lambda: frame.select(piko.col("n").top_k(piko.col("n")))
    )
    assert "non-negative integer" in error_message(
        ValueError, lambda: frame.select(piko.col("n").bottom_k(-1))
    )


def test_top_k_keeps_stable_secondary_order_across_batches(piko):
    rows = range(2500)
    frame = piko.DataFrame(
        {
            "id": rows,
            "score": [None if i % 7 == 0 else i % 13 for i in rows],
            "tie": [i % 5 for i in rows],
        }
    )
    keys = ["score", "tie"]
    expected = frame.sort(keys, descending=[True, False], nulls_last=True)
    assert (
        frame.top_k(83, by=keys, reverse=[False, True]).rows()
        == expected.head(83).rows()
    )


def test_frame_fill_reuses_dtypes_and_original_columns(pk):
    frame = pk.DataFrame(
        {
            "integer": [1, None, 3],
            "float": [None, 2.5, None],
            "flag": [True, None, None],
            "label": [None, "set", None],
            "untyped": [None, None, None],
        }
    )
    assert frame.fill_null(0).rows() == [
        (1, 0.0, True, None, 0),
        (0, 2.5, None, "set", 0),
        (3, 0.0, None, None, 0),
    ]
    assert frame.fill_null(0.5, matches_supertype=False).rows() == [
        (1, 0.5, True, None, 0.5),
        (None, 2.5, None, "set", 0.5),
        (3, 0.5, None, None, 0.5),
    ]
    assert frame.fill_null(strategy="forward", limit=1).rows() == [
        (1, None, True, None, None),
        (1, 2.5, True, "set", None),
        (3, 2.5, None, "set", None),
    ]

    numbers = frame.select("integer", "float")
    filled = numbers.fill_null(pk.col("integer").mean())
    assert filled.rows() == [(1.0, 2.0), (2.0, 2.5), (3.0, 2.0)]
    assert numbers.with_columns(pk.all().fill_null(0)).rows() == [
        (1, 0.0),
        (0, 2.5),
        (3, 0.0),
    ]


def test_nan_cleaning_retains_nulls_and_other_columns(pk):
    nan = float("nan")
    frame = pk.DataFrame(
        {"n": [nan, None, 1.5, 2.5], "label": ["x", "y", "x", "y"]}
    )
    values = frame["n"]
    assert values.is_nan().to_list() == [True, None, False, False]
    assert values.drop_nans().to_list() == [None, 1.5, 2.5]
    assert values.fill_nan(0).to_list() == [0.0, None, 1.5, 2.5]
    assert frame.fill_nan(pk.col("n").fill_nan(None).mean()).rows() == [
        (2.0, "x"),
        (None, "y"),
        (1.5, "x"),
        (2.5, "y"),
    ]
    assert frame.drop_nans().rows() == [(None, "y"), (1.5, "x"), (2.5, "y")]
    assert frame.drop_nans("n").rows() == [(None, "y"), (1.5, "x"), (2.5, "y")]

    n = pk.col("n")
    cleaned = frame.group_by("label", maintain_order=True).agg(
        no_nan=n.drop_nans(),
        present=n.drop_nans().drop_nulls(),
    )
    assert cleaned.rows() == [("x", [1.5], [1.5]), ("y", [None, 2.5], [2.5])]


def test_grouped_filter_accepts_column_names_and_constraints(pk):
    frame = pk.DataFrame(
        {
            "group": ["a", "a", "a", "b"],
            "value": [1, 2, 3, 4],
            "keep": [True, True, False, False],
            "kind": ["sale", "refund", "sale", "sale"],
        }
    )
    value = pk.col("value")
    result = frame.group_by("group", maintain_order=True).agg(
        keep=value.filter("keep").n_unique(),
        sales=value.filter("keep", kind="sale").sum(),
        total=value.filter(True).sum(),
    )
    assert result.rows() == [("a", 2, 1, 6), ("b", 0, 0, 4)]


def test_grouped_explode_keeps_empty_results_as_empty_lists(pk):
    frame = pk.DataFrame({"group": ["x", "x", "y"], "values": [None, None, 5]})
    values = (
        pk.col("values").drop_nulls().over("group", mapping_strategy="explode")
    )
    assert frame.select(values).rows() == [(None,), (5,)]
    result = frame.group_by("group", maintain_order=True).agg(values)
    assert result.with_columns(count=pk.col("values").list.len()).rows() == [
        ("x", [], 0),
        ("y", [5], 1),
    ]


def test_ordered_scalar_window_reads_noncontiguous_groups(pk):
    data = pk.DataFrame(
        {"g": ["a", "b", "a", "b"], "t": [2, 1, 0, 3], "v": [5, 6, 8, 1]}
    )
    v = pk.col("v")
    difference = v.last() - v.first()
    assert data.select(difference.over("g", order_by="t")).rows() == [
        (-3,),
        (-5,),
        (-3,),
        (-5,),
    ]


def test_over_join_and_explode_handle_variable_group_lengths(pk):
    data = pk.DataFrame(
        {
            "team": ["b", "a", "b", "a", None],
            "time": [3, 4, 0, 1, 2],
            "n": [4, 2, 1, 5, 8],
        }
    )
    n = pk.col("n")
    filtered = n.filter(n.gt(4))
    joined = data.select(
        matched=filtered.over(
            "team", order_by="time", mapping_strategy="join"
        ),
        total=n.sum().over("team", mapping_strategy="join"),
        top=n.top_k(1).over("team", mapping_strategy="join"),
    )
    assert joined.rows() == [
        ([], 5, [4]),
        ([5], 7, [5]),
        ([], 5, [4]),
        ([5], 7, [5]),
        ([8], 8, [8]),
    ]

    assert data.select(
        filtered.over("team", mapping_strategy="explode")
    ).rows() == [(None,), (5,), (8,)]
    assert data.select(
        n.over("team", order_by="time", mapping_strategy="explode")
    ).rows() == [(1,), (4,), (5,), (2,), (8,)]
    assert data.select(
        pk.lit(7).over("team", mapping_strategy="explode")
    ).rows() == [(7,)]
    assert data.head(0).select(
        filtered.over("team", mapping_strategy="join")
    ).schema == {"n": pk.List(pk.Int64)}


def test_over_expands_partition_selectors_and_preserves_empty_schema(piko):
    table = piko.DataFrame(
        {
            "city": ["B", "A", "B", "B"],
            "shift": [1, 1, 2, 1],
            "n": [3, 4, 8, 2],
        }
    )
    keys = piko.col("city", "shift")
    n = piko.col("n")
    result = table.select(n.sum().over(keys, mapping_strategy="join"))
    assert result.rows() == [(5,), (4,), (8,), (5,)]
    assert (
        table.head(0)
        .select(n.sum().over(keys, mapping_strategy="join"))
        .schema
        == result.schema
    )
    assert "unknown window mapping strategy" in error_message(
        ValueError, lambda: n.over("city", mapping_strategy="other")
    )
    assert "output height" in error_message(
        ValueError, lambda: table.select(n.top_k(1).over(keys))
    )


def test_nested_literals_work_in_projections_filters_and_concatenation(pk):
    data = pk.DataFrame({"n": [2, None, 4], "values": [[2, 3], [], None]})
    values = pk.col("values")
    codes = pk.lit([2, 3], dtype=pk.List(pk.Int64))
    cols = data.select(
        pk.lit(None, dtype=pk.Int64).alias("missing"),
        pk.concat_list("n", "values", codes).alias("expanded"),
        values.list.concat([8, 9]).alias("extra"),
    )
    assert cols.schema == {
        "missing": pk.Int64,
        "expanded": pk.List(pk.Int64),
        "extra": pk.List(pk.Int64),
    }
    assert cols.rows() == [
        (None, [2, 2, 3, 2, 3], [2, 3, 8, 9]),
        (None, [None, 2, 3], [8, 9]),
        (None, None, None),
    ]
    assert data.filter(values.eq(codes)).rows() == [(2, [2, 3])]


def test_list_positions_and_membership_use_current_row_arguments(pk):
    data = pk.DataFrame(
        {
            "items": [[1, None, 3], [2, 4], None, [None], []],
            "index": [-1, 0, 0, None, 4],
            "length": [2, 1, None, 0, 5],
            "needle": [3, 4, 1, None, 2],
        }
    )
    items = pk.col("items")
    selected = data.select(
        item=items.list.get("index", null_on_oob=True),
        slice=items.list.slice("index", "length"),
        suffix=items.list.tail("length"),
        member=items.list.contains(pk.col("needle")),
    )
    assert selected.rows() == [
        (3, [3], [None, 3], True),
        (2, [2], [4], True),
        (None, None, None, None),
        (None, None, [], True),
        (None, [], [], False),
    ]


def test_nested_literals_own_values_and_preserve_typed_empty_collections(piko):
    source = {"values": [1, 2], "name": "a"}
    literal = piko.lit(source)
    source["values"].append(3)

    typed = piko.lit([], dtype=piko.List(piko.Float64))
    result = piko.DataFrame({}).select(record=literal, empty=typed)
    assert result.schema == {
        "record": piko.Struct(
            {"values": piko.List(piko.Int64), "name": piko.String}
        ),
        "empty": piko.List(piko.Float64),
    }
    assert result.rows() == [({"values": [1, 2], "name": "a"}, [])]


def test_rolling_quantiles_retain_ties_and_reset_across_gaps(pk):
    frame = pk.DataFrame(
        {
            "t": [1, 2, 2, 3, 4, 5, 6, 20, 20, 21],
            "v": [9, None, 2, 2, 8, 2, 4, None, None, 3],
        }
    )
    result = frame.rolling("t", period="4i").agg(
        middle=pk.col("v").median(),
        upper=pk.col("v").quantile(0.75, interpolation="higher"),
    )
    assert result["middle"].to_list() == [
        9,
        5.5,
        5.5,
        2,
        5,
        2,
        3,
        None,
        None,
        3,
    ]
    assert result["upper"].to_list() == [9, 9, 9, 9, 9, 8, 8, None, None, 3]


def test_duplicate_rolling_timestamps_share_scalar_and_list_results(pk):
    f = pk.DataFrame(
        {
            "g": ["a", "b", "a", "a", "b", "a"],
            "t": [1, 1, 1, 2, 1, 2],
            "x": [4, 10, 2, 8, 20, None],
        }
    )
    result = (
        f.rolling("t", period="1i", group_by="g")
        .agg(
            mean=pk.col("x").mean(),
            ordered=pk.col("x").sort(),
        )
        .sort(["g", "t"])
    )
    assert result.rows() == [
        ("a", 1, 3.0, [2, 4]),
        ("a", 1, 3.0, [2, 4]),
        ("a", 2, 8.0, [None, 8]),
        ("a", 2, 8.0, [None, 8]),
        ("b", 1, 15.0, [10, 20]),
        ("b", 1, 15.0, [10, 20]),
    ]


def test_numeric_reduction_widths(pk):
    for dtype, total, mean in (
        (pk.UInt8, pk.Int64, pk.Float64),
        (pk.Int16, pk.Int64, pk.Float64),
        (pk.UInt32, pk.UInt32, pk.Float64),
        (pk.UInt64, pk.UInt64, pk.Float64),
        (pk.Int128, pk.Int128, pk.Float64),
        (pk.Float16, pk.Float16, pk.Float16),
        (pk.Float32, pk.Float32, pk.Float32),
    ):
        frame = pk.DataFrame(
            {"g": ["a"] * 3, "x": [1, None, 3]}, schema_overrides={"x": dtype}
        )
        x = pk.col("x")
        expressions = [
            x.sum(),
            x.mean().alias("mean"),
            x.count().alias("count"),
            pk.len(),
        ]
        result = frame.select(expressions)
        assert result.dtypes == [total, mean, pk.UInt32, pk.UInt32]
        assert result.rows() == [(4, 2.0, 2, 3)]
        assert frame.head(0).select(expressions).schema == result.schema
        grouped = frame.group_by("g").agg(expressions)
        assert grouped.dtypes == [pk.String, *result.dtypes]
        assert grouped.rows() == [("a", 4, 2.0, 2, 3)]
