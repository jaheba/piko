"""Eager cases from Polars 2.2.0, including the DataFrame.to_dicts doctest.

>>> import polars as pl
>>> df = pl.DataFrame({"foo": [1, 2, 3], "bar": [4, 5, 6]})
>>> df.to_dicts()
[{'foo': 1, 'bar': 4}, {'foo': 2, 'bar': 5}, {'foo': 3, 'bar': 6}]
"""

from math import isnan

import polars as pl
import pytest


def assert_frame_equal(actual: pl.DataFrame, expected: pl.DataFrame) -> None:
    # Compare exact frames when the alias runner has no polars.testing module.
    assert actual.columns == expected.columns
    assert actual.schema == expected.schema
    for actual_row, expected_row in zip(
        actual.rows(), expected.rows(), strict=True
    ):
        for value, reference in zip(actual_row, expected_row, strict=True):
            if isinstance(reference, float) and isnan(reference):
                assert isinstance(value, float) and isnan(value)
            else:
                assert value == reference


def test_rows() -> None:
    df = pl.DataFrame({"a": [1, 2], "b": [1, 2]})

    # Regular rows
    assert df.rows() == [(1, 1), (2, 2)]
    assert df.reverse().rows() == [(2, 2), (1, 1)]

    # Named rows
    rows = df.rows(named=True)
    assert rows == [{"a": 1, "b": 1}, {"a": 2, "b": 2}]

    # Rows with nullarray cols
    df = df.with_columns(c=pl.lit(None))
    assert df.schema == {"a": pl.Int64, "b": pl.Int64, "c": pl.Null}
    assert df.rows() == [(1, 1, None), (2, 2, None)]
    assert df.rows(named=True) == [
        {"a": 1, "b": 1, "c": None},
        {"a": 2, "b": 2, "c": None},
    ]


def test_schema() -> None:
    df = pl.DataFrame(
        {"foo": [1, 2, 3], "bar": [6.0, 7.0, 8.0], "ham": ["a", "b", "c"]}
    )
    expected = {"foo": pl.Int64, "bar": pl.Float64, "ham": pl.String}
    assert df.schema == expected


def test_empty_projection() -> None:
    empty_df = pl.DataFrame({"a": [1, 2], "b": [3, 4]}).select([])
    assert empty_df.rows() == []
    assert empty_df.schema == {}
    assert empty_df.shape == (0, 0)


def test_none_comparison_4773() -> None:
    df = pl.DataFrame(
        {
            "x": [0, 1, None, 2],
            "y": [1, 2, None, 3],
        }
    ).filter(pl.col("x") != pl.col("y"))
    assert df.shape == (3, 2)
    assert df.rows() == [(0, 1), (1, 2), (2, 3)]


def test_sort_multicolumn_null() -> None:
    df = pl.DataFrame({"a": [1], "b": [None]})
    assert df.sort(["a", "b"]).shape == (1, 2)


def test_expr_sort_by_multi_nulls_last() -> None:
    df = pl.DataFrame({"x": [None, 1, None, 3], "y": [3, 2, None, 1]})

    res = df.sort("x", "y", nulls_last=[False, True])
    assert res.to_dict(as_series=False) == {
        "x": [None, None, 1, 3],
        "y": [3, None, 2, 1],
    }

    res = df.sort("x", "y", nulls_last=[True, False])
    assert res.to_dict(as_series=False) == {
        "x": [1, 3, None, None],
        "y": [2, 1, None, 3],
    }

    res = df.sort("x", "y", nulls_last=[True, False], descending=True)
    assert res.to_dict(as_series=False) == {
        "x": [3, 1, None, None],
        "y": [1, 2, None, 3],
    }

    res = df.sort("x", "y", nulls_last=[False, True], descending=True)
    assert res.to_dict(as_series=False) == {
        "x": [None, None, 3, 1],
        "y": [3, None, 1, 2],
    }

    res = df.sort("x", "y", nulls_last=[False, True], descending=[True, False])
    assert res.to_dict(as_series=False) == {
        "x": [None, None, 3, 1],
        "y": [3, None, 1, 2],
    }


def test_group_by_args() -> None:
    df = pl.DataFrame(
        {
            "a": ["a", "b", "a", "b", "b", "c"],
            "b": [1, 2, 3, 4, 5, 6],
            "c": [6, 5, 4, 3, 2, 1],
        }
    )

    # Single column name
    assert df.group_by("a").agg("b").columns == ["a", "b"]
    # Column names as list
    expected = ["a", "b", "c"]
    assert df.group_by(["a", "b"]).agg("c").columns == expected
    # Column names as positional arguments
    assert df.group_by("a", "b").agg("c").columns == expected
    # With keyword argument
    assert (
        df.group_by("a", "b", maintain_order=True).agg("c").columns == expected
    )
    # Multiple aggregations as list
    assert df.group_by("a").agg(["b", "c"]).columns == expected
    # Multiple aggregations as positional arguments
    assert df.group_by("a").agg("b", "c").columns == expected
    # Multiple aggregations as keyword arguments
    assert df.group_by("a").agg(q="b", r="c").columns == ["a", "q", "r"]


def test_maintain_order_after_sampling() -> None:
    # internally samples cardinality
    # check if the maintain_order kwarg is dispatched
    df = pl.DataFrame(
        {
            "type": ["A", "B", "C", "D", "A", "B", "C", "D"],
            "value": [1, 3, 2, 3, 4, 5, 3, 4],
        }
    )

    result = df.group_by("type", maintain_order=True).agg(
        pl.col("value").sum()
    )
    expected = {"type": ["A", "B", "C", "D"], "value": [5, 8, 5, 7]}
    assert result.to_dict(as_series=False) == expected


def test_partitioned_group_by_nulls_mean_21838() -> None:
    size = 10
    a = (
        [1 for i in range(size)]
        + [2 for i in range(size)]
        + [3 for i in range(size)]
    )
    b = [1 for i in range(size)] + [None for i in range(size * 2)]
    df = pl.DataFrame({"a": a, "b": b})
    assert df.group_by("a").mean().sort("a").to_dict(as_series=False) == {
        "a": [1, 2, 3],
        "b": [1.0, None, None],
    }


def test_group_count_over_null_column_15705() -> None:
    df = pl.DataFrame(
        {"a": [1, 1, 2, 2, 3, 3], "c": [None, None, None, None, None, None]}
    )
    out = df.group_by("a", maintain_order=True).agg(pl.col("c").count())
    assert out["c"].to_list() == [0, 0, 0]


def left_join_example() -> None:
    """Eager left join example from the Polars DataFrame.join docstring.

    >>> import polars as pl
    >>> df = pl.DataFrame(
    ...     {
    ...         "foo": [1, 2, 3],
    ...         "bar": [6.0, 7.0, 8.0],
    ...         "ham": ["a", "b", "c"],
    ...     }
    ... )
    >>> other_df = pl.DataFrame(
    ...     {
    ...         "apple": ["x", "y", "z"],
    ...         "ham": ["a", "b", "d"],
    ...     }
    ... )
    >>> df.join(other_df, on="ham", how="left")
    shape: (3, 4)
    ┌─────┬─────┬─────┬───────┐
    │ foo ┆ bar ┆ ham ┆ apple │
    │ --- ┆ --- ┆ --- ┆ ---   │
    │ i64 ┆ f64 ┆ str ┆ str   │
    ╞═════╪═════╪═════╪═══════╡
    │ 1   ┆ 6.0 ┆ a   ┆ x     │
    │ 2   ┆ 7.0 ┆ b   ┆ y     │
    │ 3   ┆ 8.0 ┆ c   ┆ null  │
    └─────┴─────┴─────┴───────┘
    """


# The upstream function also exercises lazy joins between these eager cases.
def test_semi_anti_join() -> None:
    df_a = pl.DataFrame({"key": [1, 2, 3], "payload": ["f", "i", None]})
    df_b = pl.DataFrame({"key": [3, 4, 5, None]})

    assert df_a.join(
        df_b, on="key", how="anti", maintain_order="left"
    ).to_dict(as_series=False) == {
        "key": [1, 2],
        "payload": ["f", "i"],
    }
    assert df_a.join(df_b, on="key", how="semi").to_dict(as_series=False) == {
        "key": [3],
        "payload": [None],
    }

    df_a = pl.DataFrame(
        {
            "a": [1, 2, 3, 1],
            "b": ["a", "b", "c", "a"],
            "payload": [10, 20, 30, 40],
        }
    )
    df_b = pl.DataFrame({"a": [3, 3, 4, 5], "b": ["c", "c", "d", "e"]})

    assert df_a.join(
        df_b, on=["a", "b"], how="anti", maintain_order="left"
    ).to_dict(as_series=False) == {
        "a": [1, 2, 1],
        "b": ["a", "b", "a"],
        "payload": [10, 20, 40],
    }
    assert df_a.join(df_b, on=["a", "b"], how="semi").to_dict(
        as_series=False
    ) == {
        "a": [3],
        "b": ["c"],
        "payload": [30],
    }


def test_full_outer_join_bool() -> None:
    df1 = pl.DataFrame({"id": [True, False], "val": [1, 2]})
    df2 = pl.DataFrame({"id": [True, False], "val": [0, -1]})
    assert df1.join(df2, on="id", how="full", maintain_order="right").to_dict(
        as_series=False
    ) == {
        "id": [True, False],
        "val": [1, 2],
        "id_right": [True, False],
        "val_right": [0, -1],
    }


def test_join_4_columns_with_validity() -> None:
    # join on 4 columns so we trigger combine validities
    # use 138 as that is 2 u64 and a remainder
    a = pl.DataFrame(
        {"a": [None if a % 6 == 0 else a for a in range(138)]}
    ).with_columns(
        b=pl.col("a"),
        c=pl.col("a"),
        d=pl.col("a"),
    )

    assert a.join(
        a, on=["a", "b", "c", "d"], how="inner", nulls_equal=True
    ).shape == (
        644,
        4,
    )
    assert a.join(
        a, on=["a", "b", "c", "d"], how="inner", nulls_equal=False
    ).shape == (
        115,
        4,
    )


@pytest.mark.parametrize(
    ("on_args"),
    [
        {"on": "a", "left_on": "a"},
        {"on": "a", "right_on": "a"},
        {"on": "a", "left_on": "a", "right_on": "a"},
    ],
)
def test_join_on_and_left_right_on(on_args: dict[str, str]) -> None:
    df1 = pl.DataFrame({"a": [1], "b": [2]})
    df2 = pl.DataFrame({"a": [1], "c": [3]})
    msg = "cannot use 'on' in conjunction with 'left_on' or 'right_on'"
    with pytest.raises(ValueError, match=msg):
        df1.join(df2, **on_args)  # type: ignore[arg-type]


def test_concat_vertically_relaxed() -> None:
    c = pl.DataFrame({"a": [1, 2], "b": [2, 1]})
    d = pl.DataFrame({"a": [1.0, 0.2], "b": [None, 0.1]})

    out = pl.concat([c, d], how="vertical_relaxed")
    assert out.schema == {"a": pl.Float64, "b": pl.Float64}
    assert out.to_dict(as_series=False) == {
        "a": [1.0, 2.0, 1.0, 0.2],
        "b": [2.0, 1.0, None, 0.1],
    }
    out = pl.concat([d, c], how="vertical_relaxed")
    assert out.schema == {"a": pl.Float64, "b": pl.Float64}
    assert out.to_dict(as_series=False) == {
        "a": [1.0, 0.2, 1.0, 2.0],
        "b": [None, 0.1, 2.0, 1.0],
    }


def test_concat_to_empty() -> None:
    assert pl.concat([pl.DataFrame([]), pl.DataFrame({"a": [1]})]).to_dict(
        as_series=False
    ) == {"a": [1]}


def test_concat_diagonal() -> None:
    df1 = pl.DataFrame({"a": [1, 2], "b": [3, 4]})
    df2 = pl.DataFrame({"a": [5, 6], "c": [7, 8]})
    df3 = pl.DataFrame({"b": [9, 10], "c": [11, 12]})

    result = pl.concat([df1, df2, df3], how="diagonal")
    expected = pl.DataFrame(
        {
            "a": [1, 2, 5, 6, None, None],
            "b": [3, 4, None, None, 9, 10],
            "c": [None, None, 7, 8, 11, 12],
        }
    )
    assert_frame_equal(result, expected)


def test_unique_on_list_df() -> None:
    assert pl.DataFrame(
        {"a": [1, 2, 3, 4, 4], "b": [[1, 1], [2], [3], [4, 4], [4, 4]]}
    ).unique(maintain_order=True).to_dict(as_series=False) == {
        "a": [1, 2, 3, 4],
        "b": [[1, 1], [2], [3], [4, 4]],
    }


def test_unique_with_null() -> None:
    df = pl.DataFrame(
        {
            "a": [1, 1, 2, 2, 3, 4],
            "b": ["a", "a", "b", "b", "c", "c"],
            "c": [None, None, None, None, None, None],
        }
    )
    expected_df = pl.DataFrame(
        {
            "a": [1, 2, 3, 4],
            "b": ["a", "b", "c", "c"],
            "c": [None, None, None, None],
        }
    )
    assert_frame_equal(df.unique(maintain_order=True), expected_df)


def test_unique_keep_none_24260() -> None:
    data = pl.DataFrame({"a": [1, 3, 2], "b": [4, 4, 6]})
    out = data.unique(subset="b", keep="none")
    assert_frame_equal(out, pl.DataFrame({"a": [2], "b": [6]}))


def expr_min_example() -> None:
    """
    >>> df = pl.DataFrame({"a": [-1.0, float("nan"), 1.0]})
    >>> df.select(pl.col("a").min())
    shape: (1, 1)
    ┌──────┐
    │ a    │
    │ ---  │
    │ f64  │
    ╞══════╡
    │ -1.0 │
    └──────┘
    """


def expr_max_example() -> None:
    """
    >>> df = pl.DataFrame({"a": [-1.0, float("nan"), 1.0]})
    >>> df.select(pl.col("a").max())
    shape: (1, 1)
    ┌─────┐
    │ a   │
    │ --- │
    │ f64 │
    ╞═════╡
    │ 1.0 │
    └─────┘
    """


def test_nan_inf_aggregation() -> None:
    nan = float("nan")
    inf = float("inf")
    groups = [
        "both nan",
        "nan and 5",
        "nan and null",
        "both none",
        "both inf",
        "inf and null",
    ]
    df = pl.DataFrame(
        {
            "group": [group for group in groups for _ in range(2)],
            "value": [
                nan,
                nan,
                nan,
                5.0,
                nan,
                None,
                None,
                None,
                inf,
                inf,
                inf,
                None,
            ],
        }
    )

    assert_frame_equal(
        df.group_by("group", maintain_order=True).agg(
            min=pl.col("value").min(),
            max=pl.col("value").max(),
            mean=pl.col("value").mean(),
        ),
        pl.DataFrame(
            {
                "group": groups,
                "min": [nan, 5.0, nan, None, inf, inf],
                "max": [nan, 5.0, nan, None, inf, inf],
                "mean": [nan, nan, nan, None, inf, inf],
            }
        ),
    )


def expr_first_example() -> None:
    """
    >>> df = pl.DataFrame({"a": [None, 1, 2]})
    >>> df.select(pl.col("a").first())
    shape: (1, 1)
    ┌──────┐
    │ a    │
    │ ---  │
    │ i64  │
    ╞══════╡
    │ null │
    └──────┘
    >>> df.select(pl.col("a").first(ignore_nulls=True))
    shape: (1, 1)
    ┌─────┐
    │ a   │
    │ --- │
    │ i64 │
    ╞═════╡
    │ 1   │
    └─────┘
    """


def expr_last_example() -> None:
    """
    >>> df = pl.DataFrame({"a": [1, 3, 2]})
    >>> df.select(pl.col("a").last())
    shape: (1, 1)
    ┌─────┐
    │ a   │
    │ --- │
    │ i64 │
    ╞═════╡
    │ 2   │
    └─────┘
    """


def test_agg_first_last_non_null_25405() -> None:
    df = pl.DataFrame(
        {
            "a": [1, 1, 1, 1, 2, 2, 2, 2, 2],
            "b": [1, 2, 3, None, None, 4, 5, 6, None],
        }
    )

    # first
    result = df.group_by("a", maintain_order=True).agg(
        pl.col("b").first(ignore_nulls=True)
    )
    expected = pl.DataFrame(
        {
            "a": [1, 2],
            "b": [1, 4],
        }
    )
    assert_frame_equal(result, expected)

    # last
    result = df.group_by("a", maintain_order=True).agg(
        pl.col("b").last(ignore_nulls=True)
    )
    expected = pl.DataFrame(
        {
            "a": [1, 2],
            "b": [3, 6],
        }
    )
    assert_frame_equal(result, expected)


def test_expr_n_unique_example() -> None:
    df = pl.DataFrame({"x": [1, 1, 2, 2, 3], "y": [1, 1, 1, None, None]})
    assert df.select(
        pl.col("x").n_unique().alias("x_unique"),
        pl.col("y").n_unique().alias("y_unique"),
    ).to_dict(as_series=False) == {"x_unique": [3], "y_unique": [2]}


def test_group_by_agg_n_unique_floats() -> None:
    # tests proper dispatch
    df = pl.DataFrame({"a": [1, 1, 3], "b": [1.0, 2.0, 2.0]})

    out = df.group_by("a", maintain_order=True).agg([pl.col("b").n_unique()])
    assert out["b"].to_list() == [2, 1]


def expr_median_example() -> None:
    """
    >>> df = pl.DataFrame({"a": [-1, 0, 1]})
    >>> df.select(pl.col("a").median())
    shape: (1, 1)
    ┌─────┐
    │ a   │
    │ --- │
    │ f64 │
    ╞═════╡
    │ 0.0 │
    └─────┘
    """


def expr_quantile_example() -> None:
    """
    >>> df = pl.DataFrame({"a": [0, 1, 2, 3, 4, 5]})
    >>> df.select(pl.col("a").quantile(0.3))
    shape: (1, 1)
    ┌─────┐
    │ a   │
    │ --- │
    │ f64 │
    ╞═════╡
    │ 2.0 │
    └─────┘
    >>> df.select(pl.col("a").quantile(0.3, interpolation="higher"))
    shape: (1, 1)
    ┌─────┐
    │ a   │
    │ --- │
    │ f64 │
    ╞═════╡
    │ 2.0 │
    └─────┘
    >>> df.select(pl.col("a").quantile(0.3, interpolation="lower"))
    shape: (1, 1)
    ┌─────┐
    │ a   │
    │ --- │
    │ f64 │
    ╞═════╡
    │ 1.0 │
    └─────┘
    >>> df.select(pl.col("a").quantile(0.3, interpolation="midpoint"))
    shape: (1, 1)
    ┌─────┐
    │ a   │
    │ --- │
    │ f64 │
    ╞═════╡
    │ 1.5 │
    └─────┘
    >>> df.select(pl.col("a").quantile(0.3, interpolation="linear"))
    shape: (1, 1)
    ┌─────┐
    │ a   │
    │ --- │
    │ f64 │
    ╞═════╡
    │ 1.5 │
    └─────┘
    """


def test_quantile_list() -> None:
    df = pl.DataFrame({"a": [1.0, 2.0, 3.0]})
    expected = pl.DataFrame({"a": [[2.0]]})
    assert_frame_equal(
        df.select(pl.col("a").quantile([0.5], interpolation="linear")),
        expected,
    )


@pytest.fixture
def quantile_group_frame() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "a": [1, 2, 3, 4, 5],
            "b": ["a", "a", "b", "b", "b"],
            "c": [None, 1, None, 1, None],
        }
    )


def test_group_by_shorthand_median(quantile_group_frame: pl.DataFrame) -> None:
    gb = quantile_group_frame.group_by("b", maintain_order=True)
    result = gb.median()
    assert result.rows() == [("a", 1.5, 1.0), ("b", 4.0, 1.0)]


def test_group_by_shorthand_quantile(
    quantile_group_frame: pl.DataFrame,
) -> None:
    result = quantile_group_frame.group_by("b", maintain_order=True).quantile(
        0.5
    )
    expected = [("a", 2.0, 1.0), ("b", 4.0, 1.0)]
    assert result.rows() == expected


def expr_std_example() -> None:
    """
    >>> df = pl.DataFrame({"a": [-1, 0, 1]})
    >>> df.select(pl.col("a").std())
    shape: (1, 1)
    ┌─────┐
    │ a   │
    │ --- │
    │ f64 │
    ╞═════╡
    │ 1.0 │
    └─────┘
    """


def expr_var_example() -> None:
    """
    >>> df = pl.DataFrame({"a": [-1, 0, 1]})
    >>> df.select(pl.col("a").var())
    shape: (1, 1)
    ┌─────┐
    │ a   │
    │ --- │
    │ f64 │
    ╞═════╡
    │ 1.0 │
    └─────┘
    """


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        (
            [None, 5.0, float("nan"), float("inf")],
            [None, 0.0, float("nan"), float("nan")],
        ),
        ([None, 5, None, 7], [None, 0.0, None, 0.0]),
    ],
)
def test_group_by_single_value_var_std_30712(
    values: list[int | float | None], expected: list[float | None]
) -> None:
    df = pl.DataFrame({"g": [1, 2, 3, 4], "x": values}).sort("g")
    out = df.group_by("g", maintain_order=True).agg(
        v=pl.col("x").var(ddof=0), s=pl.col("x").std(ddof=0)
    )
    expected_df = pl.DataFrame(
        {"g": [1, 2, 3, 4], "v": expected, "s": expected}
    )
    assert_frame_equal(out, expected_df)


def expr_any_example() -> None:
    """
    >>> df = pl.DataFrame(
    ...     {
    ...         "a": [True, False],
    ...         "b": [False, False],
    ...         "c": [None, False],
    ...     }
    ... )
    >>> columns = [pl.col(name) for name in ("a", "b", "c")]
    >>> df.select(*(col.any() for col in columns))
    shape: (1, 3)
    ┌──────┬───────┬───────┐
    │ a    ┆ b     ┆ c     │
    │ ---  ┆ ---   ┆ ---   │
    │ bool ┆ bool  ┆ bool  │
    ╞══════╪═══════╪═══════╡
    │ true ┆ false ┆ false │
    └──────┴───────┴───────┘

    Enable Kleene logic by setting `ignore_nulls=False`.

    >>> df.select(*(col.any(ignore_nulls=False) for col in columns))
    shape: (1, 3)
    ┌──────┬───────┬──────┐
    │ a    ┆ b     ┆ c    │
    │ ---  ┆ ---   ┆ ---  │
    │ bool ┆ bool  ┆ bool │
    ╞══════╪═══════╪══════╡
    │ true ┆ false ┆ null │
    └──────┴───────┴──────┘
    """


def expr_all_example() -> None:
    """
    >>> df = pl.DataFrame(
    ...     {
    ...         "a": [True, True],
    ...         "b": [False, True],
    ...         "c": [None, True],
    ...     }
    ... )
    >>> columns = [pl.col(name) for name in ("a", "b", "c")]
    >>> df.select(*(col.all() for col in columns))
    shape: (1, 3)
    ┌──────┬───────┬──────┐
    │ a    ┆ b     ┆ c    │
    │ ---  ┆ ---   ┆ ---  │
    │ bool ┆ bool  ┆ bool │
    ╞══════╪═══════╪══════╡
    │ true ┆ false ┆ true │
    └──────┴───────┴──────┘

    Enable Kleene logic by setting `ignore_nulls=False`.

    >>> df.select(*(col.all(ignore_nulls=False) for col in columns))
    shape: (1, 3)
    ┌──────┬───────┬──────┐
    │ a    ┆ b     ┆ c    │
    │ ---  ┆ ---   ┆ ---  │
    │ bool ┆ bool  ┆ bool │
    ╞══════╪═══════╪══════╡
    │ true ┆ false ┆ null │
    └──────┴───────┴──────┘
    """


@pytest.mark.parametrize("method", ["any", "all"])
@pytest.mark.parametrize("ignore_nulls", [True, False])
def test_group_by_any_all(method: str, ignore_nulls: bool) -> None:
    combinations = [
        [True, None],
        [None, None],
        [False, None],
        [True, True],
        [False, False],
        [True, False],
    ]

    names = [f"x{i}" for i in range(len(combinations))]
    df = pl.DataFrame(
        {"g": [1, 1], **dict(zip(names, combinations, strict=True))}
    )
    expressions = [
        getattr(pl.col(name), method)(ignore_nulls=ignore_nulls)
        for name in names
    ]
    assert len(df.select(expressions).schema) == len(combinations)
    assert_frame_equal(
        df.select(expressions),
        df.group_by("g").agg(expressions).select(names),
    )
