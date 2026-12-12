import runpy
import sys
from importlib import import_module
from math import isnan
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


def test_grouped_quantile_list_errors_match_polars(piko, polars):
    for api, error in (
        (piko, TypeError),
        (polars, polars.exceptions.SchemaError),
    ):
        frame = api.DataFrame({"g": [1, 1], "x": [2, None]})
        x = api.col("x")
        for source in (x, x.abs(), x.drop_nulls()):
            expr = source.quantile([0.5])
            with pytest.raises(error):
                frame.group_by("g").agg(expr)
            with pytest.raises(error):
                frame.select(expr.over("g"))
            empty = frame.head(0).select(expr.over("g"))
            assert empty.schema == {"x": api.List(api.Float64)}


def test_partial_centered_windows_match_polars(piko, polars):
    def reduced(api, window, minimum):
        frame = api.DataFrame({"n": [None, 5, 5, -2, None, 8, 1]})
        settings = {"min_samples": minimum, "center": True}
        n = api.col("n")
        return frame.select(
            lo=n.rolling_min(window, **settings),
            hi=n.rolling_max(window, **settings),
            avg=n.rolling_mean(window, **settings),
            total=n.rolling_sum(window, **settings),
        ).rows()

    for window in (1, 2, 5, 6, 12):
        for minimum in (0, 1, window):
            assert reduced(piko, window, minimum) == reduced(
                polars, window, minimum
            )


@pytest.fixture
def polars():
    return import_module("polars")


@pytest.mark.parametrize(
    "path",
    sorted(
        path for path in EXAMPLES.glob("*.py") if path.name != "__init__.py"
    ),
    ids=lambda path: path.stem,
)
def test_agent_workflow_matches_polars(path, piko, polars, monkeypatch):
    actual = runpy.run_path(str(path), run_name="__main__")["result"]

    # Run the same script with its Piko import resolving to Polars.
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, "piko", polars)
        expected = runpy.run_path(str(path), run_name="__main__")["result"]

    assert isinstance(actual, piko.DataFrame)
    assert isinstance(expected, polars.DataFrame)

    assert list(actual.schema) == expected.columns
    assert actual.rows() == expected.rows()


def test_polars_top_scores(piko, polars):
    def top_scores(api):
        frame = api.DataFrame(
            {
                "name": ["Ada", "Lin", "Sam", "Pat", "Kai"],
                "score": [5, None, 10, 8, 3],
            }
        )
        return (
            frame.with_columns((api.col("score") * 2 + 1).alias("points"))
            .filter(api.col("points").lt(21) & ~api.col("score").is_null())
            .select("name", "points")
            .sort("points", descending=True)
            .head(2)
            .to_dicts()
        )

    assert top_scores(piko) == top_scores(polars)


def test_expression_arithmetic_pipeline_matches_polars(piko, polars):
    def selected(api):
        orders = api.DataFrame(
            {
                "id": ["a", None, "c"],
                "units": [7, -7, 4],
                "bonus": [True, False, True],
            }
        )
        units, bonus = api.col("units"), api.col("bonus")
        result = orders.with_columns(
            order=api.col("id") + "-line",
            total=units + bonus,
        ).select(
            "order",
            packages=api.col("total") // 3,
            remainder=api.col("total") % 3,
        )
        return result.filter(api.col("order").ne_missing("a-line")).rows()

    assert selected(piko) == selected(polars)


def test_dataframe_constructor_pipeline_matches_polars(piko, polars):
    def imported_orders(api):
        order_schema = {"order": api.Int64, "total": api.Float64}
        empty = api.DataFrame(schema=order_schema)
        first = api.DataFrame(
            [(2, 18), (3, 21)],
            schema=list(order_schema),
            schema_overrides={"total": api.Float64},
            orient="row",
        )
        second = api.DataFrame(
            {"order": range(4, 6), "total": (n for n in [22, 24])},
            schema_overrides={"total": api.Float64},
        )
        frame = api.concat([empty, first, second])
        return (
            frame.columns,
            frame.rows(),
            frame.dtypes == list(order_schema.values()),
        )

    assert imported_orders(piko) == imported_orders(polars)


@pytest.mark.parametrize("adjustment", [None, 1])
def test_range_join_matches_polars(piko, polars, adjustment):
    def joined(api):
        readings = api.DataFrame({"reading": [6.0, 2.0, 4.0, 2.0, None, 7.0]})
        bands = api.DataFrame(
            {
                "lower": [2.0, 2.0, 4.0, 5.0, None],
                "upper": [4.0, 2.0, 7.0, 1.0, 8.0],
            }
        )
        lower = api.col("lower")
        if adjustment is not None:
            lower = lower + adjustment
        predicate = api.col("reading").is_between(
            lower, api.col("upper"), closed="right"
        )
        return (
            readings.join_where(bands, predicate)
            .sort("reading", "lower")
            .rows()
        )

    assert joined(piko) == joined(polars)


def test_polars_grouped_scores(piko, polars):
    def grouped_scores(api):
        frame = api.DataFrame(
            {"team": ["b", "a", "b", "b", "c"], "score": [2, 4, 8, None, None]}
        )
        # Polars can return groups in any order by default.
        return (
            frame.group_by("team")
            .agg(total=api.col("score").sum(), average=api.col("score").mean())
            .sort("team")
            .to_dicts()
        )

    assert grouped_scores(piko) == grouped_scores(polars)


def test_grouped_literal_counts_after_sorting_list_records(piko, polars):
    def summarize(api):
        frame = api.from_dicts(
            [{"key": [1]}, {"key": [None]}, {"key": [1]}, {"key": []}]
        )
        return (
            frame.group_by("key")
            .agg(rows=api.len(), literal=api.lit(1).count())
            .sort("key")
            .rows()
        )

    assert summarize(piko) == summarize(polars)


def test_polars_full_and_empty_exports(piko, polars):
    columns = {"a": list(range(150))}
    actual = piko.DataFrame(columns)
    expected = polars.DataFrame(columns)

    assert actual.to_dicts() == expected.to_dicts()
    assert actual.head(0).to_dicts() == expected.head(0).to_dicts()


def test_typed_text_ingestion_pipeline_matches_polars(piko, polars):
    def joined(api):
        orders = api.read_csv(
            b"code,amount,region\n1,NA,north\n2,11,south\n3,15,south\n",
            columns=["code", "amount"],
            null_values={"amount": "NA"},
            n_rows=2,
        )
        dates = api.read_ndjson(
            b'{"code":1,"day":"2026-12-10","skip":true}\n'
            b'{"code":2,"day":"2026-12-11","skip":false}\n',
            schema={"code": api.Int64, "day": api.Date},
        )
        return orders.join(dates, on="code").sort("code").rows()

    assert joined(piko) == joined(polars)


def test_csv_large_identifiers_remain_distinct(piko, polars):
    data = b"id\n9223372036854775808\n9223372036854775809\n"

    def joined_keys(api):
        frame = api.read_csv(data).cast({"id": api.String})
        return frame.join(frame, on="id").sort("id").rows()

    assert (
        joined_keys(piko)
        == joined_keys(polars)
        == [
            ("9223372036854775808",),
            ("9223372036854775809",),
        ]
    )


def test_datetime_casts_use_microseconds_from_the_epoch(piko, polars):
    def convert(api):
        frame = api.DataFrame({"n": [-1, 0, 1, 86_400_000_000, None]})
        return frame.select(api.col("n").cast(api.Datetime, strict=False))

    assert convert(piko).rows() == convert(polars).rows()


def test_named_bounds_preserve_nullable_masks(piko, polars):
    def masks(api):
        frame = api.DataFrame({"x": [None, 1, 3, 5], "lo": [1, 1, None, 2]})
        return frame.select(
            missing=api.col("x").is_between(None, 3),
            bounded=api.col("x").is_between("lo", 3, closed="right"),
        ).rows()

    assert masks(piko) == masks(polars)


def test_nested_cast_and_shift_keep_valid_values(piko, polars):
    def result(api):
        frame = api.DataFrame(
            {"units": [["2", "bad", "4"], None, ["5"]], "n": [1, 2, 4]}
        )
        n = api.col("n")
        return frame.select(
            units=api.col("units")
            .cast(api.List(api.Int64), strict=False)
            .list.sum(),
            baseline=n.shift(fill_value=n.mean()),
        ).rows()

    assert (
        result(piko) == result(polars) == [(6, 7 / 3), (None, 1.0), (5, 2.0)]
    )


def test_float_predicates_match_polars_for_every_pair(piko, polars):
    domain = [
        None,
        float("-inf"),
        -1.5,
        -0.0,
        0.0,
        1.5,
        float("inf"),
        float("nan"),
    ]
    pairs = [(left, right) for left in domain for right in domain]

    def predicates(api):
        frame = api.DataFrame(
            {
                "left": [left for left, _ in pairs],
                "right": [right for _, right in pairs],
            }
        )
        left, right = api.col("left"), api.col("right")
        return frame.select(
            [
                getattr(left, op)(right).alias(op)
                for op in ("eq", "ne", "lt", "le", "gt", "ge")
            ]
        ).to_dicts()

    assert predicates(piko) == predicates(polars)


@pytest.mark.parametrize("how", ["inner", "left", "right", "full"])
@pytest.mark.parametrize("order", ["left_right", "right_left"])
@pytest.mark.parametrize("nulls_equal", [False, True])
def test_ordered_many_to_many_composite_join(
    piko, polars, how, order, nulls_equal
):
    def joined(api):
        left = api.DataFrame(
            {
                "key": [1, None, 1, 2, 1],
                "part": ["a", "b", "a", None, "c"],
                "left_id": list(range(5)),
            }
        )
        right = api.DataFrame(
            {
                "key": [2, 1, None, 1, 3],
                "part": [None, "a", "b", "a", "c"],
                "right_id": list(range(5)),
            }
        )
        return left.join(
            right,
            on=["key", "part"],
            how=how,
            maintain_order=order,
            nulls_equal=nulls_equal,
        ).to_dicts()

    assert joined(piko) == joined(polars)


def test_polars_select_existing_columns_and_aliases(piko, polars):
    def project(api, height):
        frame = api.DataFrame({"id": [1, 2], "tags": [["a"], None]})
        tags = api.col("tags")
        result = frame.head(height).select(
            tags.alias("labels"), "id", tags, (api.col("id") + 1).alias("next")
        )
        return list(result.schema.items()), result.rows()

    for height in (0, 2):
        piko_schema, piko_rows = project(piko, height)
        polars_schema, polars_rows = project(polars, height)
        assert piko_schema == [
            (name, str(dtype)) for name, dtype in polars_schema
        ]
        assert piko_rows == polars_rows


@pytest.mark.parametrize("strategy", ["backward", "forward", "nearest"])
@pytest.mark.parametrize("exact", [True, False])
@pytest.mark.parametrize("tolerance", [None, 2])
def test_asof_duplicate_keys_and_null_partitions(
    piko, polars, strategy, exact, tolerance
):
    def join(api):
        left = api.DataFrame(
            {
                "t": [None, 1, 2, 4, 6, 9, 15, 2, 6],
                "g": ["a"] * 7 + [None, "b"],
            }
        )
        right = api.DataFrame(
            {
                "t": [2, 2, 6, 6, 10, 2],
                "g": ["a"] * 5 + [None],
                "quote": list(range(6)),
            }
        )
        return left.join_asof(
            right,
            on="t",
            by="g",
            strategy=strategy,
            tolerance=tolerance,
            allow_exact_matches=exact,
            check_sortedness=False,
        ).rows()

    assert join(piko) == join(polars)


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ({"a": [1, 2], "b": [0.5, None]}, {"b": [4.5], "a": [2]}),
        ({"a": ["x", None]}, {"q": [True, False], "s": [1, 2]}),
        ({"x": [1]}, {"y": [2, 3, 4]}),
        ({"x": []}, {"y": [2, 3]}),
        ({"x": [[1, 2], None]}, {"y": [[0.5, None], []]}),
    ],
)
def test_positional_dataframe_addition(piko, polars, left, right):
    actual = piko.DataFrame(left) + piko.DataFrame(right)
    expected = polars.DataFrame(left) + polars.DataFrame(right)
    assert list(actual.schema.items()) == [
        (name, str(dtype)) for name, dtype in expected.schema.items()
    ]
    assert actual.rows() == expected.rows()


def test_python_frame_and_series_protocols(pk):
    frame = pk.DataFrame(
        {"first": [1, 2], "second": [3, None], "third": [4, 5]}
    )
    assert len(frame) == 2
    assert list(frame["second"]) == [3, None]
    assert frame[:, "second":"third"].rows() == [(3, 4), (None, 5)]


@pytest.mark.parametrize(
    "operation", ["sub", "mul", "truediv", "floordiv", "mod"]
)
def test_frame_arithmetic_result_schema(piko, polars, operation):
    def compute(api):
        left = api.DataFrame({"a": [1, None, -5], "b": [0.5, 1.5, None]})
        right = api.DataFrame({"b": [2, 1, 2], "a": [0.25, 0.5, 1.0]})
        return getattr(left, "__" + operation + "__")(right)

    actual = compute(piko)
    expected = compute(polars)
    assert actual.rows() == expected.rows()
    assert list(actual.schema.items()) == [
        (name, str(dtype)) for name, dtype in expected.schema.items()
    ]


@pytest.mark.parametrize("fmt", ["csv", "json", "ndjson"])
def test_text_writers_export_utf8_paths(piko, polars, tmp_path, fmt):
    columns = {"team": ["Île", "東京"], "n": [2, None]}
    expected = [("Île", 2), ("東京", None)]
    for api in (piko, polars):
        destination = tmp_path / f"{api.__name__}.{fmt}"
        frame = api.DataFrame(columns)
        assert getattr(frame, f"write_{fmt}")(destination) is None
        assert "東京" in destination.read_text(encoding="utf-8")
        for reader in (piko, polars):
            assert (
                getattr(reader, f"read_{fmt}")(destination).rows() == expected
            )


@pytest.mark.parametrize("op", ["eq", "ne", "lt", "le", "gt", "ge"])
def test_series_operator_filters_rows_with_nulls_and_nan(piko, polars, op):
    def compute(api):
        frame = api.DataFrame(
            {"x": [float("nan"), 1.0, None, -1.0], "row": [0, 1, 2, 3]}
        )
        mask = getattr(frame["x"], "__" + op + "__")(api.Series([1.0]))
        return mask.to_list(), frame.filter(mask)["row"].to_list()

    assert compute(piko) == compute(polars)


def test_selectors_and_mixed_filters_match_polars(piko, polars):
    def compute(api):
        orders = api.DataFrame(
            {
                "id": [0, 1, 2, 3, 4],
                "value": [10, 5, None, 2, 1],
                "paid": [True, False, True, None, True],
            }
        )
        selected = orders.select(api.col(["value", "id"]), "paid")
        filtered = selected.filter(selected["paid"], api.col("value").ge(5))
        return selected.columns, filtered.select(api.col("*")).rows()

    assert compute(piko) == compute(polars)


@pytest.mark.parametrize("ignore", [True, False])
def test_horizontal_reductions_schema_and_values(piko, polars, ignore):
    def compute(api):
        data = api.DataFrame(
            {
                "first": [1, None, None, 5],
                "second": [2.5, None, 3.5, None],
                "flag": [True, None, True, False],
            }
        )
        result = data.select(
            total=api.sum_horizontal(api.col("*"), ignore_nulls=ignore),
            mean=api.mean_horizontal(
                ["first", "second", "flag"], ignore_nulls=ignore
            ),
        )
        return [
            (name, str(dtype)) for name, dtype in result.schema.items()
        ], result.rows()

    assert compute(piko) == compute(polars)


@pytest.mark.parametrize("how", ["horizontal", "horizontal_extend"])
def test_horizontal_concat_matches_polars(piko, polars, how):
    def compute(api):
        frames = [
            api.DataFrame({"a": [1, 2]}),
            api.DataFrame({"b": [["x"], []]}),
        ]
        if how == "horizontal_extend":
            frames[1] = frames[1].head(1)
        result = api.concat(frames, how=how)
        return result.columns, result.rows()

    assert compute(piko) == compute(polars)


@pytest.mark.parametrize(
    "strategy", ["forward", "backward", "min", "max", "mean", "zero", "one"]
)
def test_fill_strategies_match_polars(piko, polars, strategy):
    def compute(api):
        data = api.DataFrame({"x": [None, -4, None, None, 1, None]})
        result = data.select(api.col("x").fill_null(strategy=strategy))
        return result.rows(), str(result.schema["x"])

    assert compute(piko) == compute(polars)


def test_replace_matches_polars_for_nan_and_null_keys(piko, polars):
    def compute(api):
        data = api.DataFrame({"x": [float("nan"), None, 1.0, 4.0]})
        result = data.select(
            clean=api.col("x").replace({float("nan"): 0.0, None: -1.0}),
            label=api.col("x").replace_strict(
                {1.0: "one", float("nan"): "missing"}, default="other"
            ),
        )
        return result.rows(), [str(dtype) for dtype in result.schema.values()]

    assert compute(piko) == compute(polars)


@pytest.mark.parametrize("offset", [-2, -1, 0, 1, 2])
def test_positional_changes_match_polars(piko, polars, offset):
    def compute(api):
        data = api.Series("x", [None, 3, None, 5, 0, 0, -4, 2, None])
        outputs = (
            data.diff(offset),
            data.diff(offset, null_behavior="drop"),
            data.pct_change(offset),
        )
        return [
            (
                str(values.dtype),
                [
                    repr(v) if isinstance(v, float) and isnan(v) else v
                    for v in values.to_list()
                ],
            )
            for values in outputs
        ]

    assert compute(piko) == compute(polars)


@pytest.mark.parametrize("operation", ["sum", "min", "max", "mean", "std"])
@pytest.mark.parametrize("centre", [True, False])
def test_rolling_numeric_windows_match_polars(piko, polars, operation, centre):
    def compute(api):
        data = api.Series(
            "x", [None, 5.0, None, 8.0, float("nan"), 2.0, -1.0, None]
        )
        result = getattr(data, "rolling_" + operation)(
            4, min_samples=1, center=centre
        )
        return str(result.dtype), [
            "NaN"
            if isinstance(value, float) and isnan(value)
            else round(value, 12)
            if isinstance(value, float)
            else value
            for value in result.to_list()
        ]

    assert compute(piko) == compute(polars)


@pytest.mark.parametrize("every", ["3h", "2d", "2w", "5mo", "3y"])
def test_temporal_buckets_match_polars(piko, polars, every):
    from datetime import datetime

    def compute(api):
        data = api.DataFrame(
            {
                "ts": [
                    datetime(1969, 12, 31, 17, 15),
                    datetime(2025, 2, 28, 21, 54),
                    None,
                ]
            }
        )
        return data.select(api.col("ts").dt.truncate(every)).rows()

    assert compute(piko) == compute(polars)


@pytest.mark.parametrize("closed", ["left", "right", "both", "none"])
@pytest.mark.parametrize("label", ["left", "right", "datapoint"])
def test_overlapping_dynamic_groups_match_polars(piko, polars, closed, label):
    from datetime import date

    def compute(api):
        data = api.DataFrame(
            {
                "d": [date(2025, 1, day) for day in [1, 2, 3, 7, 15]],
                "x": [1, 2, 4, 8, 16],
            }
        )
        return (
            data.group_by_dynamic(
                "d",
                every="1d",
                period="4d",
                closed=closed,
                label=label,
                include_boundaries=True,
            )
            .agg(api.col("x"))
            .rows()
        )

    assert compute(piko) == compute(polars)


@pytest.mark.parametrize("closed", ["left", "right", "both", "none"])
@pytest.mark.parametrize("offset", [None, "0d", "-2d"])
def test_time_rolling_boundaries_match_polars(piko, polars, closed, offset):
    from datetime import date

    def compute(api):
        data = api.DataFrame(
            {
                "d": [date(2025, 1, day) for day in [1, 1, 3, 5, 8]],
                "x": [1, 2, 4, 8, 16],
            }
        )
        return (
            data.rolling("d", period="3d", closed=closed, offset=offset)
            .agg(api.col("x"))
            .rows()
        )

    assert compute(piko) == compute(polars)


@pytest.mark.parametrize(
    ("every", "start_by", "offset"),
    [
        ("2w", "sunday", "1d"),
        ("1mo", "datapoint", "-5d"),
        ("1mo", "window", "3d"),
    ],
)
def test_dynamic_anchors_match_polars(piko, polars, every, start_by, offset):
    from datetime import date

    def compute(api):
        data = api.DataFrame(
            {
                "d": [
                    date(2025, 1, 29),
                    date(2025, 1, 31),
                    date(2025, 2, 28),
                    date(2025, 3, 29),
                    date(2025, 3, 31),
                    date(2025, 4, 30),
                ],
                "x": [1, 2, 3, 4, 5, 6],
            }
        )
        return (
            data.group_by_dynamic(
                "d",
                every=every,
                start_by=start_by,
                offset=offset,
                include_boundaries=True,
            )
            .agg(api.col("x"))
            .rows()
        )

    assert compute(piko) == compute(polars)


def test_nested_list_explode_and_struct_projection_match_polars(piko, polars):
    def compute(api):
        data = api.from_dicts(
            [
                {
                    "g": "a",
                    "rows": [{"x": 1, "y": True}, None, {"x": 2, "y": False}],
                },
                {"g": "b", "rows": []},
                {"g": "c", "rows": None},
            ]
        )
        result = data.explode("rows").unnest("rows")
        return (
            list(result.columns),
            result.rows(),
            result.select(api.struct("x", "y")).to_dicts(),
        )

    assert compute(piko) == compute(polars)


def test_list_expressions_read_row_context_like_polars(piko, polars):
    def selected(api):
        batches = api.DataFrame(
            {
                "team": ["a", "b", "a", "b"],
                "items": [
                    [{"quantity": 3}, {"quantity": 1}],
                    [],
                    None,
                    [{"quantity": 8}],
                ],
                "minimum": [2, 5, 1, 5],
                "multiplier": [10, 4, 20, 2],
            }
        )
        item = api.element()
        quantity = item.struct.field("quantity")
        kept = api.col("items").list.filter(quantity.ge(api.col("minimum")))
        return (
            batches.with_columns(kept=kept)
            .group_by("team", maintain_order=True)
            .agg(
                adjusted=api.col("kept").list.eval(
                    quantity * api.col("multiplier")
                )
            )
            .rows()
        )

    assert selected(piko) == selected(polars)


def test_json_unsigned_ids_as_text(pk):
    digits = "18446744073709551615"
    record = ('{"id":' + digits + ',"ids":[' + digits + "]}").encode()
    schema = {"id": pk.String, "ids": pk.List(pk.String)}
    for frame in (
        pk.read_json(b"[" + record + b"]", schema=schema),
        pk.read_ndjson(record, schema=schema),
    ):
        assert frame.rows() == [(digits, [digits])]


def test_ndjson_nested_projection_matches_polars(piko, polars):
    raw = b'{"group":"a","events":[{"units":1},{"units":2}]}\n{"group":"b","events":[{"units":3}]}\n'

    def compute(api):
        data = api.read_ndjson(raw)
        output = data.explode("events").unnest("events")
        return output.write_ndjson(), output.rows()

    assert compute(piko) == compute(polars)


def test_nested_lists_eval_and_filter_match_polars(piko, polars):
    def compute(api):
        data = api.from_dicts(
            [
                {
                    "items": [
                        {"sku": "a", "price": 2.5, "quantity": 2},
                        {"sku": "b", "price": 1.0, "quantity": 0},
                    ]
                },
                {"items": []},
                {"items": None},
            ]
        )
        item = api.element()
        units = item.struct.field("quantity")
        price = item.struct.field("price")
        return data.select(
            active=api.col("items").list.filter(units.gt(0)),
            amounts=api.col("items").list.eval(units * price),
        ).rows()

    assert compute(piko) == compute(polars)


@pytest.mark.parametrize("how", ["inner", "left", "right", "full"])
@pytest.mark.parametrize("coalesce", [None, True, False])
def test_join_column_coalescing_matches_polars(piko, polars, how, coalesce):
    def compute(api):
        left = api.DataFrame({"id": [1, 2, 2], "qty": [4, 5, 7]})
        right = api.DataFrame({"key": [2, 3], "qty": [10, 20]})
        result = left.join(
            right,
            left_on="id",
            right_on="key",
            how=how,
            coalesce=coalesce,
            maintain_order="left_right",
        )
        return result.columns, result.rows()

    assert compute(piko) == compute(polars)


@pytest.mark.parametrize(
    "how", ["inner", "left", "right", "full", "semi", "anti"]
)
def test_join_computed_composite_keys_match_polars(piko, polars, how):
    def compute(api):
        left = api.DataFrame(
            {"id": [1, 2, 3], "region": ["DE", "DE", "GB"], "v": [0, 10, 20]}
        )
        right = api.DataFrame(
            {"id": [2, 3, 4], "region": ["DE", "GB", "GB"], "v": [1, 2, 3]}
        )
        result = left.join(
            right,
            left_on=[api.col("id") + 1, "region"],
            right_on=["id", "region"],
            how=how,
            maintain_order="left_right",
        )
        return result.columns, result.rows()

    assert compute(piko) == compute(polars)


@pytest.mark.parametrize("strategy", ["backward", "forward", "nearest"])
@pytest.mark.parametrize("tolerance", ["36h", "-2d", 3])
def test_asof_temporal_windows_match_polars(piko, polars, strategy, tolerance):
    from datetime import date

    def compute(api):
        left = api.DataFrame(
            {"date": [date(2025, 1, d) for d in (1, 2, 6, 8, 12)]}
        )
        right = api.DataFrame(
            {"date": [date(2025, 1, d) for d in (2, 4, 9)], "v": [1, 3, 6]}
        )
        return left.join_asof(
            right,
            on="date",
            strategy=strategy,
            tolerance=tolerance,
            coalesce=False,
        ).rows()

    assert compute(piko) == compute(polars)


def test_nested_value_counts_and_distinct_masks_match_polars(piko, polars):
    def compute(api):
        data = api.from_dicts(
            [
                {"key": {"parts": [1, None]}, "x": 1},
                {"key": {"parts": [2]}, "x": 2},
                {"key": {"parts": [1, None]}, "x": 3},
                {"key": None, "x": 4},
            ]
        )
        result = data.select(api.col("key").value_counts(sort=True)).unnest(
            "key"
        )
        return {(str(key), count) for key, count in result.rows()}, data[
            "key"
        ].is_unique().to_list()

    assert compute(piko) == compute(polars)


@pytest.mark.parametrize("every", ["1d", "3d", "2w", "1mo"])
def test_upsample_and_time_interpolation_match_polars(piko, polars, every):
    from datetime import date

    def compute(api):
        data = api.DataFrame(
            {
                "t": [
                    date(2026, 1, 1),
                    date(2026, 1, 1),
                    date(2026, 1, 4),
                    date(2026, 2, 1),
                ],
                "x": [1, 3, 7, 10],
            }
        )
        result = data.upsample("t", every=every).with_columns(
            x=api.col("x").interpolate_by("t")
        )
        return result.schema.keys(), result.rows()

    piko_names, piko_rows = compute(piko)
    polars_names, polars_rows = compute(polars)
    assert list(piko_names) == list(polars_names)
    assert len(piko_rows) == len(polars_rows)
    for (a, x), (b, y) in zip(piko_rows, polars_rows):
        assert a == b
        assert x is None if y is None else x == pytest.approx(y)


def test_horizontal_composition_matches_polars(piko, polars):
    def compose(api):
        frame = api.DataFrame(
            {
                "primary": [1.5, None, float("nan"), None, -1.2e-5, 1e-6],
                "backup": [float("nan"), 2.0, None, None, None, 1.0],
                "flag": [True, None, False, None, True, False],
            }
        )
        numbers = api.all().exclude("flag")
        result = frame.select(
            first=api.coalesce(numbers),
            low=api.min_horizontal(numbers),
            high=api.max_horizontal(numbers),
            ready=api.all_horizontal("flag", "primary"),
            pending=api.any_horizontal("flag", "backup"),
            joined=api.concat_str(api.all(), separator="|", ignore_nulls=True),
            nullable=api.concat_str(api.all(), separator="|"),
        )

        def normalize(value):
            if isinstance(value, float) and isnan(value):
                return "NaN"
            return value

        return result.columns, [
            tuple(normalize(value) for value in row) for row in result.rows()
        ]

    assert compose(piko) == compose(polars)


def test_conditional_chains_match_polars(piko, polars):
    def categorize(api):
        frame = api.DataFrame(
            {
                "score": [85, 65, 50, None, 0],
                "grade": ["a", "a", "b", "b", "a"],
                "submitted": [True, True, True, False, None],
            }
        )
        score = api.col("score")
        category = (
            api.when(score > 60, grade="a")
            .then(api.lit("admit"))
            .when("submitted", score > 0)
            .then(score)
            .when(score == 0)
            .then(api.lit("zero"))
        )
        return frame.select(
            category,
            fallback=category.otherwise(api.lit("missing")),
            mixed=api.coalesce("score", "grade"),
        ).rows()

    assert categorize(piko) == categorize(polars)


def test_positional_selection_matches_polars(piko, polars):
    def select(api):
        frame = api.DataFrame(
            {
                "code": ["A", "B", "C", "D", "E"],
                "index": [3, 0, None, -8, -1],
            }
        )
        code = api.col("code")
        return (
            frame.gather("index", null_on_oob=True).rows(),
            frame.gather(api.lit(-1)).rows(),
            frame.select(code.get(api.col("index").first())).rows(),
            frame.select(code.gather(api.Series([3, -1, 0]))).rows(),
            frame.gather_every(3, 2).rows(),
            frame["code"].gather([0, None, 12], null_on_oob=True).to_list(),
        )

    assert select(piko) == select(polars)


def test_ranked_selection_matches_polars(piko, polars):
    def rank(api):
        frame = api.DataFrame(
            {"task": ["a", "b", "c", "d"], "score": [4.5, None, 0.5, 8.0]}
        )
        score = api.col("score")
        return (
            frame.top_k(8, by="score").rows(),
            frame.bottom_k(8, by="score").rows(),
            frame.select(api.col("task").top_k_by("score", 2)).rows(),
            frame.select(score.top_k(2).sort()).rows(),
            frame.select(score.bottom_k(2).sort()).rows(),
            frame.select(score.arg_sort(nulls_last=True)).rows(),
        )

    assert rank(piko) == rank(polars)


def test_aligned_concat_duplicate_keys_matches_polars(piko, polars):
    def align(api, how):
        left = api.DataFrame({"batch": [2, 2, None, 1], "id": [1, 2, 3, 4]})
        right = api.DataFrame(
            {"batch": [2, 2, None, 3], "value": [10, 11, 12, 13]}
        )
        frame = api.concat([left, right], how=how)
        return frame.columns, frame.rows()

    for mode in ("align_full", "align_inner", "align_left", "align_right"):
        assert align(piko, mode) == align(polars, mode)


def test_diagonal_relaxed_concat_matches_polars(piko, polars):
    def merge(api):
        older = api.DataFrame({"id": [1], "quantity": [1], "location": [17]})
        newer = api.DataFrame(
            {"quantity": [1.25, 2.5], "location": ["remote", None]}
        )
        result = api.concat([older, newer], how="diagonal_relaxed")
        return (
            result.columns,
            result.rows(),
            [str(dtype) for dtype in result.dtypes],
        )

    assert merge(piko) == merge(polars)


def test_eager_cleaning_matches_polars(piko, polars):
    def clean(api):
        data = api.DataFrame(
            {
                "qty": [None, None, 2, 4],
                "price": [None, float("nan"), 3.0, 5.0],
                "kind": ["sale", "note", None, "sale"],
            }
        )
        result = data.fill_nan(None).fill_null(2.5).fill_null("unknown")
        unaffected = data.select("qty", "price").fill_null(
            api.col("qty").mean()
        )
        return result.rows(), unaffected.fill_nan(-1.0).rows()

    assert clean(piko) == clean(polars)


def test_fold_keys_match_polars(piko, polars):
    from datetime import datetime
    from zoneinfo import ZoneInfo

    first = datetime(2025, 10, 26, 2, 30, tzinfo=ZoneInfo("Europe/Berlin"))

    def keyed(api):
        data = api.DataFrame(
            {"t": [first, first.replace(fold=1)], "v": [2, 3]}
        )
        groups = data.group_by("t", maintain_order=True).agg(
            api.col("v").sum()
        )
        return groups["v"].to_list(), data.join(data, on="t").height

    assert keyed(piko) == keyed(polars) == ([2, 3], 2)


def test_repeated_hour_difference_and_extrema_match_polars(piko, polars):
    from datetime import datetime, timedelta
    from zoneinfo import ZoneInfo

    start = datetime(2025, 10, 26, 2, 30, tzinfo=ZoneInfo("Europe/Berlin"))

    def reduce_times(api):
        frame = api.DataFrame({"t": [start.replace(fold=1), start]})
        t = api.col("t")
        return frame.select(
            span=t.max() - t.min(), change=t.diff().last()
        ).row(0)

    hour = timedelta(hours=1)
    assert reduce_times(piko) == reduce_times(polars) == (hour, -hour)


def test_durations_cross_dst_by_elapsed_time(pk):
    from datetime import datetime, timedelta
    from zoneinfo import ZoneInfo

    zone = ZoneInfo("Europe/Berlin")
    spring = datetime(2025, 3, 30, 1, 30, tzinfo=zone)
    autumn = datetime(2025, 10, 26, 2, 30, tzinfo=zone)
    hour = timedelta(hours=1)
    frame = pk.DataFrame(
        {
            "t": [spring, autumn, autumn.replace(fold=1)],
            "d": [hour, hour, hour * 0],
        }
    )
    t, d = pk.col("t"), pk.col("d")
    expected = [
        spring.replace(hour=3),
        autumn.replace(fold=1),
        autumn.replace(fold=1),
    ]

    for result in (
        frame.select(t + d).to_series(),
        frame.select(d + t).to_series(),
        frame["t"] + frame["d"],
    ):
        assert [v.isoformat() for v in result] == [
            v.isoformat() for v in expected
        ]
        assert [v.fold for v in result] == [0, 1, 1]

    grouped = frame.select(((t + d) - d).last()).item()
    assert grouped.isoformat() == autumn.replace(fold=1).isoformat()
    assert (
        frame.select(((t + d) - d).cast(pk.Int64)).rows()
        == frame.select(t.cast(pk.Int64)).rows()
    )


def test_ordered_window_mapping_matches_polars(piko, polars):
    def map_groups(api):
        data = api.DataFrame(
            {
                "group": ["x", "y", "x", "x", "y"],
                "time": [3, 2, 1, None, 1],
                "n": [4, 5, 1, None, 7],
            }
        )
        n = api.col("n")
        order = {"order_by": "time", "nulls_last": True}
        return (
            data.select(
                n.drop_nulls().over("group", mapping_strategy="join", **order)
            ).rows(),
            data.select(
                n.over("group", mapping_strategy="explode", **order)
            ).rows(),
            data.select(
                n.sum().over("group", mapping_strategy="explode")
            ).rows(),
        )

    assert map_groups(piko) == map_groups(polars)


def test_equality_flags_match_polars(piko, polars):
    def compare(api):
        left = api.Series("left", [1, None, 2])
        right = api.Series("right", [1.0, None, 2.0])
        frame = api.DataFrame({"n": [3], "present": [True]})
        return (
            left.equals(right),
            left.equals(right, check_dtypes=True),
            left.equals(right, check_names=True),
            left.equals(right, null_equal=False),
            frame.equals(api.DataFrame({"n": [3.0], "present": [1]})),
            frame.equals(api.DataFrame({"present": [True], "n": [3]})),
        )

    assert compare(piko) == compare(polars)


def test_concat_list_and_dynamic_list_access_match_polars(piko, polars):
    def collect(api):
        data = api.DataFrame(
            {
                "text": ["a", "b", "c"],
                "codes": [[2, 3], [], None],
                "offset": [1, -3, 0],
            }
        )
        codes = api.col("codes")
        return data.select(
            combined=api.concat_list(api.all().exclude("offset")),
            extended=codes.list.concat(api.lit([4, 5])),
            picked=codes.list.get("offset", null_on_oob=True),
            sliced=codes.list.slice("offset", 1),
        ).rows()

    assert collect(piko) == collect(polars)


def test_numeric_promotion_matrix(piko, polars):
    names = (
        "Int8",
        "Int16",
        "Int32",
        "Int64",
        "Int128",
        "UInt8",
        "UInt16",
        "UInt32",
        "UInt64",
        "UInt128",
        "Float16",
        "Float32",
        "Float64",
    )

    def project(api):
        frame = api.DataFrame(
            {name: [1, None, 3] for name in names},
            schema={name: getattr(api, name) for name in names},
        )
        result = frame.select(
            [
                (api.col(a) + api.col(b)).alias(a + b)
                for a in names
                for b in names
            ]
        )
        return [str(dtype) for dtype in result.dtypes], result.rows()

    assert project(piko) == project(polars)


def test_numeric_relaxed_concat_and_casts(piko, polars):
    def combine(api):
        left = api.DataFrame(
            {"n": [1], "f": [1.25]}, schema={"n": api.UInt32, "f": api.Float32}
        )
        right = api.DataFrame(
            {"n": [-1], "f": [1]}, schema={"n": api.Int16, "f": api.Int16}
        )
        result = api.concat([left, right], how="vertical_relaxed")
        result = result.with_columns(
            u=api.col("n").cast(api.UInt64, strict=False)
        )
        return [str(t) for t in result.dtypes], result.rows()

    assert combine(piko) == combine(polars)
