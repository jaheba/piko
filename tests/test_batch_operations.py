from tests._assertions import error_message


def test_column_validation_checks_values_after_dtype_is_inferred(piko):
    minimum = -(2**63)
    maximum = 2**63 - 1
    frame = piko.DataFrame(
        {
            "id": (None, minimum, None, maximum),
            "active": [None, True, None, False],
            "missing": [None] * 4,
        }
    )

    assert frame.schema == {
        "id": piko.Int64,
        "active": piko.Boolean,
        "missing": piko.Null,
    }
    assert frame.rows() == [
        (None, None, None),
        (minimum, True, None),
        (None, None, None),
        (maximum, False, None),
    ]

    assert "signed 64 bits" in error_message(
        OverflowError, lambda: piko.DataFrame({"id": [1, None, maximum + 1]})
    )
    assert "signed 64 bits" in error_message(
        OverflowError, lambda: piko.DataFrame({"ids": [[1, minimum - 1]]})
    )
    assert "signed 64 bits" in error_message(
        OverflowError, lambda: piko.DataFrame({"id": [1.0, maximum + 1]})
    )
    assert "mixed types" in error_message(
        ValueError, lambda: piko.DataFrame({"id": [None, 1, None, True]})
    )
    assert "expected a bool, int, float, str, or None" in error_message(
        TypeError, lambda: piko.DataFrame({"id": [1, {}]})
    )


def test_select_reuses_existing_columns(piko):
    frame = piko.DataFrame({"id": [1, 2], "tags": [["a"], None]})
    tags = piko.col("tags")
    selected = frame.select(
        tags.alias("intermediate").alias("labels"), "id", tags
    )

    assert selected.columns == ["labels", "id", "tags"]
    assert selected.schema == {
        "labels": "List(String)",
        "id": piko.Int64,
        "tags": "List(String)",
    }
    assert selected._columns["id"] is frame._columns["id"]
    assert selected._columns["labels"] is frame._columns["tags"]
    assert selected._columns["tags"] is frame._columns["tags"]

    exported = selected.to_dict(as_series=False)
    exported["id"][0] = 0
    exported["labels"][0].append("b")
    updated = selected.with_columns((piko.col("id") + 1).alias("id"))

    assert updated.rows() == [(["a"], 2, ["a"]), (None, 3, None)]
    assert selected.rows() == [(["a"], 1, ["a"]), (None, 2, None)]
    assert frame.rows() == [(1, ["a"]), (2, None)]


def test_select_validates_aliased_columns(piko):
    frame = piko.DataFrame({"id": [1, 2]})
    alias = piko.col("id").alias("alias")

    assert "unknown column 'missing'" in error_message(
        ValueError, lambda: frame.select(piko.col("missing").alias("id"))
    )
    assert "duplicate output column 'alias'" in error_message(
        ValueError, lambda: frame.select(alias, alias)
    )
    assert "column 'id' must be inside a reduction" in error_message(
        ValueError, lambda: frame.select(alias, piko.len())
    )


def test_to_dicts_preserves_column_order_and_copies_list_cells(pk):
    frame = pk.DataFrame(
        {
            "label": ["b", "a", None],
            "tags": [["red", None], [], None],
        }
    )
    expected = [
        {"label": "b", "tags": ["red", None]},
        {"label": "a", "tags": []},
        {"label": None, "tags": None},
    ]

    rows = frame.to_dicts()
    assert rows == expected
    assert [list(row) for row in rows] == [["label", "tags"]] * 3

    rows[0]["tags"].append("blue")
    rows[0]["label"] = "changed"
    assert frame.rows(named=True) == expected
    assert frame.head(0).to_dicts() == []


def test_scalar_projection_and_broadcasting(pk):
    frame = pk.DataFrame({"value": [10, 20, 30]})
    expr = (pk.lit(2) + 1).alias("three")
    for source in (frame, frame.head(0), pk.DataFrame({})):
        assert source.select(expr, pk.lit(None).alias("missing")).rows() == [
            (3, None)
        ]

    assert frame.select(expr, "value").rows() == [(3, 10), (3, 20), (3, 30)]
    assert frame.head(0).select(expr, "value").rows() == []
    assert frame.with_columns(expr)["three"].to_list() == [3, 3, 3]
    assert frame.head(0).with_columns(expr).shape == (0, 2)


def test_select_arithmetic_columns_and_literals(pk):
    frame = pk.DataFrame({"a": [12, None, 5], "b": [4, 2, None]})
    a, b = pk.col("a"), pk.col("b")
    expressions = (
        (a + b).alias("sum"),
        (a - b).alias("difference"),
        (pk.lit(20) - b).alias("remaining"),
        (a * 0.5).alias("half"),
        (a / b).alias("ratio"),
        (a + b * 2).alias("nested"),
        pk.lit("ok").alias("status"),
    )
    selected = frame.select(*expressions)
    empty = frame.head(0).select(*expressions)

    assert selected.rows() == [
        (16, 8, 16, 6.0, 3.0, 20, "ok"),
        (None, None, 18, None, None, None, "ok"),
        (None, None, None, 2.5, None, None, "ok"),
    ]
    assert selected.schema == {
        "sum": pk.Int64,
        "difference": pk.Int64,
        "remaining": pk.Int64,
        "half": pk.Float64,
        "ratio": pk.Float64,
        "nested": pk.Int64,
        "status": pk.String,
    }
    assert empty.schema == selected.schema
    assert empty.shape == (0, 7)


def test_computed_output_names_follow_left_operand(pk):
    frame = pk.DataFrame({"value": [3]})
    result = frame.select(pk.lit(2) - pk.col("value"), pk.col("value") - 2)
    assert result.columns == ["literal", "value"]
    assert result.rows() == [(-1, 1)]


def test_select_arithmetic_checks_overflow_and_zero_division(piko):
    maximum = 2**63 - 1
    minimum = -(2**63)
    frame = piko.DataFrame({"a": [None, maximum, minimum]})
    a = piko.col("a")

    assert frame.select(a + 0).rows() == [(None,), (maximum,), (minimum,)]
    for expr in (a + 1, a - 1, a * 2, (a + 1) - 1):
        assert "signed 64 bits" in error_message(
            OverflowError, lambda expr=expr: frame.select(expr)
        )

    assert frame.head(1).select(a / 0).rows() == [(None,)]
    assert error_message(ZeroDivisionError, lambda: frame.select(a / 0))


def test_filter_comparisons_handle_nulls_in_either_operand(pk):
    frame = pk.DataFrame(
        {"value": [1, 2, None, 3, 4], "limit": [2.0, 2.0, 2.0, None, 3.0]}
    )
    value, limit = pk.col("value"), pk.col("limit")
    cases = (
        (value.eq(limit), [(2, 2.0)]),
        (value.ne(limit), [(1, 2.0), (4, 3.0)]),
        (value.lt(limit), [(1, 2.0)]),
        (value.le(limit), [(1, 2.0), (2, 2.0)]),
        (value.gt(limit), [(4, 3.0)]),
        (value.ge(limit), [(2, 2.0), (4, 3.0)]),
    )

    for predicate, expected in cases:
        assert frame.filter(predicate).rows() == expected


def test_nan_comparisons_in_projections_and_filters(pk):
    nan = float("nan")
    frame = pk.DataFrame(
        {"x": [None, -1.0, float("inf"), nan], "id": [0, 1, 2, 3]}
    )
    x = pk.col("x")
    for predicate, expected in (
        (x.eq(nan), [3]),
        (x.ne(nan), [1, 2]),
        (x.lt(nan), [1, 2]),
        (x.le(nan), [1, 2, 3]),
        (x.gt(nan), []),
        (x.ge(nan), [3]),
        (pk.lit(nan).gt(x), [1, 2]),
        ((x + 0).eq(x), [1, 2, 3]),
    ):
        projected = frame.select(predicate.alias("match"))["match"].to_list()
        assert projected == [None] + [i in expected for i in (1, 2, 3)]
        assert frame.filter(predicate)["id"].to_list() == expected


def test_list_equality_compares_elements_and_propagates_outer_nulls(pk):
    frame = pk.DataFrame(
        {
            "a": [[float("nan"), None], [None], [], [0.0], None, None],
            "b": [[float("nan"), None], [], [], [-0.0], [], None],
            "id": list(range(6)),
        }
    )
    a, b = pk.col("a"), pk.col("b")
    predicates = frame.select(a.eq(b).alias("eq"), a.ne(b).alias("ne"))
    assert predicates.rows() == [
        (True, False),
        (False, True),
        (True, False),
        (True, False),
        (None, None),
        (None, None),
    ]
    assert frame.filter(a.eq(b))["id"].to_list() == [0, 2, 3]
    assert frame.head(0).select(a.ne(b)).schema == {"a": pk.Boolean}


def test_list_comparisons_validate_types_even_on_empty_frames(piko):
    frame = piko.DataFrame(
        {"a": [["x"], [None]], "b": [["x"], []], "c": [[1], [2]]}
    )
    a, b = piko.col("a"), piko.col("b")
    assert frame.select(a.eq(b), a.eq(None).alias("missing")).rows() == [
        (True, None),
        (False, None),
    ]
    for expr in (a.lt(b), a.eq(piko.col("c")), a + b):
        assert "cannot apply" in error_message(
            TypeError, lambda expr=expr: frame.head(0).select(expr)
        )


def test_filter_binds_a_column_and_literal_in_either_order(pk):
    frame = pk.DataFrame(
        {
            "value": [None, 4, 1, 3, 2, None],
            "label": [None, "d", "a", "c", "b", None],
        }
    )
    value = pk.col("value")
    empty = frame.head(0)
    cases = (
        (value.ge(2.5).alias("keep"), [(4, "d"), (3, "c")]),
        (pk.lit(2.5).ge(value), [(1, "a"), (2, "b")]),
        (pk.col("label").ne("a"), [(4, "d"), (3, "c"), (2, "b")]),
    )

    for predicate, expected in cases:
        assert frame.filter(predicate).rows() == expected
        result = empty.filter(predicate)
        assert result.schema == frame.schema
        assert result.rows() == []


def test_filter_validates_simple_comparisons_before_scanning(piko):
    frame = piko.DataFrame({"value": [None, 1]})
    value = piko.col("value")

    assert frame.filter(value.eq(None)).rows() == []
    assert frame.filter(piko.lit(None).ne(value)).rows() == []
    assert "unknown column 'missing'" in error_message(
        ValueError, lambda: frame.filter(piko.col("missing").eq(None))
    )
    assert "cannot apply ge" in error_message(
        TypeError, lambda: frame.head(0).filter(value.ge("x"))
    )


def test_comparison_evaluates_both_operands_when_one_is_null(piko):
    frame = piko.DataFrame({"value": [1]})
    predicate = piko.lit(None).eq(piko.col("value") / 0)

    assert error_message(ZeroDivisionError, lambda: frame.filter(predicate))


def test_sort_preserves_ties_across_nullable_and_non_nullable_keys(pk):
    frame = pk.DataFrame(
        {
            "primary": [2, 2, 1, 2, 1, 2, 1, 2],
            "secondary": [3, 7, 3, None, 7, 3, 1, 1],
            "row": list(range(8)),
        }
    )

    multi = frame.sort(
        "primary",
        "secondary",
        descending=[True, False],
        nulls_last=[True, False],
        maintain_order=True,
    )
    assert multi["row"].to_list() == [3, 7, 0, 5, 1, 6, 2, 4]

    primary = frame.sort("primary", descending=True, maintain_order=True)
    secondary = frame.sort("secondary", nulls_last=True, maintain_order=True)
    assert primary["row"].to_list() == [0, 1, 3, 5, 7, 2, 4, 6]
    assert secondary["row"].to_list() == [6, 7, 0, 2, 5, 1, 4, 3]


def test_concat_preserves_batch_order_and_typed_empty_frames(pk):
    first = pk.DataFrame({"id": [3, 1], "label": ["c", None]})
    empty = first.head(0)
    last = pk.DataFrame({"id": [2], "label": ["b"]})
    stacked = pk.concat(frame for frame in [empty, first, empty, last])
    empty_stack = pk.concat([empty, empty])
    result = (
        stacked.schema,
        stacked.rows(),
        empty_stack.schema,
        empty_stack.shape,
        first.rows(),
    )
    schema = {"id": pk.Int64, "label": pk.String}
    assert result == (
        schema,
        [(3, "c"), (1, None), (2, "b")],
        schema,
        (0, 2),
        [(3, "c"), (1, None)],
    )


def test_concat_accepts_leading_schema_less_empty_frames(pk):
    empty = pk.DataFrame([])
    data = pk.DataFrame({"a": [1]})
    stacked = pk.concat(
        items=(frame for frame in [empty, pk.DataFrame({}), data])
    )
    empty_stack = pk.concat([empty, pk.DataFrame(())])
    result = (stacked.schema, stacked.rows(), empty_stack.shape)
    assert result == ({"a": pk.Int64}, [(1,)], (0, 0))


def test_zero_column_rows_survive_batch_operations(piko):
    first = piko.from_dicts([{}])
    second = piko.from_dicts([{}, {}])
    stacked = piko.concat(frames=[first, second])

    assert second.shape == (2, 0)
    assert second.rows() == [(), ()]
    assert second.to_dicts() == [{}, {}]
    assert stacked.shape == (3, 0)
    assert stacked.rows() == [(), (), ()]
    assert second.unique().shape == (1, 0)


def test_concat_vertical_relaxed_promotes_numeric_and_null_columns(pk):
    first = pk.DataFrame({"a": [True], "b": [None], "c": [[None]]})
    second = pk.DataFrame({"a": [7], "b": ["x"], "c": [[3]]})
    third = pk.DataFrame({"a": [4.5], "b": ["y"], "c": [[2.5]]})
    stacked = pk.concat([first, second, third], how="vertical_relaxed")
    result = (
        {name: str(dtype) for name, dtype in stacked.schema.items()},
        stacked.rows(),
        type(stacked.rows()[0][0]) is float,
        type(stacked.rows()[1][2][0]) is float,
        first.rows(),
        second.rows(),
    )
    assert result == (
        {"a": "Float64", "b": "String", "c": "List(Float64)"},
        [(1.0, None, [None]), (7.0, "x", [3.0]), (4.5, "y", [2.5])],
        True,
        True,
        [(True, None, [None])],
        [(7, "x", [3])],
    )


def test_concat_diagonal_uses_first_seen_order_and_preserves_types(pk):
    first = pk.from_dicts([], schema={"a": pk.String})
    second = pk.DataFrame({"b": [1], "c": [2]})
    third = pk.DataFrame({"c": [3], "a": ["x"], "b": [4]})
    stacked = pk.concat([first, second, third], how="diagonal")
    result = (stacked.columns, stacked.schema, stacked.rows())
    assert result == (
        ["a", "b", "c"],
        {"a": pk.String, "b": pk.Int64, "c": pk.Int64},
        [(None, 1, 2), ("x", 4, 3)],
    )


def test_concat_rejects_invalid_inputs(piko):
    first = piko.DataFrame({"id": [1]})

    assert "at least one DataFrame" in error_message(
        ValueError, lambda: piko.concat([])
    )
    assert "expects DataFrames" in error_message(
        TypeError, lambda: piko.concat([first, None])
    )
    assert "DataFrame `how` must be one of" in error_message(
        ValueError, lambda: piko.concat([first], how="other")
    )
    assert "only one of items and frames" in error_message(
        TypeError, lambda: piko.concat([first], frames=[first])
    )


def test_concat_rejects_incompatible_schemas(piko):
    first = piko.DataFrame({"id": [1], "label": ["a"]})
    reordered = piko.DataFrame({"label": ["b"], "id": [2]})
    wrong_type = piko.DataFrame({"id": ["2"], "label": ["b"]})

    for frame in (reordered, wrong_type):
        assert "identical ordered schemas" in error_message(
            ValueError, lambda frame=frame: piko.concat([first, frame])
        )
    assert "identical column order" in error_message(
        ValueError,
        lambda: piko.concat([first, reordered], how="vertical_relaxed"),
    )
    assert "incompatible types" in error_message(
        ValueError, lambda: piko.concat([first, wrong_type], how="diagonal")
    )


def test_unique_keeps_first_or_last_in_input_order(pk):
    frame = pk.DataFrame(
        {
            "id": ["a", None, "b", None, "a", "a"],
            "region": ["us", "us", "us", "us", "us", "eu"],
            "version": [0, 1, 2, 3, 4, 5],
        }
    )
    all_columns = pk.DataFrame(
        {"id": [2, 1, 2, 2], "tag": ["x", "x", "y", "x"]}
    )
    result = (
        frame.unique(["id", "region"], keep="first", maintain_order=True)
        .select("version")
        .rows(),
        frame.unique(("id", "region"), keep="last", maintain_order=True)
        .select("version")
        .rows(),
        frame.unique("id", keep="last", maintain_order=True)
        .select("version")
        .rows(),
        all_columns.unique(maintain_order=True).rows(),
    )
    assert result == (
        [(0,), (1,), (2,), (5,)],
        [(2,), (3,), (4,), (5,)],
        [(2,), (3,), (5,)],
        [(2, "x"), (1, "x"), (2, "y")],
    )


def test_unique_handles_nan_nulls_and_empty_frames(pk):
    frame = pk.DataFrame(
        {
            "id": [float("nan"), None, -0.0, float("nan"), 0.0, None],
            "version": [0, 1, 2, 3, 4, 5],
        }
    )
    empty = frame.head(0).unique()
    result = (
        frame.unique("id", keep="first", maintain_order=True)
        .select("version")
        .rows(),
        frame.unique("id", keep="last", maintain_order=True)
        .select("version")
        .rows(),
        empty.schema,
        empty.shape,
    )
    assert result == (
        [(0,), (1,), (2,)],
        [(3,), (4,), (5,)],
        {"id": pk.Float64, "version": pk.Int64},
        (0, 2),
    )


def test_unique_can_keep_only_singleton_keys(pk):
    frame = pk.DataFrame(
        {
            "id": [None, "y", "x", None, "x", "z", "x"],
            "version": [0, 1, 2, 3, 4, 5, 6],
        }
    )
    only_duplicates = pk.DataFrame({"id": [1, 1]}).unique(keep="none")
    result = (
        frame.unique("id", keep="none", maintain_order=True).rows(),
        only_duplicates.shape,
        only_duplicates.schema,
    )
    assert result == (
        [("y", 1), ("z", 5)],
        (0, 1),
        {"id": pk.Int64},
    )


def test_unique_keeps_first_in_input_order_for_default_and_any(piko):
    frame = piko.DataFrame(
        {
            "id": [None, "y", "x", None, "x", "z", "x"],
            "version": [0, 1, 2, 3, 4, 5, 6],
        }
    )
    expected = [(None, 0), ("y", 1), ("x", 2), ("z", 5)]

    assert frame.unique("id").rows() == expected
    assert frame.unique("id", keep="any").rows() == expected


def test_unique_constructed_list_keys_are_copied_and_deduplicated(pk):
    original = [1, None]
    frame = pk.DataFrame(
        {
            "key": [None, [], original, [1, None], [None], [], None],
            "value": [0, 1, 2, 3, 4, 5, 6],
        }
    )
    original[0] = 9
    selected = frame.unique("key", maintain_order=True)
    selected.rows()[2][0][0] = 99
    schema = {name: str(dtype) for name, dtype in selected.schema.items()}
    result = (schema, selected.rows(), frame.unique("key", keep="none").rows())
    assert result == (
        {"key": "List(Int64)", "value": "Int64"},
        [(None, 0), ([], 1), ([1, None], 2), ([None], 4)],
        [([None], 4)],
    )


def test_concat_and_unique_preserve_collected_list_values(pk):
    frame = pk.DataFrame(
        {"id": [1, 1, 2, 2, 3], "value": [1, None, 1, None, 2]}
    )
    groups = frame.group_by("id", maintain_order=True).agg("value")
    stacked = pk.concat([groups.head(0), groups, groups])
    result = (
        {name: str(dtype) for name, dtype in stacked.schema.items()},
        stacked.unique(maintain_order=True).rows(),
        stacked.unique("value", keep="last", maintain_order=True).rows(),
    )
    assert result == (
        {"id": "Int64", "value": "List(Int64)"},
        [(1, [1, None]), (2, [1, None]), (3, [2])],
        [(2, [1, None]), (3, [2])],
    )


def test_unique_rejects_invalid_options(piko):
    frame = piko.DataFrame({"id": [1]})

    assert "unknown column 'missing'" in error_message(
        ValueError, lambda: frame.unique("missing")
    )
    assert "expected at least one column name" in error_message(
        ValueError, lambda: frame.unique([])
    )
    assert "unique expects keep=" in error_message(
        ValueError, lambda: frame.unique(keep="other")
    )


def test_ticket_triage_uses_latest_state_and_breaks_ties_by_batch(piko):
    from examples.ticket_triage import result

    # T3 closed, the later batch's T2 update is stale, and T1 ties on time.
    assert isinstance(result, piko.DataFrame)
    assert result.rows() == [("T5", 4, 36), ("T2", 4, 30), ("T1", 2, 48)]


def test_sort_nan_and_null_keys_stably(pk):
    nan = float("nan")
    frame = pk.DataFrame(
        {"value": [2.0, nan, 1.0, None, nan], "id": [0, 1, 2, 3, 4]}
    )
    assert frame.sort("value", maintain_order=True)["id"].to_list() == [
        3,
        2,
        0,
        1,
        4,
    ]
    result = frame.sort(
        "value", "id", descending=[True, True], nulls_last=True
    )
    assert result["id"].to_list() == [4, 1, 0, 2, 3]


def test_sort_nullable_lists_lexicographically(pk):
    frame = pk.DataFrame(
        {
            "items": [[1.0], [None], [], [float("nan")], None, [1.0, None]],
            "id": list(range(6)),
        }
    )
    assert frame.sort("items")["id"].to_list() == [4, 2, 1, 0, 5, 3]
    descending = frame.sort("items", descending=True, nulls_last=True)
    assert descending["id"].to_list() == [3, 5, 0, 1, 2, 4]
