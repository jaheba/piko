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
        OverflowError,
        lambda: piko.DataFrame(
            {"id": [1, None, maximum + 1]}, schema={"id": piko.Int64}
        ),
    )
    assert "signed 64 bits" in error_message(
        OverflowError,
        lambda: piko.DataFrame(
            {"ids": [[1, minimum - 1]]}, schema={"ids": piko.List(piko.Int64)}
        ),
    )
    assert "mixed types" in error_message(
        ValueError, lambda: piko.DataFrame({"id": [1.0, maximum + 1]})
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
    assert frame.select(alias, piko.len()).rows() == [(1, 2), (2, 2)]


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


def test_iter_rows_exports_values_on_demand(piko):
    class ObservedColumn:
        def __init__(self):
            self.reads = []

        def __iter__(self):
            return map(self.__getitem__, range(2))

        def __getitem__(self, row):
            self.reads.append(row)
            return row + 1

    for named in (False, True):
        frame = piko.DataFrame({"value": [1, 2], "tags": [["red"], None]})
        observed = ObservedColumn()
        frame._columns["value"] = observed
        rows = frame.iter_rows(named=named)

        assert observed.reads == []
        assert iter(rows) is rows
        first = next(rows)
        assert observed.reads == [0]
        if named:
            assert first == {"value": 1, "tags": ["red"]}
            first["tags"].append("blue")
            assert list(rows) == [{"value": 2, "tags": None}]
        else:
            assert first == (1, ["red"])
            first[1].append("blue")
            assert list(rows) == [(2, None)]
        assert observed.reads == [0, 1]
        assert frame["tags"].to_list() == [["red"], None]
        assert next(rows, None) is None


def test_nested_series_iterator_exports_only_requested_cells(piko):
    series = piko.Series([[1], [2]])
    reads = []

    def observe(value):
        reads.append(value)
        return value

    series._values = map(observe, series._values)
    values = iter(series)
    assert reads == []
    first = next(values)
    first.append(3)
    assert reads == [(1,)]
    assert list(values) == [[2]]
    assert reads == [(1,), (2,)]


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


def test_range_columns_check_both_endpoints_before_materializing(piko):
    high = 2**63 - 1
    assert piko.DataFrame({"n": range(high, high - 4, -2)})["n"].to_list() == [
        high,
        high - 2,
    ]
    for args in ((high, high + 3), (-high, -high - 3, -1)):
        error_message(
            OverflowError,
            lambda args=args: piko.DataFrame(
                {"n": range(*args)}, schema={"n": piko.Int64}
            ),
        )


def test_select_arithmetic_checks_integer_overflow(piko):
    maximum = 2**63 - 1
    minimum = -(2**63)
    frame = piko.DataFrame({"a": [None, maximum, minimum]})
    a = piko.col("a")

    assert frame.select(a + 0).rows() == [(None,), (maximum,), (minimum,)]
    for expr in (a + 1, a - 1, a * 2, (a + 1) - 1):
        assert "signed 64 bits" in error_message(
            OverflowError, lambda expr=expr: frame.select(expr)
        )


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


def test_integer_filters_handle_all_comparison_directions(pk):
    frame = pk.DataFrame({"value": [None, 3, 1, 2, None, 2]})
    value = pk.col("value")
    target = pk.lit(2)
    cases = (
        (value.eq(2), target.eq(value), [2, 2]),
        (value.ne(2), target.ne(value), [3, 1]),
        (value.lt(2), target.gt(value), [1]),
        (value.le(2), target.ge(value), [1, 2, 2]),
        (value.gt(2), target.lt(value), [3]),
        (value.ge(2), target.le(value), [3, 2, 2]),
    )

    for column_first, literal_first, expected in cases:
        assert frame.filter(column_first)["value"].to_list() == expected
        assert frame.filter(literal_first)["value"].to_list() == expected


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
    frame = piko.DataFrame({"value": [2**63 - 1]})
    predicate = piko.lit(None).eq(piko.col("value") + 1)

    assert error_message(OverflowError, lambda: frame.filter(predicate))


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


def test_relaxed_concat_checks_the_final_integer_range(pk):
    limit = 2**127
    wide = pk.DataFrame(
        {"n": [limit - 1, limit, 2**128 - 1, None]}, schema={"n": pk.UInt128}
    )
    signed = pk.DataFrame({"n": [-1]}, schema={"n": pk.Int8})
    for mode in ("vertical_relaxed", "diagonal_relaxed"):
        result = pk.concat([wide, signed], how=mode)
        assert result.dtypes == [pk.Int128]
        assert result["n"].to_list() == [limit - 1, None, None, None, -1]

        # A later Float64 batch removes the need for an Int128 cast.
        floats = pk.DataFrame(schema={"n": pk.Float64})
        combined = pk.concat([wide, signed, floats], how=mode)
        assert combined.dtypes == [pk.Float64]
        assert combined["n"].to_list() == [
            float(limit),
            float(limit),
            float(2**128),
            None,
            -1.0,
        ]
    assert wide["n"].to_list() == [limit - 1, limit, 2**128 - 1, None]


def test_relaxed_concat_formats_narrow_floats_at_source_precision(pk):
    frame = pk.DataFrame(
        {
            "half": [0.1, -0.0, float("nan"), None],
            "single": [0.1, 1e-6, 1e13, 2.0**-96],
        },
        schema={"half": pk.Float16, "single": pk.Float32},
    )
    strings = pk.DataFrame(schema={"half": pk.String, "single": pk.String})
    result = pk.concat([frame, strings], how="vertical_relaxed")
    assert result.rows() == [
        ("0.099975586", "0.1"),
        ("-0.0", "0.000001"),
        ("NaN", "1e+13"),
        (None, "1.2621775e-29"),
    ]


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


def test_broadcast_reductions_and_windows_in_row_contexts(pk):
    frame = pk.DataFrame({"team": ["b", "a", "b"], "x": [1, 3, 8]})
    x = pk.col("x")
    assert frame.select("x", x.sum().alias("total")).rows() == [
        (1, 12),
        (3, 12),
        (8, 12),
    ]
    assert frame.filter(x.gt(x.mean())).rows() == [("b", 8)]
    assert frame.with_columns(centered=x - x.mean())["centered"].to_list() == [
        -3.0,
        -1.0,
        4.0,
    ]
    assert frame.select(x / x.sum().over("team")).rows() == [
        (1 / 9,),
        (1.0,),
        (8 / 9,),
    ]
    assert frame.head(0).select(x.sum().over("team")).shape == (0, 1)
    assert frame.group_by("team", maintain_order=True).agg(
        paid=x.filter(x.gt(2)).sum(), centered=x - x.mean()
    ).rows() == [("b", 8, [-3.5, 3.5]), ("a", 3, [0.0])]


def test_cleaning_casts_and_conditionals(pk):
    frame = pk.DataFrame(
        {
            "raw": ["2", None, "bad"],
            "fallback": [4, 5, 6],
            "x": [float("nan"), 2.0, None],
        }
    )
    parsed = pk.col("raw").cast(pk.Int64, strict=False)
    amount = pk.coalesce(parsed, "fallback")
    result = frame.select(
        parsed.fill_null(0).alias("parsed"),
        amount.alias("amount"),
        pk.when(amount.is_in([2, 6]))
        .then(pk.lit("keep"))
        .otherwise(pk.lit("skip"))
        .alias("decision"),
        pk.col("x").fill_nan(-1.0).alias("clean"),
    )
    assert result.rows() == [
        (2, 2, "keep", -1.0),
        (0, 5, "skip", 2.0),
        (0, 6, "keep", None),
    ]


def test_ordered_operations_align_interleaved_groups(pk):
    frame = pk.DataFrame(
        {"g": ["a", "b", "a", "a", "b"], "x": [2, 5, None, 2, 1]}
    )
    x = pk.col("x")
    result = frame.select(
        x.shift().over("g").alias("previous"),
        x.cum_sum().over("g").alias("running"),
        x.rank("dense", descending=True).over("g").alias("rank"),
        x.rolling_mean(2, min_samples=1).over("g").alias("rolling"),
    )
    assert result.rows() == [
        (None, 2, 1, 2.0),
        (None, 5, 1, 5.0),
        (2, None, None, 2.0),
        (None, 4, 1, 2.0),
        (5, 6, 2, 3.0),
    ]


def test_strings_dates_and_lists(pk):
    from datetime import date

    frame = pk.DataFrame(
        {
            "day": ["2025-03-04", None],
            "tags": [["Red", None], []],
            "text": [" ABC ", None],
        }
    )
    day = pk.col("day").str.to_date()
    result = frame.select(
        day.alias("date"),
        day.dt.month().alias("month"),
        pk.col("tags").list.contains("Red").alias("has_tag"),
        pk.col("tags").list.len().alias("length"),
        pk.col("text").str.strip_chars().str.to_lowercase().alias("text"),
    )
    assert result.rows() == [
        (date(2025, 3, 4), 3, True, 2, "abc"),
        (None, None, False, 0, None),
    ]


def test_frame_reshaping_and_row_labels(pk):
    frame = pk.DataFrame(
        {"id": ["a", "a", "b"], "key": ["x", "y", "x"], "value": [1, 2, 3]}
    )
    wide = frame.pivot("key", index="id", values="value")
    assert wide.rows() == [("a", 1, 2), ("b", 3, None)]
    long = wide.unpivot(index="id", variable_name="key").drop_nulls()
    assert long.rows() == [("a", "x", 1), ("b", "x", 3), ("a", "y", 2)]
    result = (
        long.with_row_index(offset=7)
        .rename({"id": "label"})
        .drop("key")
        .slice(-2)
        .tail(1)
    )
    assert list(result.iter_rows(named=True)) == [
        {"index": 9, "label": "a", "value": 2}
    ]
    nested = pk.DataFrame({"id": [1, 2, 3], "v": [[1, None], [], None]})
    assert nested.explode("v").rows() == [(1, 1), (1, None), (3, None)]


def test_unpivot_promotes_only_columns_that_need_it(pk):
    f = pk.DataFrame({"n": [[1, None], []], "x": [[2.5], None]})
    melted = f.unpivot()
    assert melted.schema["value"] == pk.List(pk.Float64)
    assert melted.rows() == [
        ("n", [1.0, None]),
        ("n", []),
        ("x", [2.5]),
        ("x", None),
    ]


def test_sparse_pivot_reduces_observed_and_missing_cells(pk):
    data = pk.DataFrame(
        {
            "id": [2, 1, 2, 3],
            "k": ["y", "x", "y", "x"],
            "v": [1, 3, None, None],
        }
    )
    for op, rows in (
        ("sum", [(2, 0, 1), (1, 3, 0), (3, 0, 0)]),
        ("mean", [(2, None, 1.0), (1, 3.0, None), (3, None, None)]),
        ("len", [(2, 0, 2), (1, 1, 0), (3, 1, 0)]),
    ):
        result = data.pivot(
            "k",
            index="id",
            values="v",
            aggregate_function=op,
            sort_columns=True,
        )
        assert result.rows() == rows


def test_computed_keys_and_selectors(pk):
    frame = pk.DataFrame(
        {"x": [3, 1, 2], "y": [4, 5, 6], "label": ["a", "b", "c"]}
    )
    x = pk.col("x")
    assert frame.sort(x * -1)["x"].to_list() == [3, 2, 1]
    grouped = frame.group_by(x.gt(1).alias("large"), maintain_order=True).len()
    assert grouped.rows() == [(True, 2), (False, 1)]
    assert frame.select(pk.selectors.numeric() + 1).rows() == [
        (4, 5),
        (2, 6),
        (3, 7),
    ]
    assert frame.select(pk.all().exclude("label")).columns == ["x", "y"]


def test_text_format_round_trips_quotes_newlines_and_nulls(piko):
    frame = piko.DataFrame(
        {
            "n": [1, None, 3],
            "s": ["with,comma", "with\nnewline", 'a"b'],
            "b": [True, None, False],
        }
    )
    for write, read in (
        (frame.write_csv, piko.read_csv),
        (frame.write_json, piko.read_json),
    ):
        restored = read(write().encode("utf-8"))
        assert restored.schema == frame.schema
        assert restored.rows() == frame.rows()
    for data in (
        {"s": ["", None, "a\rb"]},
        {"s": ["", None], "v": [None, ""]},
    ):
        strings = piko.DataFrame(data)
        assert (
            piko.read_csv(strings.write_csv().encode("utf-8")).rows()
            == strings.rows()
        )

    empty = piko.read_csv(
        b"id,label\n", schema={"id": piko.Int64, "label": piko.String}
    )
    assert empty.schema == {"id": piko.Int64, "label": piko.String}
    assert empty.shape == (0, 2)


def test_csv_preserves_unicode_line_breaks(pk):
    values = ["one\u2028two", "three\x85four", "five\vsix", "a\fb"]
    frame = pk.DataFrame({"value": values})
    assert pk.read_csv(frame.write_csv().encode()).rows() == frame.rows()


def test_csv_schema_overrides_preserve_header_order(pk):
    frame = pk.read_csv(
        b"id,label\n2,42\n", schema_overrides={"label": pk.String}
    )
    assert frame.columns == ["id", "label"]
    assert frame.rows() == [(2, "42")]


def test_csv_projects_columns_and_applies_null_markers_before_inference(pk):
    source = b"id,amount,status\n1,NA,paid\n2,10,draft\n3,11,paid\n4,12,paid\n"
    result = pk.read_csv(
        source,
        columns=["status", "amount"],
        null_values={"amount": "NA"},
        n_rows=3,
    )
    assert result.schema == {"status": pk.String, "amount": pk.Int64}
    assert result.rows() == [("paid", None), ("draft", 10), ("paid", 11)]
    assert pk.read_csv(source, columns=[-1, 0], n_rows=1).rows() == [
        ("paid", 1)
    ]
    assert pk.read_csv(source, columns=[]).shape == (0, 0)


def test_csv_pads_short_records_and_recognizes_quoted_markers(pk):
    source = b'id,amount,note\n1,NA,active\n2,8\n3,7,none\n4,"NA",quoted\n'
    result = pk.read_csv(source, null_values=["NA", "none"])
    assert result.rows() == [
        (1, None, "active"),
        (2, 8, None),
        (3, 7, None),
        (4, None, "quoted"),
    ]
    assert pk.read_csv(
        source, columns=["amount"], null_values="NA"
    ).dtypes == [pk.Int64]


def test_csv_typed_batches_preserve_projection_and_nulls(pk):
    raw = b"tag,amount,unused\n" + b"ok,7,x\n" * 2047 + b"NA,NA,x\nok,9,x\n"
    frame = pk.read_csv(
        raw,
        columns=["amount", "tag"],
        schema_overrides={"amount": pk.Int64},
        null_values={"amount": "NA"},
    )
    assert frame.schema == {"amount": pk.Int64, "tag": pk.String}
    assert frame.height == 2049
    assert frame.tail(3).rows() == [(7, "ok"), (None, "NA"), (9, "ok")]


def test_csv_typed_batches_preserve_error_order(piko):
    raw = b"a,b\n1,bad-second\n" + b"1,2\n" * 2047 + b"bad-first,2\n"
    schema = {"a": piko.Int64, "b": piko.Int64}
    assert "bad-first" in error_message(
        ValueError, lambda: piko.read_csv(raw, schema=schema)
    )
    assert "width" in error_message(
        ValueError, lambda: piko.read_csv(raw + b"1,2,3\n", schema=schema)
    )


def test_csv_limits_parsing_and_validates_projection(piko):
    source = b'id,note\n1,ok\n2,"unclosed'
    assert piko.read_csv(source, n_rows=1).rows() == [(1, "ok")]
    empty = piko.read_csv(
        source, schema={"id": piko.Int64, "note": piko.String}, n_rows=0
    )
    assert empty.schema == {"id": piko.Int64, "note": piko.String}
    assert empty.height == 0
    assert "unknown CSV column" in error_message(
        ValueError, lambda: piko.read_csv(source, columns=["absent"])
    )
    assert "distinct" in error_message(
        ValueError, lambda: piko.read_csv(source, columns=[-1, 1])
    )


def test_headerless_csv_limits_width_inference_to_requested_rows(piko):
    schema = {"id": piko.Int64, "label": piko.String}
    empty = piko.read_csv(
        b'1,"unfinished', has_header=False, schema=schema, n_rows=0
    )
    assert empty.schema == schema
    assert empty.height == 0

    raw = b'\n"unfinished'
    assert piko.read_csv(raw, has_header=False, n_rows=1).shape == (1, 0)
    assert piko.read_csv(
        raw, has_header=False, n_rows=1, schema={"x": piko.Int64}
    ).rows() == [(None,)]


class _CsvPreviewStream:
    def __init__(self, chunks):
        self.chunks = iter(chunks)

    def read(self, size):
        assert size > 0
        # A preview must finish without touching the rest of the stream.
        chunk = next(self.chunks, None)
        assert chunk is not None, (
            "preview read past the final requested record"
        )
        return chunk


def test_csv_preview_handles_split_lines_and_utf8(piko):
    chunks = [
        b"\xef",
        b"\xbb\xbfid,note\r",
        b'\n1,"caf\xc3',
        b"\xa9\r",
        b'\nsaid ""hi"""\n\xff',
    ]
    result = piko.read_csv(_CsvPreviewStream(chunks), n_rows=1)
    assert result.rows() == [(1, 'café\r\nsaid "hi"')]

    text = _CsvPreviewStream(["id\r", "\n1\n" + "2\n" * 100])
    assert piko.read_csv(text, n_rows=1).rows() == [(1,)]


def test_csv_round_trips_large_plain_and_multiline_fields(pk):
    long = "x" * 150_000
    frame = pk.DataFrame({"id": [1, 2], "note": [long, long + '\n"quoted"']})
    raw = frame.write_csv().encode("utf-8")
    assert pk.read_csv(raw).rows() == frame.rows()
    assert pk.read_csv(raw, columns=["id"]).rows() == [(1,), (2,)]


def test_csv_preserves_identifier_spellings(pk):
    payments = pk.read_csv(b"code,cents\n1000,375\n1_000,625\n")
    ledger = pk.read_csv(b"code,status\n1000,cleared\n1_000,open\n")
    assert payments.join(ledger, on="code").sort("status").rows() == [
        ("1000", 375, "cleared"),
        ("1_000", 625, "open"),
    ]
    assert pk.read_csv(b"\xef\xbb\xbfcode\n1\n 1\n").rows() == [
        ("1",),
        (" 1",),
    ]


def test_csv_inference_distinguishes_decimals_from_identifiers(piko):
    data = (
        b"decimal,exponent,flag,code,text,invalid\n"
        b"+1.25,1e2,TRUE,+1,2.50,-.5\n"
        b"-0.5,-3E-2,false,-2,1_0.0,1.2.3\n"
        b".5,2,1,3,4,0\n"
    )
    frame = piko.read_csv(data)
    assert frame.rows() == [
        (1.25, 100.0, "TRUE", "+1", "2.50", "-.5"),
        (-0.5, -0.03, "false", "-2", "1_0.0", "1.2.3"),
        (0.5, 2.0, "1", "3", "4", "0"),
    ]
    assert piko.scan_csv(data).collect_schema() == frame.schema


def test_csv_inferred_values_preserve_spelling_and_signed_zero(piko):
    from math import copysign

    data = (
        b"early,late,id,flag,empty\n"
        b"-0,1.25,001,TRUE,\n"
        b",,-00,,\n"
        b"0.5,-00,2.50,false,\n"
        b"9007199254740994,2,text,True,\n"
    )
    query = piko.scan_csv(data)
    for frame in (piko.read_csv(data), query.collect()):
        assert (
            frame.schema
            == query.collect_schema()
            == {
                "early": piko.Float64,
                "late": piko.Float64,
                "id": piko.String,
                "flag": piko.Boolean,
                "empty": piko.Null,
            }
        )
        rows = frame.rows()
        assert rows == [
            (-0.0, 1.25, "001", True, None),
            (None, None, "-00", None, None),
            (0.5, -0.0, "2.50", False, None),
            (9007199254740994.0, 2.0, "text", True, None),
        ]
        assert copysign(1, rows[0][0]) == copysign(1, rows[2][1]) == -1
        assert isinstance(rows[3][0], float)
        assert isinstance(rows[3][1], float)


def test_csv_preserves_integers_that_cannot_widen_to_float(piko):
    for fields in (
        ["9223372036854775808", "9223372036854775809"],
        ["9007199254740992", "9007199254740993", "0.5"],
        ["0.5", "-9007199254740993"],
    ):
        data = ("id\n" + "\n".join(fields)).encode()
        frame = piko.read_csv(data)
        assert frame.schema == {"id": piko.String}
        assert frame.rows() == [(value,) for value in fields]
        assert frame.join(frame, on="id").height == len(fields)


def test_csv_rejects_malformed_quotes_and_keeps_multiline_fields(pk):
    for data in (
        b'id,status\na,"paid\nb,refund\n',
        b'id,status\na,"paid"error\n',
    ):
        assert error_message(Exception, lambda data=data: pk.read_csv(data))
    data = b'id,status\na,"paid\r\nreviewed"\r\nb,refund\r\n'
    assert pk.read_csv(data).rows() == [
        ("a", "paid\r\nreviewed"),
        ("b", "refund"),
    ]


def test_csv_round_trips_frames_with_rows_but_no_columns(piko):
    frame = piko.from_dicts([{}, {}, {}])
    for header in (True, False):
        source = frame.write_csv(include_header=header).encode()
        assert piko.read_csv(source, has_header=header).shape == (3, 0)


def test_headerless_csv_keeps_leading_null_records(pk):
    frame = pk.DataFrame({"n": [None, None, 2, None]})
    source = frame.write_csv(include_header=False).encode()
    restored = pk.read_csv(source, has_header=False)
    assert restored.columns == pk.read_csv(b"2\n", has_header=False).columns
    assert restored.rows() == frame.rows()


def test_headerless_csv_validates_blank_record_width(piko):
    read = piko.read_csv
    assert read(
        b"\n\n", has_header=False, schema={"n": piko.Int64}
    ).rows() == [(None,), (None,)]
    assert "width" in error_message(
        ValueError, lambda: read(b"\n1,2\n", has_header=False)
    )


def test_fill_without_matching_columns_preserves_frame(pk):
    frame = pk.DataFrame({"n": [1, None], "s": ["a", None]})
    for data in (frame, frame.head(0)):
        for result in (data.fill_nan(0), data.fill_null(True)):
            assert result.rows() == data.rows()
            assert result.schema == data.schema


def test_round_checks_int64_bounds(piko):
    x = piko.col("x").round(-1)
    for value in (2**63 - 1, -(2**63)):
        data = piko.DataFrame({"x": [value]})
        assert "64" in error_message(
            OverflowError, lambda data=data: data.select(x)
        )

    data = piko.DataFrame({"x": [2**63 - 10, -(2**63) + 10, None]})
    assert data.select(x).rows() == [
        (9223372036854775800,),
        (-9223372036854775800,),
        (None,),
    ]


def test_slicing_outside_the_frame_and_reversing(piko):
    frame = piko.DataFrame({"n": [1, 2, 3, 4]})
    assert frame.slice(-8, 2).rows() == []
    assert frame.slice(-6, 4).rows() == [(1,), (2,)]
    assert frame[::-2].rows() == [(4,), (2,)]
    assert frame["n"][::-2].to_list() == [4, 2]
    assert frame.drop("n").reverse().shape == (4, 0)
    assert frame.drop("n").gather_every(2).shape == (2, 0)


def test_narrow_float_quotient_and_remainder(pk):
    for dtype in (pk.Float16, pk.Float32):
        frame = pk.DataFrame(
            {"x": [0.5, 1.0, None], "d": [0.1, 0.1, 0.1]},
            schema={"x": dtype, "d": dtype},
        )
        x, d = pk.col("x"), pk.col("d")
        result = frame.select(q=x // d, r=x % d, scalar=x // 0.1)
        assert result.dtypes == [dtype] * 3
        assert result.rows() == [
            (5.0, 0.0, 5.0),
            (10.0, 0.0, 10.0),
            (None, None, None),
        ]

    # A broadcast divisor uses a rounded reciprocal, unlike a column.
    x = pk.Series("x", [-2.80078125, None], dtype=pk.Float16)
    assert (x // 0.1).to_list() == [-28.0, None]
    assert (x % 0.1).to_list() == [-0.001953125, None]
    assert x.to_frame().select(pk.col("x") // 0.1).rows() == [
        (-28.0,),
        (None,),
    ]


def test_float_fill_and_cumulative_precision(pk):
    frame = pk.DataFrame({"n": [None, 1.25]})
    n = pk.col("n")
    result = frame.select(
        filled=n.fill_null(1), chosen=pk.coalesce(n, pk.lit(2))
    )
    assert result.dtypes == [pk.Float64, pk.Float64]
    assert all(type(v) is float for v in result.rows()[0])

    for dtype, big in ((pk.Float16, 2048.0), (pk.Float32, 16777216.0)):
        values = pk.Series("n", [big, 1.0, None, -big], dtype=dtype)
        assert values.to_frame().select(n.cum_sum())["n"].to_list() == [
            big,
            big,
            None,
            1.0,
        ]


def test_narrow_float_product_rounds_each_step(pk):
    for dtype, factor, expected in (
        (pk.Float16, 1.1, 0.010986328125),
        (pk.Float32, 0.9, 0.009000000543892384),
    ):
        values = pk.Series("n", [0.1, None, 0.1, factor], dtype=dtype)
        result = values.to_frame().select(pk.col("n").product())
        assert result.dtypes == [dtype]
        assert result.item() == expected


def test_mixed_float_comparison_uses_common_precision(pk):
    frame = pk.DataFrame(
        {"n": [2**53 + 1, 2**53 + 2], "f": [float(2**53)] * 2}
    )
    same = pk.col("n").eq(pk.col("f"))
    assert frame.select(same).rows() == [(True,), (False,)]
    assert frame.filter(same)["n"].to_list() == [2**53 + 1]


def test_wide_unsigned_operands_and_negative_literals(pk):
    frame = pk.DataFrame({"x": [2**63, 3, None]}, schema={"x": pk.UInt64})
    x = pk.col("x")
    result = frame.select(
        scalar=x + (-1),
        typed=x + pk.lit(-1, dtype=pk.Int64),
        comparison=x.gt(-1),
        shifted=x.shift(fill_value=-1),
    )
    assert result.dtypes == [pk.Int64, pk.Int128, pk.Boolean, pk.Int64]
    assert result.rows() == [
        (None, 2**63 - 1, True, -1),
        (2, 2, True, None),
        (None, None, None, 3),
    ]
    assert frame.filter(x.gt(-1)).height == 2

    small = frame.slice(1).select(x.fill_null(-1))
    assert small.dtypes == [pk.Int64]
    assert small.rows() == [(3,), (-1,)]


def test_signed_promotion_of_uint128_columns(pk):
    frame = pk.DataFrame(
        {"u": [2**127, 2, None], "i": [0, 1, -1]},
        schema={"u": pk.UInt128, "i": pk.Int8},
    )
    u, i = pk.col("u"), pk.col("i")
    result = frame.select(
        product=u * i,
        larger=u.gt(i),
        reversed=i.lt(u),
        missing=u.eq_missing(i),
    )
    assert result.rows() == [
        (None, None, None, False),
        (2, True, True, False),
        (None, None, None, False),
    ]
    assert frame.filter(u.gt(i)).rows() == [(2, 1)]
    assert (frame["u"] * frame["i"]).to_list() == [None, 2, None]
    assert frame.select((u * i).sum()).item() == 2


def test_large_unsigned_literal_uses_same_cast_in_filters(piko):
    frame = piko.DataFrame({"n": [0, 1]})
    n = piko.col("n")
    # Piko also allows an untyped integer literal above the Int128 limit.
    for value in (2**127, piko.lit(2**127, dtype=piko.UInt128)):
        assert frame.select(n + value).rows() == [(None,), (None,)]
        assert frame.select(n.lt(value)).rows() == [(None,), (None,)]
        assert frame.filter(n.lt(value)).height == 0


def test_numeric_string_tokens(pk):
    raw = pk.Series([" 1", "1_0", "１２", "1\n", "+1", "-0", "2.5", None])
    for dtype in (pk.Int16, pk.UInt64, pk.Float32):
        zero = None if dtype == pk.UInt64 else 0
        fraction = 2.5 if dtype == pk.Float32 else None
        assert raw.cast(dtype, strict=False).to_list() == [
            None,
            None,
            None,
            None,
            1,
            zero,
            fraction,
            None,
        ]


def test_float_floor_division_uses_rounded_ieee_quotient(pk):
    from math import copysign, isnan

    left = pk.Series("a", [1.0, -1.0, 0.0, -2.0])
    right = pk.Series("b", [0.1, -0.0, 0.0, float("inf")])
    quotient = (left // right).to_list()
    assert quotient[:2] == [10.0, float("inf")]
    assert isnan(quotient[2])
    assert quotient[3] == 0.0 and copysign(1.0, quotient[3]) == -1.0
    remainder = (left % right).to_list()
    assert remainder[0] == 0.0
    assert all(isnan(value) for value in remainder[1:])


def test_nested_list_extrema(pk):
    frame = pk.DataFrame(
        {
            "numbers": [[float("nan"), 2.0], [3.0, float("nan")]],
            "lists": [[[1], [None]], [[], [2]]],
            "records": [[{"x": 2}, {"x": 1}], [{"x": None}, {"x": 3}]],
        }
    )
    assert frame.select(pk.all().list.min()).rows() == [
        (2.0, [None], {"x": 1}),
        (3.0, [], {"x": None}),
    ]
    assert frame.select(pk.all().list.max()).rows() == [
        (2.0, [1], {"x": 2}),
        (3.0, [2], {"x": 3}),
    ]


def test_fill_datetime_units_preserves_epoch_instant(pk):
    from datetime import datetime, timedelta, timezone

    zone = timezone(timedelta(hours=2))
    observed = datetime(2026, 1, 1, tzinfo=zone)
    series = pk.Series("t", [None, observed])
    epoch = datetime(1970, 1, 1, tzinfo=timezone(timedelta(0)))
    for strategy, micros in [("zero", 0), ("one", 1)]:
        assert series.fill_null(strategy=strategy).to_list() == [
            epoch + timedelta(microseconds=micros),
            observed,
        ]


def test_reflected_arithmetic_and_typed_temporal_inputs(pk):
    from datetime import date, timedelta

    frame = pk.DataFrame(
        {"x": [2, None], "day": [date(2026, 1, 1), date(2026, 1, 4)]}
    )
    x = pk.col("x")
    assert frame.select(
        (10 - x).alias("minus"), (8 / x).alias("ratio")
    ).rows() == [(8, 4.0), (None, None)]
    elapsed = pk.col("day") - pk.lit(date(2026, 1, 1))
    assert frame.select(elapsed).rows() == [
        (timedelta(days=0),),
        (timedelta(days=3),),
    ]


def test_ordered_windows_restore_original_positions(pk):
    frame = pk.DataFrame(
        {"team": ["b", "a", "b", "a"], "t": [2, 1, 1, 2], "x": [40, 5, 20, 7]}
    )
    x = pk.col("x")
    assert frame.select(x.shift().over("team", order_by="t")).rows() == [
        (20,),
        (None,),
        (None,),
        (5,),
    ]
    assert frame.group_by("team", maintain_order=True).agg(
        x.sort_by("t")
    ).rows() == [("b", [20, 40]), ("a", [5, 7])]


def test_membership_scalar_and_list_cardinality(pk):
    frame = pk.DataFrame({"x": [1, 2, 3], "sets": [[1], [], None]})
    assert frame.select(pk.lit(1).is_in(pk.col("sets"))).rows() == [
        (True,),
        (False,),
        (None,),
    ]
    assert frame.select(pk.lit(1).is_in(pk.col("x").implode())).rows() == [
        (True,)
    ]
    assert (
        frame.select(pk.col("x").is_in(pk.col("x").implode())).rows()
        == [(True,)] * 3
    )


def test_conditional_group_reductions_use_only_real_partitions(pk):
    frame = pk.DataFrame({"g": ["only", "only"], "x": [2, 3]})
    score = pk.col("x").sum() / pk.len().cast(pk.Float64)
    assert frame.group_by("g").agg(score).rows() == [("only", 2.5)]


def test_filtered_projections_preserve_cardinality_and_empty_schema(pk):
    frame = pk.DataFrame({"x": [1, 2, 3, None]})
    x = pk.col("x")
    projected = frame.select(x.filter(x.gt(1)), pk.lit("ok").alias("status"))
    assert projected.rows() == [(2, "ok"), (3, "ok")]
    empty = frame.select(x.filter(x.gt(10)), pk.lit("ok").alias("status"))
    assert empty.rows() == []
    assert empty.schema == projected.schema


def test_sum_of_boolean_lists(pk):
    frame = pk.DataFrame({"flags": [[True, None, True], [], [False], None]})
    assert frame.select(pk.col("flags").list.sum()).rows() == [
        (2,),
        (0,),
        (0,),
        (None,),
    ]


def test_named_projections_and_computed_group_head(pk):
    frame = pk.DataFrame({"n": [2, 1, 4], "v": [10, 20, 30]})
    assert frame.select("v", doubled=pk.col("n") * 2, constant=7).rows() == [
        (10, 4, 7),
        (20, 2, 7),
        (30, 8, 7),
    ]
    group = frame.group_by(large=pk.col("n").gt(1), maintain_order=True)
    assert group.head(1).columns == ["large", "n", "v"]
    assert group.head(1).rows() == [(True, 2, 10), (False, 1, 20)]
    assert group.tail(1).rows() == [(True, 4, 30), (False, 1, 20)]


def test_empty_partition_resolves_schema_without_dividing_by_zero(pk):
    frame = pk.DataFrame({"key": [1], "x": [2]}).head(0)
    ratio = pk.col("x").sum() / pk.len().cast(pk.Float64)
    grouped = frame.group_by("key").agg(score=ratio)
    assert grouped.schema["score"] == pk.Float64
    assert grouped.rows() == []
    result = frame.select(score=ratio.over("key"))
    assert result.schema["score"] == pk.Float64
    assert result.rows() == []


def test_slice_clips_both_ends_of_requested_interval(pk):
    frame = pk.DataFrame({"n": [1, 2, 3]})
    assert frame.slice(-5, 1).rows() == []
    assert frame.slice(-5, 3).rows() == [(1,)]
    assert frame.tail(20).rows() == frame.rows()


def test_formatted_dates_regex_and_list_access(pk):
    frame = pk.DataFrame(
        {"s": ["01/02/2025 13:15", "bad", None], "v": [[1, None, 3], [], None]}
    )
    time = pk.col("s").str.to_datetime(format="%d/%m/%Y %H:%M", strict=False)
    result = frame.select(
        hour=time.dt.hour(),
        month=time.dt.month(),
        weekday=time.dt.weekday(),
        digits=pk.col("s").str.contains("[0-9]"),
        replaced=pk.col("s").str.replace_all("[0-9]+", "x"),
        last=pk.col("v").list.get(-1, null_on_oob=True),
    )
    assert result.rows() == [
        (13, 2, 6, True, "x/x/x x:x", 3),
        (None, None, None, False, "bad", None),
        (None, None, None, None, None, None),
    ]


def test_json_nonfinite_numbers_become_null_including_list_cells(pk):
    frame = pk.DataFrame(
        {"f": [float("inf"), float("nan")], "l": [[float("-inf")], [3.0]]}
    )
    assert pk.read_json(frame.write_json().encode("utf-8")).rows() == [
        (None, [None]),
        (None, [3.0]),
    ]


def test_add_order_frames_elementwise(pk):
    orders = pk.DataFrame(
        {
            "region": ["DE", "GB"],
            "amount": [9, None],
            "paid": [True, False],
            "items": [[2, None], []],
        }
    )
    doubled = orders + orders
    assert doubled.columns == orders.columns
    assert doubled.rows() == [
        ("DEDE", 18, 2, [4, None]),
        ("GBGB", None, 0, []),
    ]
    assert orders.rows() == [
        ("DE", 9, True, [2, None]),
        ("GB", None, False, []),
    ]


def test_add_frames_checks_shapes_types_and_overflow(piko):
    nums = piko.DataFrame({"a": [1], "b": [2]})
    wider = piko.DataFrame({"x": [1, 2], "y": [3, 4], "z": [5, 6]})
    assert (nums + wider).to_dict(as_series=False) == {
        "a": [2, None],
        "b": [5, None],
        "z": [None, None],
    }
    overflow = piko.DataFrame({"a": [2**62]})
    assert "signed 64 bits" in error_message(
        OverflowError, lambda: overflow + overflow
    )
    left = piko.DataFrame({"a": [[1]]})
    right = piko.DataFrame({"b": [[1, 2]]})
    assert "list lengths differ" in error_message(
        ValueError, lambda: left + right
    )

    collision = piko.DataFrame({"first": [1], "a": [2]})
    assert "duplicate output column" in error_message(
        ValueError, lambda: overflow + collision
    )
    empty = nums.head(0) + nums.head(0)
    assert empty.schema == nums.schema
    assert empty.shape == (0, 2)


def test_series_lifecycle_and_reducers(pk):
    amounts = pk.Series("amount", [3, None, 7], dtype=pk.Int64)
    assert amounts.len() == 3
    assert amounts.to_list() == [3, None, 7]
    assert amounts[-1] == amounts.item(-1) == 7
    assert amounts[::-1].to_list() == [7, None, 3]
    assert amounts[[2, 0]].to_list() == [7, 3]
    assert (
        amounts.sum(),
        amounts.mean(),
        amounts.min(),
        amounts.max(),
        amounts.median(),
    ) == (10, 5, 3, 7, 5)
    assert amounts.null_count() == 1
    assert amounts.cast(pk.Float64).dtype == pk.Float64

    orders = pk.DataFrame([amounts, pk.Series("region", ["DE", "GB", "DE"])])
    assert orders.get_column("amount").to_list() == [3, None, 7]
    assert orders.to_dict()["amount"].to_list() == [3, None, 7]
    assert orders.to_series(-1).name == "region"
    assert [s.name for s in orders.iter_columns()] == ["amount", "region"]
    assert orders.with_columns(discounted=amounts - 2)[
        "discounted"
    ].to_list() == [1, None, 5]
    assert orders.select("region", amounts.alias("original")).rows() == [
        ("DE", 3),
        ("GB", None),
        ("DE", 7),
    ]
    assert amounts.alias("new").to_frame().columns == ["new"]


def test_frame_positional_and_named_indexing(pk):
    frame = pk.DataFrame(
        {
            "n": [2, 5, 7],
            "token": ["a", "b", "c"],
            "valid": [True, False, None],
        }
    )
    assert (frame.height, frame.width) == (3, 3)
    assert frame.dtypes == [pk.Int64, pk.String, pk.Boolean]
    assert frame[1, "token"] == "b"
    assert frame.item(-1, -3) == 7
    assert frame.row(-1, named=True) == {"n": 7, "token": "c", "valid": None}
    assert frame[1].rows() == [(5, "b", False)]
    assert frame[["token", "n"]].rows() == [("a", 2), ("b", 5), ("c", 7)]
    assert frame[[2, 0, 2], 0].to_list() == [7, 2, 7]
    assert frame[::-1, :2].rows() == [(7, "c"), (5, "b"), (2, "a")]
    assert frame[:, [False, True, False]].columns == ["token"]
    assert frame[[], ["token"]].shape == (0, 1)
    assert frame.select("token")[pk.Series([2, 0])].rows() == [("c",), ("a",)]
    assert frame[:, pk.Series(["token"])].columns == ["token"]
    empty_names = pk.Series("names", [], dtype=pk.String)
    assert frame[empty_names].shape == (0, 0)
    assert frame[:, empty_names].shape == (0, 0)
    assert frame[pk.Series("indices", [], dtype=pk.Int64)].shape == (0, 3)


def test_frame_series_indexing_uses_declared_dtype(pk):
    frame = pk.DataFrame({"a": [1, 2], "b": [3, 4]})
    for dtype in (pk.Float64, pk.Null):
        invalid = pk.Series([None, None], dtype=dtype)
        assert error_message(TypeError, lambda invalid=invalid: frame[invalid])
    mask = pk.Series([None, True], dtype=pk.Boolean)
    assert frame[mask].rows() == [(3,), (4,)]
    assert frame[:, mask].rows() == [(3,), (4,)]
    assert frame[pk.Series([None, None], dtype=pk.Boolean)].shape == (0, 0)


def test_frame_and_series_arithmetic(pk):
    frame = pk.DataFrame({"x": [2, None, 6], "y": [4, 8, 12]})
    other = pk.DataFrame({"a": [1, 2, 3], "b": [2, 2, 4]})
    assert (frame - other).rows() == [(1, 2), (None, 6), (3, 8)]
    assert (frame - other.head(1)).rows() == [
        (1, 2),
        (None, None),
        (None, None),
    ]
    assert (frame.head(1) - other).rows() == [
        (1, 2),
        (None, None),
        (None, None),
    ]
    assert (frame * 2).rows() == [(4, 8), (None, 16), (12, 24)]
    assert (10 + frame).rows() == [(12, 14), (None, 18), (16, 22)]
    assert (frame / other).rows() == [(2.0, 2.0), (None, 4.0), (2.0, 3.0)]
    assert (frame // 3).rows() == [(0, 1), (None, 2), (2, 4)]
    assert (frame % 3).rows() == [(2, 1), (None, 2), (0, 0)]
    bonus = pk.Series("bonus", [1, 2, 3])
    assert (frame + bonus).rows() == [(3, 5), (None, 10), (9, 15)]
    assert (frame["x"] + pk.Series([1])).to_list() == [3, None, 7]
    assert (2 * bonus).to_list() == [2, 4, 6]


def test_series_copies_list_exports_and_preserves_empty_schema(piko):
    source = [[1, None], [], None]
    series = piko.Series("items", source, dtype="List(Int64)")
    source[0][0] = 9
    exported = series[0]
    exported[0] = 4
    assert series.to_list() == [[1, None], [], None]
    table = series.to_frame()
    assert table[:0].to_dict()["items"].dtype == "List(Int64)"
    assert "out of bounds" in error_message(
        IndexError, lambda: table[4, "items"]
    )
    assert (10 - piko.DataFrame({"n": [2, None, 12]})).rows() == [
        (8,),
        (None,),
        (-2,),
    ]
    assert "output height" in error_message(
        ValueError, lambda: table.with_columns(series[:1])
    )
    assert "equal lengths" in error_message(
        ValueError, lambda: series + series[:2]
    )
    empty = piko.Series("v", [], piko.Int64)
    assert (empty + piko.Series([1])).dtype == piko.Int64
    assert (empty + piko.Series([1])).to_list() == []


def test_frame_division_by_zero(pk):
    from math import isinf, isnan

    values = pk.DataFrame({"v": [3, 0, -3, None]})
    result = (values / 0.0)["v"].to_list()
    assert isinf(result[0]) and result[0] > 0
    assert isnan(result[1])
    assert isinf(result[2]) and result[2] < 0
    assert result[3] is None
    assert (values // 0)["v"].to_list() == [None] * 4


def test_expression_division_matches_series_on_zero_and_null(pk):
    from math import copysign, isinf, isnan

    frame = pk.DataFrame(
        {"v": [3, 0, -3, 3, None], "d": [0.0, 0.0, 0.0, -0.0, 0.0]}
    )
    value, denominator = pk.col("v"), pk.col("d")
    direct = frame.select(value / denominator).to_series().to_list()
    nested = frame.select(value / (denominator * 1.0)).to_series().to_list()
    series = (frame["v"] / frame["d"]).to_list()
    for result in (direct, nested, series):
        assert isinf(result[0]) and copysign(1, result[0]) == 1
        assert isnan(result[1])
        assert isinf(result[2]) and copysign(1, result[2]) == -1
        assert isinf(result[3]) and copysign(1, result[3]) == -1
        assert result[4] is None

    missing = pk.DataFrame({"a": [None], "b": [None]})
    result = missing.select(pk.col("a") / pk.col("b"))
    assert result.schema == {"a": pk.Float64}
    assert result.rows() == [(None,)]


def test_expression_floor_division_and_remainder(pk):
    frame = pk.DataFrame({"a": [7, -7, None, 4], "b": [3, 3, 2, 0]})
    a, b = pk.col("a"), pk.col("b")
    result = frame.select(
        quotient=a // b, remainder=a % b, reflected=7 // b, reflected_mod=7 % b
    )
    assert result.rows() == [
        (2, 1, 2, 1),
        (-3, 2, 2, 1),
        (None, None, 3, 1),
        (None, None, None, None),
    ]
    assert result.dtypes == [pk.Int64] * 4
    assert frame.head(0).select(quotient=a // b, remainder=a % b).dtypes == [
        pk.Int64,
        pk.Int64,
    ]


def test_expression_adds_strings_and_boolean_numbers(pk):
    frame = pk.DataFrame(
        {
            "label": ["base", None, "new"],
            "n": [2, 3, None],
            "extra": [True, False, True],
        }
    )
    result = frame.select(
        label=pk.col("label") + "-id",
        n=pk.col("n") + pk.col("extra"),
        reverse="id-" + pk.col("label"),
    )
    assert result.rows() == [
        ("base-id", 3, "id-base"),
        (None, 3, None),
        ("new-id", None, "id-new"),
    ]
    assert result.dtypes == [pk.String, pk.Int64, pk.String]


def test_expression_arithmetic_pairs_list_elements(pk):
    frame = pk.DataFrame({"a": [[6, None], [], None], "b": [[3, 5], [], [4]]})
    a, b = pk.col("a"), pk.col("b")
    result = frame.select(total=a + b, ratio=a / b)
    assert result.rows() == [([9, None], [2.0, None]), ([], []), (None, None)]
    assert result.dtypes == [pk.List(pk.Int64), pk.List(pk.Float64)]


def test_null_safe_equality_in_projections_filters_and_series(pk):
    frame = pk.DataFrame(
        {
            "a": [None, None, 1.0, float("nan")],
            "b": [None, 1.0, 1.0, float("nan")],
        }
    )
    a, b = pk.col("a"), pk.col("b")
    equal, unequal = a.eq_missing(b), a.ne_missing(b)
    assert frame.select(same=equal, different=unequal).rows() == [
        (True, False),
        (False, True),
        (True, False),
        (True, False),
    ]
    assert frame.filter(unequal).rows() == [(None, 1.0)]
    assert frame.filter(a.eq_missing(None))["b"].to_list() == [None, 1.0]
    assert frame.filter(pk.lit(None).ne_missing(a)).height == 2
    assert frame["a"].eq_missing(frame["b"]).to_list() == [
        True,
        False,
        True,
        True,
    ]
    assert frame["a"].ne_missing(frame["b"]).to_list() == [
        False,
        True,
        False,
        False,
    ]


def test_series_comparisons_and_boolean_filters(pk):
    orders = pk.DataFrame(
        {"n": [1, None, 3, 5], "paid": [True, True, None, False]}
    )
    amounts = orders["n"]
    mask = amounts.gt(1)
    assert mask.dtype == pk.Boolean
    assert mask.to_list() == [False, None, True, True]
    assert orders.filter(mask).rows() == [(3, None), (5, False)]
    assert orders.filter(mask & orders["paid"].is_not_null()).rows() == [
        (5, False)
    ]
    assert amounts.filter(mask | amounts.is_null()).to_list() == [None, 3, 5]
    assert orders.filter(~pk.Series([False])).rows() == orders.rows()
    assert orders.filter((True, False, False, True)).rows() == [
        (1, True),
        (5, False),
    ]
    assert orders.head(0).filter(pk.Series([True])).schema == orders.schema
    assert amounts.lt(pk.Series([3])).to_list() == [True, None, False, False]


def test_filter_rejects_non_boolean_or_misaligned_series(piko):
    frame = piko.DataFrame({"x": [1, 2, 3]})
    assert "Boolean Series" in error_message(
        TypeError, lambda: frame.filter(piko.Series([1, 0, 1]))
    )
    assert "filter mask length 2" in error_message(
        ValueError, lambda: frame.filter(piko.Series([True, False]))
    )


def test_selectors_operate_on_column_sets(pk):
    cs = pk.selectors
    frame = pk.DataFrame(
        {"f": [0.5], "other": ["x"], "n": [5], "flag": [True]}
    )
    floating = cs.by_dtype(pk.Float64)
    assert frame.select(cs.numeric() - floating).to_dicts() == [{"n": 5}]
    assert frame.select(cs.numeric() & floating).columns == ["f"]
    assert frame.select(cs.boolean() | cs.numeric()).columns == [
        "f",
        "n",
        "flag",
    ]
    assert frame.select(cs.numeric() ^ floating).columns == ["n"]
    assert frame.select(~cs.numeric()).columns == ["other", "flag"]
    assert frame.select(cs.all().exclude("^f.*$")).columns == ["other", "n"]


def test_expression_operands_resolve_names_and_series(pk):
    frame = pk.DataFrame(
        {
            "sku": ["cc", "aa", "zz"],
            "allowed": [["cc"], ["xx"], ["zz"]],
            "lower": ["bb", "aa", "aa"],
            "upper": ["dd", "bb", "zz"],
            "keep": [True, False, True],
        }
    )
    sku = pk.col("sku")
    assert frame.filter(sku.is_in("allowed")).get_column("sku").to_list() == [
        "cc",
        "zz",
    ]
    assert frame.filter(sku.is_between("lower", "upper")).height == 3
    assert frame.filter("keep").get_column("sku").to_list() == ["cc", "zz"]
    assert frame.select(sku.eq(pk.Series(["cc", "aa", "xx"]))).rows() == [
        (True,),
        (True,),
        (False,),
    ]
    assert frame.select(sku.filter(pk.Series([True, False, True]))).rows() == [
        ("cc",),
        ("zz",),
    ]
    assert frame.select(
        sku.is_in(pk.lit(pk.Series(["aa"])).implode())
    ).rows() == [
        (False,),
        (True,),
        (False,),
    ]


def test_membership_rejects_mismatched_boolean_and_numeric_values(piko):
    frame = piko.DataFrame({"n": [1], "options": [[True]]})
    for domain in ([True], "options"):
        assert "is_in cannot check" in error_message(
            TypeError,
            lambda domain=domain: frame.select(piko.col("n").is_in(domain)),
        )


def test_wildcard_and_multi_column_selectors(pk):
    frame = pk.DataFrame({"n": [2, 1, 4], "v": [10, 20, 30], "z": [4, 3, 2]})
    assert frame.select(pk.col("*")).rows() == frame.rows()
    assert frame.select(pk.col("v", "n") * 2).columns == ["v", "n"]
    assert frame.select(pk.col(["n", "z"]) + 1).rows() == [
        (3, 5),
        (2, 4),
        (5, 3),
    ]
    assert frame.select(pk.col("n", "n")).columns == ["n"]
    assert frame.select(pk.col([])).shape == (0, 0)
    assert frame.with_columns(pk.col("n", "v") + 1).rows()[0] == (3, 11, 4)


def test_literal_star_access_and_filter_expansion(piko):
    frame = piko.DataFrame({"*": [True, False], "a": [1, 2]})
    assert frame.select(piko.col("*")).columns == ["*", "a"]
    assert frame.select("*").rows() == [(True,), (False,)]
    assert frame.filter(**{"*": True}).rows() == [(True, 1)]
    assert "exactly one" in error_message(
        ValueError, lambda: frame.filter(piko.col("*"))
    )


def test_multiple_filters_read_original_frame(pk):
    orders = pk.DataFrame({"n": [None, 4, 6, 8], "team": ["a", "a", "b", "a"]})
    x = pk.col("n")
    assert orders.filter(x.gt(x.mean()), team="a").rows() == [(8, "a")]
    mask = orders["n"].is_not_null()
    assert orders.filter(mask, [False, True, True, False], x.gt(4)).rows() == [
        (6, "b")
    ]
    assert orders.filter([x.gt(4), pk.col("team").eq("a")]).rows() == [
        (8, "a")
    ]
    assert orders.filter().rows() == orders.rows()
    assert orders.filter(False, x.gt(1)).height == 0


def test_horizontal_reductions_with_selectors_and_nulls(pk):
    data = pk.DataFrame(
        {
            "n": [2, None, 4, None],
            "v": [10, 20, None, None],
            "z": [4, 3, 2, None],
        }
    )
    assert data.sum_horizontal().name == "sum"
    assert data.sum_horizontal().to_list() == [16, 23, 6, 0]
    assert data.mean_horizontal(ignore_nulls=False).to_list() == [
        16 / 3,
        None,
        None,
        None,
    ]
    projected = data.select(
        total=pk.sum_horizontal(pk.col("n", "v"), 1),
        mean=pk.mean_horizontal(pk.col("*")),
    )
    assert projected.rows() == [(13, 16 / 3), (21, 11.5), (5, 3.0), (1, None)]
    assert data.head(0).mean_horizontal().dtype == pk.Float64
    assert data.head(0).mean_horizontal().to_list() == []


def test_horizontal_stack_and_padding(pk):
    left = pk.DataFrame({"a": [1, 2]})
    right = pk.DataFrame({"b": ["x", "y"]})
    assert left.hstack(right.get_columns()).rows() == [(1, "x"), (2, "y")]
    assert left.hstack(right).rows() == [(1, "x"), (2, "y")]
    assert pk.concat([left, right], how="horizontal").columns == ["a", "b"]
    assert pk.concat(
        [right.head(1), left], how="horizontal_extend"
    ).rows() == [("x", 1), (None, 2)]
    assert (
        pk.concat([pk.DataFrame({}), left], how="horizontal").rows()
        == left.rows()
    )


def test_horizontal_stacking_and_reduction_errors(piko):
    left = piko.DataFrame({"a": [1, 2]})
    right = piko.DataFrame({"b": [3]})
    assert "equal heights" in error_message(
        ValueError, lambda: piko.concat([left, right], how="horizontal")
    )
    assert "equal heights" in error_message(
        ValueError, lambda: left.hstack(right)
    )
    assert "duplicate column" in error_message(
        ValueError, lambda: left.hstack(left)
    )
    assert "at least one" in error_message(
        ValueError, lambda: piko.DataFrame({}).sum_horizontal()
    )
    big = piko.DataFrame({"a": [2**62], "b": [2**62]})
    assert "signed 64 bits" in error_message(
        OverflowError, lambda: big.sum_horizontal()
    )


def test_horizontal_sum_of_strings_and_durations(pk):
    from datetime import timedelta

    text = pk.DataFrame({"first": ["a", None], "second": ["b", None]})
    assert text.sum_horizontal().to_list() == ["ab", ""]
    one_day = timedelta(days=1)
    elapsed = pk.DataFrame(
        {"first": [one_day, None], "second": [one_day, None]}
    )
    assert elapsed.sum_horizontal().to_list() == [2 * one_day, timedelta(0)]


def test_horizontal_reductions_compose_with_aggregation(pk):
    frame = pk.DataFrame(
        {"g": ["a", "a", "b"], "n": [2, None, 4], "v": [10, 20, None]}
    )
    row_total = pk.sum_horizontal(pk.selectors.numeric())
    result = frame.group_by("g", maintain_order=True).agg(
        total=row_total.sum()
    )
    assert result.rows() == [("a", 32), ("b", 4)]
    assert frame.filter(row_total.gt(10)).rows() == [
        ("a", 2, 10),
        ("a", None, 20),
    ]


def test_null_fill_strategies_follow_partition_order(pk):
    data = pk.DataFrame(
        {
            "team": ["a", "b", "a", "a", "b", "a", "b", "a"],
            "t": [3, 1, 1, 2, 3, 5, 2, 4],
            "x": [None, 5, -5, None, None, 2, None, None],
        }
    )
    x = pk.col("x")
    result = data.select(
        forward=x.forward_fill(limit=2).over("team", order_by="t"),
        backward=x.backward_fill(limit=1).over("team", order_by="t"),
        average=x.fill_null(strategy="mean").over("team"),
    )
    assert result.rows() == [
        (-5, None, -1),
        (5, 5, 5),
        (-5, -5, -5),
        (-5, None, -1),
        (5, None, 5),
        (2, 2, 2),
        (5, None, 5),
        (None, 2, -1),
    ]
    assert pk.Series("s", ["a", None, None, "b"]).forward_fill(
        1
    ).to_list() == ["a", "a", None, "b"]
    assert pk.Series("s", ["a", None, None, "b"]).backward_fill(
        1
    ).to_list() == ["a", None, "b", "b"]


def test_replacement_maps_preserve_or_change_dtype(pk):
    data = pk.DataFrame({"n": [1, 2, 3, None], "fallback": [9, 8, 7, 6]})
    n = pk.col("n")
    result = data.select(
        plain=n.replace({1: 5.5, None: 4}),
        strict=n.replace_strict([1, 2], ["one", "two"], default="other"),
        fallback=n.replace_strict(
            1, 10, default=pk.col("fallback"), return_dtype=pk.Int64
        ),
        repeated=n.replace([1, 3], [4]),
    )
    assert result.rows() == [
        (5, "one", 10, 4),
        (2, "two", 8, 2),
        (3, "other", 7, 4),
        (4, "other", 6, None),
    ]
    assert result.schema["plain"] == pk.Int64
    assert result.schema["strict"] == pk.String
    assert data["n"].replace({None: 0}).to_list() == [1, 2, 3, 0]
    assert data["n"].replace_strict({1: 4}, default=None).to_list() == [
        4,
        None,
        None,
        None,
    ]


def test_fill_and_replace_validate_arguments(piko):
    x = piko.col("x")
    frame = piko.DataFrame({"x": [1, 2, None]})
    assert "either" in error_message(
        ValueError, lambda: x.fill_null(0, strategy="forward")
    )
    assert "non-negative" in error_message(
        ValueError, lambda: x.forward_fill(-1)
    )
    assert "distinct" in error_message(
        ValueError, lambda: frame.select(x.replace([1, 1], [4, 5]))
    )
    assert "incomplete mapping" in error_message(
        ValueError, lambda: frame.select(x.replace_strict({1: 4}))
    )
    assert frame.select(x.replace_strict({1: 4, 2: 8})).rows() == [
        (4,),
        (8,),
        (None,),
    ]


def test_empty_group_preserves_replacement_schema(pk):
    data = pk.DataFrame({"team": ["a"], "x": [1]}).head(0)
    label = pk.col("x").replace_strict(1, "one")
    assert data.group_by("team").agg(label.first()).schema["x"] == pk.String


def test_ordered_differences_respect_group_boundaries(pk):
    data = pk.DataFrame(
        {
            "account": ["a", "b", "a", "b", "a"],
            "t": [3, 2, 1, 1, 2],
            "x": [40, 17, 10, 5, None],
        }
    )
    x = pk.col("x").forward_fill()
    result = data.select(
        delta=x.diff().over("account", order_by="t"),
        future=x.diff(-1).over("account", order_by="t"),
        change=x.pct_change().over("account", order_by="t"),
    )
    assert result.rows() == [
        (30, None, 3.0),
        (12, None, 2.4),
        (None, 0, None),
        (None, -12, None),
        (0, -30, 0.0),
    ]
    assert data["x"].diff(null_behavior="drop").to_list() == [
        -23,
        -7,
        -5,
        None,
    ]


def test_change_preserves_nulls_and_ieee_zero_denominators(pk):
    from datetime import date, timedelta
    from math import isinf, isnan

    values = pk.Series("x", [0, 0, -2, 0, 3, None, 6])
    change = values.pct_change().to_list()
    assert change[0] is None
    assert isnan(change[1])
    assert isinf(change[2]) and change[2] < 0
    assert change[3] == -1.0
    assert isinf(change[4]) and change[4] > 0
    assert change[5:] == [None, None]
    dates = pk.Series("day", [date(2024, 1, 1), date(2024, 1, 4), None])
    assert dates.diff().to_list() == [None, timedelta(days=3), None]


def test_change_offsets_and_empty_schema(piko):
    data = piko.DataFrame({"n": [2, 3], "offset": [1, 2]})
    n = piko.col("n")
    assert data.select(n.diff(piko.col("offset").last())).rows() == [
        (None,),
        (None,),
    ]
    assert "single offset" in error_message(
        ValueError, lambda: data.select(n.diff(piko.col("offset")))
    )
    assert data.select(n.diff(5, null_behavior="drop")).shape == (0, 1)
    assert data.head(0).select(n.pct_change()).schema["n"] == piko.Float64


def test_percent_change_uses_epoch_for_temporal_values(pk):
    from datetime import date, datetime, timedelta, timezone

    days = pk.Series("t", [date(1970, 1, 2), date(1970, 1, 3)])
    assert days.pct_change().to_list() == [None, 1.0]
    offset = timezone(timedelta(hours=2))
    timestamps = pk.Series(
        "t",
        [
            datetime(1970, 1, 1, 2, 0, 2, tzinfo=offset),
            datetime(1970, 1, 1, 2, 0, 4, tzinfo=offset),
        ],
    )
    assert timestamps.pct_change().to_list() == [None, 1.0]


def test_float16_rolling_statistics_widen_without_rounding_the_result(pk):
    from math import sqrt

    values = pk.Series("x", [2048, 2050, None], dtype=pk.Float16)
    mean = values.rolling_mean(2)
    std = values.rolling_std(2)
    assert mean.dtype == std.dtype == pk.Float64
    assert mean.to_list() == [None, 2049.0, None]
    assert std.to_list() == [None, sqrt(2.0), None]
    assert values.rolling_sum(2).dtype == pk.Float16
    assert values.cast(pk.Float32).rolling_mean(2).dtype == pk.Float32


def test_partitioned_float16_rolling_schema_matches_execution(piko):
    from math import sqrt

    frame = piko.DataFrame(
        {"g": [1, 2, 1, 2], "x": [2048, 4, 2050, 8]},
        schema={"g": piko.Int8, "x": piko.Float16},
    )
    x = piko.col("x")
    query = frame.lazy().select(
        mean=x.rolling_mean(2).over("g"),
        std=x.rolling_std(2).over("g"),
    )
    schema = {"mean": piko.Float64, "std": piko.Float64}
    assert query.collect_schema() == schema
    result = query.collect()
    assert result.schema == schema
    assert result.rows() == [
        (None, None),
        (None, None),
        (2049.0, sqrt(2.0)),
        (6.0, sqrt(8.0)),
    ]


def test_rolling_float_cancellation(pk):
    x = pk.col("x")
    frame = pk.DataFrame({"x": [1e16, 1.0, -1e16]})
    assert frame.select(
        total=x.sum(),
        mean=x.mean(),
        rolling_total=x.rolling_sum(3).last(),
        rolling_mean=x.rolling_mean(3).last(),
    ).rows() == [(0.0, 0.0, 0.0, 0.0)]

    # Two small additions survive compensation even though either rounds away.
    values = pk.Series([1e16, 1.0, None, 1.0, -1e16])
    assert values.rolling_sum(5, min_samples=4)[-1] == 2.0
    assert values.rolling_mean(5, min_samples=4)[-1] == 0.5

    inf = float("inf")
    values = pk.Series([inf, 1.0, 2.0, -inf, 3.0, 4.0])
    assert values.rolling_sum(2).to_list() == [None, inf, 3.0, -inf, -inf, 7.0]


def test_sliding_float_windows_recover_after_values_leave(pk):
    from math import isnan

    s = pk.Series([1e16, 1.0, 2.0, 3.0])
    assert s.rolling_sum(2).to_list() == [None, 1e16, 3.0, 5.0]
    values = pk.Series([0.25, None, 0.75, float("inf"), 1.25, 1.75])
    std = values.rolling_std(3, center=True, min_samples=1, ddof=0).to_list()
    assert std[:2] == [0.0, 0.25]
    assert all(isnan(value) for value in std[2:5])
    assert std[5] == 0.25


def test_fixed_windows_match_null_and_center_rules(pk):
    s = pk.Series("x", [None, None, 5, None, None, 7], dtype=pk.Int64)
    assert s.rolling_sum(2, min_samples=0).to_list() == [0, 0, 5, 5, 0, 7]
    assert s.rolling_min(4, min_samples=1, center=True).to_list() == [
        None,
        5,
        5,
        5,
        5,
        7,
    ]
    assert s.rolling_max(4, min_samples=1, center=True).to_list() == [
        None,
        5,
        5,
        5,
        7,
        7,
    ]
    assert s.rolling_std(4, min_samples=1, center=True, ddof=0).to_list() == [
        None,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
    ]
    assert s.rolling_std(4, min_samples=1, ddof=1).to_list()[:5] == [None] * 5


def test_rolling_extrema_preserve_temporal_types(pk):
    from datetime import date

    first, second = date(2024, 1, 1), date(2024, 1, 2)
    s = pk.Series("day", [second, first, None, second])
    assert s.rolling_min(2, min_samples=1).to_list() == [
        second,
        first,
        first,
        second,
    ]
    assert s.rolling_min(2).dtype == pk.Date


def test_rolling_datetime_extrema_order_fixed_offsets_by_instant(piko):
    from datetime import datetime, timedelta, timezone

    utc = timezone(timedelta(0))
    plus_two = timezone(timedelta(hours=2))
    early = datetime(2026, 1, 1, 10, tzinfo=plus_two)
    late = datetime(2026, 1, 1, 9, tzinfo=utc)
    same = datetime(2026, 1, 1, 8, tzinfo=utc)
    values = piko.Series([early, late, same, None])
    lows = values.rolling_min(3, min_samples=1).to_list()
    assert lows == [early, early, early, same]
    assert lows[2].utcoffset() == timedelta(hours=2)
    assert values.rolling_max(3, min_samples=1).to_list() == [
        early,
        late,
        late,
        late,
    ]


def test_rolling_invalid_window_and_integer_overflow(piko):
    s = piko.Series("x", [2**62, 2**62])
    assert "positive integer" in error_message(
        ValueError, lambda: s.rolling_sum(0)
    )
    assert "min_samples" in error_message(
        ValueError, lambda: s.rolling_max(2, min_samples=3)
    )
    assert "signed 64 bits" in error_message(
        OverflowError, lambda: s.rolling_sum(2)
    )
    empty = piko.Series("x", [], dtype=piko.Int64)
    assert empty.rolling_std(3).dtype == piko.Float64
    assert empty.rolling_std(3).to_list() == []


def test_centered_integer_windows_with_partial_edges(pk):
    numbers = pk.Series("x", [None, 4, 6, None, 2])
    assert numbers.rolling_sum(4, center=True, min_samples=1).to_list() == [
        4,
        10,
        10,
        12,
        8,
    ]
    assert (
        numbers.rolling_mean(11, center=True, min_samples=2).to_list()
        == [4.0] * 5
    )


def test_rolling_extrema_expire_nan_and_nulls(pk):
    from math import isnan

    s = pk.Series("x", [3.0, float("nan"), None, 2.0, -1.0, None])
    minimum = s.rolling_min(3, min_samples=1, center=True).to_list()
    maximum = s.rolling_max(3, min_samples=1, center=True).to_list()
    assert all(isnan(value) for value in minimum[:3])
    assert all(isnan(value) for value in maximum[:3])
    assert minimum[3:] == [-1.0, -1.0, -1.0]
    assert maximum[3:] == [2.0, 2.0, -1.0]


def test_nested_windows_keep_the_inner_order_and_partition_keys(pk):
    frame = pk.DataFrame(
        {
            "account": [1, 1, 1, 2],
            "kind": ["g", "h", "g", "g"],
            "time": [10, 5, 0, 9],
            "amount": [1, 2, 3, 7],
        }
    )
    previous = pk.col("amount").shift().over("kind", order_by="time")
    assert frame.select(previous.over("account")).rows() == [
        (3,),
        (None,),
        (None,),
        (None,),
    ]
    assert frame.group_by("account", maintain_order=True).agg(
        previous
    ).rows() == [(1, [3, None, None]), (2, [None])]


def test_rolling_sum_checks_only_emitted_totals(piko):
    limit = 2**63 - 1
    s = piko.Series("x", [limit, 1, -1, limit])
    assert s.rolling_sum(3).to_list() == [None, None, limit, limit]


def test_account_balance_cleaning_and_rolling_pipeline(pk):
    from datetime import datetime

    frame = pk.DataFrame(
        {
            "account": ["a", "b", "a", "a", "b", "a", "b"],
            "ts": [datetime(2025, 1, day) for day in [4, 2, 1, 3, 1, 2, 3]],
            "balance": [20, 6, 10, None, 4, -999, 12],
        }
    )
    ordered = {"order_by": "ts"}
    clean = pk.col("clean")
    result = (
        frame.with_columns(
            clean=pk.col("balance")
            .replace(-999, None)
            .forward_fill()
            .over("account", **ordered),
        )
        .with_columns(
            delta=clean.diff().over("account", **ordered),
            relative=clean.pct_change().over("account", **ordered),
            recent=clean.rolling_sum(2, min_samples=1).over(
                "account", **ordered
            ),
        )
        .select("account", "clean", "delta", "relative", "recent")
    )
    assert result.rows() == [
        ("a", 20, 10, 1.0, 30),
        ("b", 6, 2, 0.5, 10),
        ("a", 10, None, None, 10),
        ("a", 10, 0, 0.0, 20),
        ("b", 4, None, None, 4),
        ("a", 10, 0, 0.0, 20),
        ("b", 12, 6, 1.0, 18),
    ]


def test_temporal_casts_use_explicit_epoch_units(pk):
    from datetime import date, datetime, timedelta

    frame = pk.DataFrame({"n": [-1, 0, 1, None]})
    n = pk.col("n")
    converted = frame.select(
        day=n.cast(pk.Date),
        instant=n.cast(pk.Datetime),
        elapsed=n.cast(pk.Duration),
    )
    assert converted.rows()[0] == (
        date(1969, 12, 31),
        datetime(1969, 12, 31, 23, 59, 59, 999999),
        timedelta(microseconds=-1),
    )
    assert converted.cast(pk.Int64).rows() == [
        (-1, -1, -1),
        (0, 0, 0),
        (1, 1, 1),
        (None, None, None),
    ]
    assert pk.Series([86_400_000_000]).cast(pk.Datetime)[0] == datetime(
        1970, 1, 2
    )


def test_iso_temporal_parsing_does_not_infer_epoch_units(piko):
    from datetime import date, datetime

    frame = piko.DataFrame({"x": ["0", "86400000000", "20240229"]})
    x = piko.col("x")
    assert frame.select(
        day=x.cast(piko.Date, strict=False),
        instant=x.str.to_datetime(strict=False),
    ).rows() == [
        (None, None),
        (None, None),
        (date(2024, 2, 29), datetime(2024, 2, 29)),
    ]
    assert "ISO date" in error_message(
        ValueError,
        lambda: piko.read_csv(
            b"x\n86400000000\n", schema={"x": piko.Datetime}
        ),
    )


def test_repeated_iso_text_preserves_requested_temporal_dtype(pk):
    from datetime import date, datetime

    f = pk.DataFrame({"s": ["2024-02-29", None, "2024-02-29"]})
    x = pk.col("s").str
    result = f.select(day=x.to_date(), instant=x.to_datetime())
    value = (date(2024, 2, 29), datetime(2024, 2, 29))
    assert result.rows() == [value, (None, None), value]


def test_iso_week_dates_and_basic_timestamps(piko):
    from datetime import date, datetime, timedelta, timezone

    values = ["2024-W09-4", "2020W537", "2019-W01", "2021-W53-1"]
    expected = [date(2024, 2, 29), date(2021, 1, 3), date(2018, 12, 31), None]
    assert (
        piko.Series(values).cast(piko.Date, strict=False).to_list() == expected
    )

    x = piko.col("x")
    frame = piko.DataFrame(
        {
            "x": [
                "20240229T120000",
                "2024-02-29T12",
                "2024-W09-4T1234Z",
                "20240229T123456,1234567-0130",
                "2024-W09-4T25:00",
            ]
        }
    )
    expected = [
        datetime(2024, 2, 29, 12),
        datetime(2024, 2, 29, 12),
        datetime(2024, 2, 29, 12, 34, tzinfo=timezone(timedelta(0))),
        datetime(
            2024,
            2,
            29,
            12,
            34,
            56,
            123456,
            tzinfo=timezone(-timedelta(minutes=90)),
        ),
        None,
    ]
    assert (
        frame.select(x.str.to_datetime(strict=False))["x"].to_list()
        == expected
    )
    assert (
        frame.select(x.cast(piko.Datetime, strict=False))["x"].to_list()
        == expected
    )
    assert error_message(ValueError, lambda: piko.lit("2021-W53-1", piko.Date))


def test_iso_offset_fields_are_validated_before_normalization(piko):
    from datetime import timedelta

    source = "2024-02-29T12:00:00"
    for offset in ("+01:60", "-010260", "+24", "+00:00:00.0000001"):
        series = piko.Series([source + offset])
        assert error_message(
            ValueError, lambda series=series: series.cast(piko.Datetime)
        )
        assert series.cast(piko.Datetime, strict=False).to_list() == [None]

    valid = piko.Series([source + "-01:59:59.0000000"]).cast(piko.Datetime)
    assert valid[0].utcoffset() == -timedelta(hours=1, minutes=59, seconds=59)


def test_datetime_difference_and_extrema_use_elapsed_time(pk):
    from datetime import datetime, timedelta, timezone

    hour = timedelta(hours=1)
    early = datetime(2025, 10, 26, 2, 30, tzinfo=timezone(2 * hour))
    late = datetime(2025, 10, 26, 2, 30, tzinfo=timezone(hour))
    data = pk.DataFrame({"t": [late, early]})
    t = pk.col("t")
    assert data.select(
        span=t.max() - t.min(), change=t.diff().last()
    ).rows() == [(hour, -hour)]


def test_date_subtraction_floors_the_signed_offset(pk):
    from datetime import date, timedelta

    frame = pk.DataFrame({"day": [date(2025, 2, 1), None]})
    day = pk.col("day")
    hour = timedelta(hours=1)
    assert frame.select(early=day - hour, late=day - (-hour)).rows() == [
        (date(2025, 1, 31), date(2025, 2, 1)),
        (None, None),
    ]


def test_calendar_truncation_preserves_date_and_fixed_offset_datetime(pk):
    from datetime import date, datetime, timedelta, timezone

    tz = timezone(timedelta(hours=2))
    frame = pk.DataFrame(
        {
            "day": [date(1969, 12, 31), date(2025, 2, 28), None],
            "ts": [
                datetime(2025, 2, 28, 16, 45, tzinfo=tz),
                None,
                datetime(2025, 3, 1, 2, tzinfo=tz),
            ],
        }
    )
    day = pk.col("day")
    result = frame.select(
        week=day.dt.truncate("1w"),
        month=day.dt.truncate("1mo"),
        hour=pk.col("ts").dt.truncate(timedelta(hours=2)),
    )
    assert result.rows() == [
        (
            date(1969, 12, 29),
            date(1969, 12, 1),
            datetime(2025, 2, 28, 16, tzinfo=tz),
        ),
        (date(2025, 2, 24), date(2025, 2, 1), None),
        (None, None, datetime(2025, 3, 1, 2, tzinfo=tz)),
    ]
    assert result.schema["week"] == pk.Date


def test_month_end_dynamic_windows_match_anchor_rules(pk):
    from datetime import date

    frame = pk.DataFrame(
        {
            "day": [
                date(2025, 1, 31),
                date(2025, 2, 28),
                date(2025, 3, 30),
                date(2025, 3, 31),
            ],
            "x": [1, 2, 3, 4],
        }
    )
    for anchor, expected in (
        ("datapoint", [[1], [2], [4]]),
        ("window", [[1], [2], [3, 4]]),
    ):
        result = frame.group_by_dynamic(
            "day", every="1mo", start_by=anchor
        ).agg(pk.col("x"))
        assert result["x"].to_list() == expected


def test_dynamic_date_windows_have_explicit_boundaries(pk):
    from datetime import date, datetime

    frame = pk.DataFrame(
        {
            "team": ["a", "b", "a", "b", "a"],
            "day": [date(2025, 1, d) for d in [1, 1, 2, 4, 4]],
            "x": [1, 10, 2, 20, 4],
        }
    )
    plan = frame.group_by_dynamic(
        "day",
        every="2d",
        period="3d",
        group_by="team",
        include_boundaries=True,
        label="right",
    )
    result = plan.agg(total=pk.col("x").sum(), n=pk.len()).sort("team", "day")
    assert result.columns == [
        "team",
        "_lower_boundary",
        "_upper_boundary",
        "day",
        "total",
        "n",
    ]
    assert result.rows() == [
        (
            "a",
            datetime(2024, 12, 31),
            datetime(2025, 1, 3),
            date(2025, 1, 3),
            3,
            2,
        ),
        (
            "a",
            datetime(2025, 1, 2),
            datetime(2025, 1, 5),
            date(2025, 1, 5),
            6,
            2,
        ),
        (
            "a",
            datetime(2025, 1, 4),
            datetime(2025, 1, 7),
            date(2025, 1, 7),
            4,
            1,
        ),
        (
            "b",
            datetime(2024, 12, 31),
            datetime(2025, 1, 3),
            date(2025, 1, 3),
            10,
            1,
        ),
        (
            "b",
            datetime(2025, 1, 2),
            datetime(2025, 1, 5),
            date(2025, 1, 5),
            20,
            1,
        ),
        (
            "b",
            datetime(2025, 1, 4),
            datetime(2025, 1, 7),
            date(2025, 1, 7),
            20,
            1,
        ),
    ]
    assert plan.agg(pk.col("x").max()).sort("team", "day")["x"].to_list() == [
        2,
        4,
        4,
        10,
        20,
        20,
    ]


def test_windows_aggregate_the_computed_index(pk):
    frame = pk.DataFrame({"t": [1, 3, 5]})
    index = pk.col("t") + 1
    assert frame.group_by_dynamic(index, every="2i").agg(
        total=pk.col("t").sum()
    ).rows() == [(2, 2), (4, 4), (6, 6)]
    assert frame.rolling(index, period="3i").agg(
        total=pk.col("t").sum()
    ).rows() == [(2, 2), (4, 6), (6, 10)]
    assert frame.group_by_dynamic(index.alias("axis"), every="2i").agg(
        transformed=pk.col("axis").sum(), original=pk.col("t").sum()
    ).rows() == [(2, 2, 1), (4, 4, 3), (6, 6, 5)]


def test_shift_promotes_fill_values(pk):
    from datetime import date, datetime

    frame = pk.DataFrame(
        {"n": [1, 2, 4], "day": [date(2025, 1, i) for i in (1, 2, 3)]}
    )
    n = pk.col("n")
    result = frame.select(
        n.shift(fill_value=n.mean()),
        pk.col("day").shift(-1, fill_value=datetime(2025, 1, 4, 12)),
    )
    assert result.schema["n"] == pk.Float64
    assert result.schema["day"] == pk.Datetime
    assert result.rows() == [
        (7 / 3, datetime(2025, 1, 2)),
        (1.0, datetime(2025, 1, 3)),
        (2.0, datetime(2025, 1, 4, 12)),
    ]


def test_rolling_month_windows_keep_ties_and_original_end(pk):
    from datetime import date

    frame = pk.DataFrame(
        {
            "day": [
                date(2025, 1, 31),
                date(2025, 2, 28),
                date(2025, 3, 31),
                date(2025, 3, 31),
            ],
            "x": [1, 2, 3, 4],
        }
    )
    result = frame.rolling("day", period="1mo").agg(pk.col("x").sum())
    assert result["x"].to_list() == [1, 3, 7, 7]


def test_rolling_empty_windows_have_aggregation_results(pk):
    from datetime import date

    frame = pk.DataFrame(
        {"day": [date(2025, 1, 1), date(2025, 1, 7)], "x": [1, 2]}
    )
    result = frame.rolling("day", period="1d", offset="0d").agg(
        n=pk.len(),
        total=pk.col("x").sum(),
        values=pk.col("x").implode(),
    )
    assert result.rows() == [
        (date(2025, 1, 1), 0, 0, []),
        (date(2025, 1, 7), 0, 0, []),
    ]
    assert frame.head(0).rolling("day", period="1d").agg(n=pk.len()).shape == (
        0,
        2,
    )


def test_time_windows_reject_invalid_index_and_intervals(piko):
    from datetime import date, timedelta

    unsorted = piko.DataFrame({"day": [date(2025, 1, 2), date(2025, 1, 1)]})
    assert "sorted" in error_message(
        ValueError, lambda: unsorted.rolling("day", period="7d")
    )
    frame = unsorted.sort("day")
    assert "whole-day" in error_message(
        ValueError, lambda: frame.group_by_dynamic("day", every="3h")
    )
    assert "positive" in error_message(
        ValueError, lambda: frame.rolling("day", period=timedelta(0))
    )
    missing = piko.DataFrame({"day": [date(2025, 1, 1), None]})
    assert "cannot contain nulls" in error_message(
        ValueError, lambda: missing.rolling("day", period="1d")
    )
    assert "exactly one" in error_message(
        ValueError, lambda: frame.rolling(piko.col([]), period="1d")
    )


def test_sparse_integer_windows_skip_empty_intervals(pk):
    frame = pk.DataFrame({"t": [1, 2, 10**12], "x": [1, 3, 2]})
    result = frame.group_by_dynamic("t", every="1i").agg(pk.col("x").sum())
    assert result.rows() == [(1, 1), (2, 3), (10**12, 2)]
    assert frame.rolling("t", period="2i").agg(pk.col("x").sum())[
        "x"
    ].to_list() == [1, 4, 2]


def test_overlapping_windows_sum_and_count_interleaved_groups(pk):
    frame = pk.DataFrame(
        {
            "key": ["a", "b"] * 8,
            "t": [i // 2 for i in range(16)],
            "v": [1, 4, None, 2, 3, None, 1, 5] * 2,
        }
    )
    plan = frame.rolling("t", period="4i", group_by="key")
    result = plan.agg(pk.col("v").sum().alias("total"), n=pk.col("v").count())
    assert result.sort("key", "t").select("total", "n").rows() == [
        (1, 1),
        (1, 1),
        (4, 2),
        (5, 3),
        (5, 3),
        (5, 3),
        (5, 3),
        (5, 3),
        (4, 1),
        (6, 2),
        (6, 2),
        (11, 3),
        (11, 3),
        (11, 3),
        (11, 3),
        (11, 3),
    ]
    # Reusing a plan can introduce source columns absent in the first aggregation.
    again = plan.agg(ticks=pk.col("t"), first=pk.col("v").first()).sort(
        "key", "t"
    )
    assert again.select("ticks", "first").rows()[5] == ([2, 3, 4, 5], 3)


def test_overlapping_window_means_skip_nulls_and_empty_windows(pk):
    data = pk.DataFrame(
        {
            "t": list(range(10)),
            "v": [None, None, 2, 4, None, 6, 8, None, None, None],
        }
    )
    result = data.rolling("t", period="3i", offset="0i").agg(
        pk.col("v").mean()
    )
    assert result["v"].to_list() == [
        3.0,
        3.0,
        5.0,
        7.0,
        7.0,
        8.0,
        None,
        None,
        None,
        None,
    ]


def test_overlapping_window_extrema_skip_nans_and_keep_empty_groups(pk):
    import math

    data = pk.DataFrame(
        {
            "t": list(range(10)),
            "v": [
                0.0,
                float("nan"),
                None,
                None,
                -2.0,
                3.0,
                None,
                float("nan"),
                None,
                None,
            ],
        }
    )
    result = data.rolling("t", period="3i", offset="0i").agg(
        lo=pk.col("v").min(), hi=pk.col("v").max()
    )
    lo = result["lo"].to_list()
    hi = result["hi"].to_list()
    assert math.isnan(lo[0]) and math.isnan(hi[0])
    assert lo[1:5] == [-2.0, -2.0, -2.0, 3.0]
    assert hi[1:5] == [-2.0, 3.0, 3.0, 3.0]
    assert all(math.isnan(value) for value in lo[5:7] + hi[5:7])
    assert lo[7:] == hi[7:] == [None, None, None]


def test_window_sums_check_only_emitted_totals(piko):
    high = 2**63 - 1
    frame = piko.DataFrame(
        {"t": list(range(8)), "v": [high, 0, 0, 1, -1, 0, 0, 0]}
    )
    result = frame.rolling("t", period="3i").agg(piko.col("v").sum())
    assert result["v"].to_list() == [high, high, high, 1, 0, 0, -1, 0]
    assert "64" in error_message(
        OverflowError,
        lambda: frame.rolling("t", period="4i").agg(piko.col("v").sum()),
    )


def test_irregular_daily_balances_and_trailing_time_windows(pk):
    from datetime import datetime

    frame = pk.DataFrame(
        {
            "account": ["b", "a", "a", "b", "a", "a", "b"],
            "ts": [
                datetime(2025, 1, d, h)
                for d, h in [
                    (8, 8),
                    (1, 10),
                    (8, 10),
                    (1, 8),
                    (1, 16),
                    (4, 10),
                    (5, 8),
                ]
            ],
            "balance": [20, 10, None, 6, 12, 14, None],
        }
    ).sort("account", "ts")
    clean = frame.with_columns(
        pk.col("balance").forward_fill().over("account", order_by="ts"),
        day=pk.col("ts").dt.truncate("1d"),
    )

    daily = (
        clean.group_by_dynamic("day", every="1d", group_by="account")
        .agg(total=pk.col("balance").sum())
        .sort("account", "day")
    )
    assert daily.rows() == [
        ("a", datetime(2025, 1, 1), 22),
        ("a", datetime(2025, 1, 4), 14),
        ("a", datetime(2025, 1, 8), 14),
        ("b", datetime(2025, 1, 1), 6),
        ("b", datetime(2025, 1, 5), 6),
        ("b", datetime(2025, 1, 8), 20),
    ]
    trailing = (
        clean.rolling("ts", period="7d", group_by="account")
        .agg(total=pk.col("balance").sum())
        .sort("account", "ts")
    )
    assert trailing["total"].to_list() == [10, 22, 36, 40, 6, 12, 26]


def test_weekday_dynamic_windows_with_offset(pk):
    from datetime import date, timedelta

    frame = pk.DataFrame(
        {
            "day": [date(2025, 1, 1), date(2025, 1, 5), date(2025, 1, 6)],
            "x": [1, 2, 4],
        }
    )
    grouped = frame.group_by_dynamic(
        "day",
        every="1w",
        offset=timedelta(days=1),
        start_by="sunday",
    ).agg(pk.col("x").sum())
    assert grouped.rows() == [(date(2024, 12, 30), 3), (date(2025, 1, 6), 4)]


def test_rank_methods_handle_nan_ties_and_nulls(pk):
    f = pk.DataFrame({"v": [float("nan"), 4.0, None, float("nan"), 1.0, 4.0]})
    col = pk.col("v")
    assert f.select(
        ordinal=col.rank("ordinal", descending=True),
        dense=col.rank("dense"),
        minimum=col.rank("min"),
        maximum=col.rank("max"),
        average=col.rank("average"),
    ).rows() == [
        (1, 3, 4, 5, 4.5),
        (3, 2, 2, 3, 2.5),
        (None, None, None, None, None),
        (2, 3, 4, 5, 4.5),
        (5, 1, 1, 1, 1.0),
        (4, 2, 2, 3, 2.5),
    ]


def test_membership_normalizes_nan_in_scalar_and_row_domains(pk):
    nan = float("nan")
    frame = pk.DataFrame(
        {
            "v": [nan, None, 1.0, nan],
            "domain": [[nan], [None], [None, nan], None],
        }
    )
    value = pk.col("v")
    assert frame.select(
        constant=value.is_in([float("nan"), None], nulls_equal=True),
        per_row=value.is_in(pk.col("domain"), nulls_equal=True),
        contains=pk.col("domain").list.contains(value, nulls_equal=True),
    ).rows() == [
        (True, True, True),
        (True, True, True),
        (False, False, False),
        (True, None, None),
    ]


def test_ordered_windows_sort_nullable_secondary_keys_within_partitions(pk):
    f = pk.DataFrame(
        {
            "group": ["x", "y", "x", "y", "x", "y"],
            "a": [1, 0, 0, 0, 0, 0],
            "b": [0.0, None, float("nan"), 2.0, 1.0, float("nan")],
            "id": list(range(6)),
        }
    )
    expr = (
        pk.col("id")
        .first()
        .over("group", order_by=["a", "b"], nulls_last=True)
    )
    assert f.select(expr)["id"].to_list() == [4, 3, 4, 3, 4, 3]


def test_parquet_nullable_columns_and_projection(piko):
    from datetime import date

    frame = piko.DataFrame(
        {
            "id": [-(2**63), None, 2**63 - 1] * 16,
            "place": ["東京", "Île", None] * 16,
            "active": [True, None, False] * 16,
            "value": [-1.25, None, 5e-324] * 16,
            "day": [date(1969, 12, 31), None, date(2024, 2, 29)] * 16,
            "missing": [None] * 48,
        }
    )
    for codec in ("uncompressed", "snappy", "zstd", "gzip", "lz4"):
        data = frame.write_parquet(compression=codec, row_group_size=23)
        assert data[:4] == data[-4:] == b"PAR1"
        result = piko.read_parquet(data)
        assert result.schema == frame.schema
        assert result.rows() == frame.rows()
        assert (
            piko.read_parquet(data, columns=[2, 0], n_rows=25).rows()
            == frame.select("active", "id").head(25).rows()
        )
        assert piko.read_parquet(data, columns=["place"], n_rows=0).schema == {
            "place": piko.String
        }


def test_parquet_empty_and_all_null_keep_declared_types(piko):
    for count in (0, 3):
        frame = piko.DataFrame(
            {"value": [None] * count, "flag": [None] * count},
            schema={"value": piko.Float64, "flag": piko.Boolean},
        )
        result = piko.read_parquet(frame.write_parquet())
        assert result.schema == frame.schema
        assert result.rows() == frame.rows()


def test_parquet_invalid_inputs(piko):
    frame = piko.DataFrame({"n": [1, 2]})
    data = frame.write_parquet()
    for broken in (b"", data[:-1], b"PAR1bad!PAR1", data[:4] + data[5:]):
        error_message(
            ValueError, lambda broken=broken: piko.read_parquet(broken)
        )
    error_message(
        ValueError, lambda: piko.read_parquet(data, columns=["n", "n"])
    )
    error_message(ValueError, lambda: piko.read_parquet(data, n_rows=-1))
    error_message(ValueError, lambda: frame.write_parquet(row_group_size=0))
    error_message(
        ValueError, lambda: frame.write_parquet(compression="invalid")
    )


def test_integer_widths_and_nullable_casts(pk):
    for signed, unsigned, bits in (
        (pk.Int8, pk.UInt8, 8),
        (pk.Int16, pk.UInt16, 16),
        (pk.Int32, pk.UInt32, 32),
        (pk.Int64, pk.UInt64, 64),
        (pk.Int128, pk.UInt128, 128),
    ):
        half = 1 << (bits - 1)
        for dtype, low, high in (
            (signed, -half, half - 1),
            (unsigned, 0, 2 * half - 1),
        ):
            values = [low, None, high]
            frame = pk.DataFrame({"n": values}, schema={"n": dtype})
            assert frame.dtypes == [dtype]
            assert frame["n"].to_list() == values
            assert frame.head(0).dtypes == [dtype]
            assert frame.select(pk.col("n").cast(pk.String)).rows() == [
                (str(low),),
                (None,),
                (str(high),),
            ]
            raw = pk.Series([str(low - 1), str(low), str(high), str(high + 1)])
            assert raw.cast(dtype, strict=False).to_list() == [
                None,
                low,
                high,
                None,
            ]


def test_floating_precision_and_subnormals(pk):
    from math import copysign

    for dtype, precision, smallest in (
        (pk.Float16, 11, 2.0**-24),
        (pk.Float32, 24, 2.0**-149),
        (pk.Float64, 53, 2.0**-1074),
    ):
        halfway = 2.0**-precision
        values = [1.0 + halfway, smallest, -0.0, None]
        column = pk.Series("x", values, dtype=dtype)
        assert column.to_list() == [1.0, smallest, -0.0, None]
        assert copysign(1.0, column[2]) == -1.0
        frame = column.to_frame()
        result = frame.select(pk.col("x") + halfway)
        assert result.dtypes == [dtype]
        assert result["x"][0] == 1.0


def test_narrow_float_rounding_and_predicates(pk):
    for dtype, unit in ((pk.Float16, 2.0**-24), (pk.Float32, 2.0**-149)):
        tiny = pk.Series([unit / 2, 1.5 * unit], dtype=dtype)
        assert tiny.to_list() == [0.0, 2 * unit]
        frame = pk.DataFrame({"n": [0.1, 0.2]}, schema={"n": dtype})
        n = pk.col("n")
        assert frame.filter(n.eq(0.1)).height == 1
        assert frame.select(n.eq(0.1)).rows() == [(True,), (False,)]
        assert frame["n"].eq(0.1).to_list() == [True, False]


def test_numeric_width_overflow_is_checked(piko):
    for dtype, high in (
        (piko.Int8, 127),
        (piko.UInt32, 2**32 - 1),
        (piko.UInt128, 2**128 - 1),
    ):
        assert error_message(
            OverflowError,
            lambda high=high, dtype=dtype: piko.Series(
                [high + 1], dtype=dtype
            ),
        )
        frame = piko.DataFrame({"x": [high]}, schema={"x": dtype})
        assert error_message(
            OverflowError, lambda frame=frame: frame.select(piko.col("x") + 1)
        )
        assert error_message(OverflowError, lambda frame=frame: frame["x"] + 1)
    assert error_message(
        OverflowError,
        lambda: piko.DataFrame({"x": [1, 2]}).with_row_index(offset=2**32 - 1),
    )


def test_numeric_widths_in_nested_and_text_data(piko):
    maximum = 2**64 - 1
    dtype = piko.List(piko.Struct({"x": piko.UInt64}))
    rows = [{"a": [{"x": maximum}, {"x": None}]}]
    frame = piko.from_dicts(rows, schema={"a": dtype})
    assert frame.to_dicts() == rows
    assert frame.dtypes == [dtype]
    assert (
        piko.read_json(
            frame.write_json().encode(), schema=frame.schema
        ).to_dicts()
        == rows
    )

    schema = {"id": piko.UInt64, "f": piko.Float32}
    csv = b"id,f\n18446744073709551615,1.25\n1,0.5\n"
    frame = piko.read_csv(csv, schema=schema)
    assert frame.schema == schema
    assert frame.rows() == [(maximum, 1.25), (1, 0.5)]
    assert frame.select(piko.selectors.numeric()).dtypes == [
        piko.UInt64,
        piko.Float32,
    ]
    assert (
        frame.gather(piko.Series([1, 0], dtype=piko.UInt8)).rows()
        == frame.rows()[::-1]
    )


def test_wide_integer_inference(pk):
    for value, dtype in (
        (2**63 - 1, pk.Int64),
        (2**63, pk.UInt64),
        (2**64 - 1, pk.UInt64),
        (2**64, pk.Int128),
        (-(2**63) - 1, pk.Int128),
        (2**127, pk.UInt128),
    ):
        column = pk.Series("x", [value, None, 1])
        assert column.dtype == dtype
        assert column.to_list() == [value, None, 1]


def test_wide_column_inference_checks_every_sign(piko):
    for values in ([-1, 2**63], [2**63, -1]):
        assert piko.Series(values).dtype == piko.Int128
    assert error_message(OverflowError, lambda: piko.Series([-1, 2**127]))
    assert error_message(OverflowError, lambda: piko.Series([2**128]))
    assert piko.Series([1, 2**127]).dtype == piko.UInt128


def test_numeric_width_expressions_and_indices(pk):
    from datetime import date

    frame = pk.DataFrame(
        {
            "d": [date(2026, 1, 1), date(2026, 2, 2)],
            "s": ["a", "abc"],
            "n": [2, 1],
        },
        schema_overrides={"n": pk.UInt8},
    ).with_row_index()
    assert frame["index"].dtype == pk.UInt32
    n = pk.col("n")
    result = frame.select(
        year=pk.col("d").dt.year(),
        month=pk.col("d").dt.month(),
        size=pk.col("s").str.len_chars(),
        order=n.arg_sort(),
        literal=pk.lit(1),
        small=n + 1,
        wider=n + 256,
        signed=n - (-1),
    )
    assert result.dtypes == [
        pk.Int32,
        pk.Int8,
        pk.UInt32,
        pk.UInt32,
        pk.Int32,
        pk.UInt8,
        pk.UInt16,
        pk.Int16,
    ]
    assert result.rows() == [
        (2026, 1, 1, 1, 1, 3, 258, 3),
        (2026, 2, 3, 0, 1, 2, 257, 2),
    ]
    assert frame.gather(result["order"])["n"].to_list() == [1, 2]


def test_unsigned_differences_can_be_negative(pk):
    for dtype, output in (
        (pk.UInt8, pk.Int16),
        (pk.UInt16, pk.Int32),
        (pk.UInt32, pk.Int64),
        (pk.UInt64, pk.Int64),
    ):
        result = pk.Series("x", [8, 5, None], dtype=dtype).diff()
        assert result.dtype == output
        assert result.to_list() == [None, -3, None]


def test_numeric_width_streaming_and_windows(piko):
    data = b"g,n\na,255\n" + b"a,0\n" * 1024 + b"a,2\n"
    n = piko.col("n")
    query = (
        piko.scan_csv(data, schema={"g": piko.String, "n": piko.UInt8})
        .group_by("g")
        .agg(n.sum(), piko.len())
    )
    assert query.collect_schema() == {
        "g": piko.String,
        "n": piko.Int64,
        "len": piko.UInt32,
    }
    assert query.collect().rows() == [("a", 257, 1026)]

    frame = piko.DataFrame({"n": [255, 1, None]}, schema={"n": piko.UInt8})
    result = frame.select(
        total=n.cum_sum(),
        rolling=n.rolling_sum(2),
        delta=n.diff(),
        filled=n.fill_null(0),
    )
    assert result.dtypes == [piko.Int64, piko.Int64, piko.Int16, piko.UInt8]
    assert result.rows() == [
        (255, None, None, 255),
        (256, 256, -254, 1),
        (None, None, None, 0),
    ]


def test_parquet_nested_values_and_timestamps(piko):
    from datetime import datetime, timedelta, timezone

    zone = timezone(timedelta(hours=2))
    data = {
        "visits": [
            [{"id": 1, "tags": ["x", None]}, None, {"id": 2, "tags": []}],
            None,
            [],
            [None],
        ],
        "matrix": [[[1], [], None, [2, None]], None, [[]], []],
        "info": [None, {"ok": None}, {"ok": True}, {"ok": False}],
        "local": [
            datetime(1960, 1, 1, 1, 2, 3, 456789),
            None,
            None,
            datetime(1999, 1, 1),
        ],
        "instant": [None, None, datetime(1970, 1, 1, tzinfo=zone), None],
    }
    frame = piko.DataFrame(data)
    for codec in ("uncompressed", "snappy", "zstd", "gzip", "lz4"):
        payload = frame.write_parquet(compression=codec, row_group_size=2)
        result = piko.read_parquet(payload)
        assert result.schema == frame.schema
        assert result.rows() == frame.rows()
        assert result["instant"][2].utcoffset() == timedelta(0)
        assert piko.read_parquet(
            payload, columns=["matrix"], n_rows=1
        ).rows() == [(data["matrix"][0],)]
        empty = frame.head(0)
        assert piko.read_parquet(empty.write_parquet()).schema == frame.schema

    mixed = piko.DataFrame(
        {"t": [datetime(2020, 1, 1), datetime(2020, 1, 1, tzinfo=zone)]}
    )
    assert "naive" in error_message(
        ValueError, lambda: mixed.write_parquet(row_group_size=1)
    )


def test_parquet_lazy_seekable_stream(piko):
    class Stream:
        def __init__(self, data):
            self.data = data
            self.pos = 0

        def seekable(self):
            return True

        def seek(self, offset, whence=0):
            self.pos = offset + (len(self.data) if whence == 2 else 0)
            return self.pos

        def read(self, size):
            self.pos += size
            return self.data[self.pos - size : self.pos]

    frame = piko.DataFrame({"n": [1, 2, 3], "other": [4, 5, 6]})
    stream = Stream(frame.write_parquet(row_group_size=2))
    query = piko.scan_parquet(stream).filter(piko.col("n").gt(2)).select("n")
    assert stream.pos == 0
    assert query.collect().rows() == [(3,)]
    assert query.collect().rows() == [(3,)]

    class Sequential:
        def read(self):
            return stream.data

    error_message(TypeError, lambda: piko.scan_parquet(Sequential()))


def test_parquet_lazy_partitions_and_reductions(piko):
    frame = piko.DataFrame({"team": ["a", "b"] * 15, "n": list(range(30))})
    parts = [
        frame.head(14).write_parquet(compression="zstd", row_group_size=5),
        frame.slice(14).write_parquet(row_group_size=6),
    ]
    query = piko.scan_parquet(parts)
    parts.clear()
    matches = query.filter(piko.col("n").ge(11)).select("team", "n").head(5)
    assert "PARQUET SCAN" in matches.explain()
    assert matches.collect_schema() == frame.schema
    assert matches.collect().rows() == frame.slice(11, 5).rows()
    assert matches.collect().rows() == frame.slice(11, 5).rows()
    totals = query.group_by("team").agg(piko.col("n").sum()).sort("team")
    assert totals.collect().rows() == [("a", 210), ("b", 225)]
    assert query.sort("n", descending=True).head(2).collect().rows() == [
        ("b", 29),
        ("a", 28),
    ]
    assert query.filter(piko.col("n").gt(30)).collect().schema == frame.schema
    assert (
        query.select(piko.col("n").shift(1)).collect().rows()
        == frame.select(piko.col("n").shift(1)).rows()
    )


def test_parquet_map_decimal_binary(piko):
    from decimal import Decimal

    value = Decimal("-123456789012345678901234567890123456.78")
    dtype = piko.Map(piko.Binary, piko.Decimal(38, 2))
    frame = piko.DataFrame(
        {
            "m": [
                [(b"\xff", value), (b"\xff", None)],
                {},
                None,
                {b"": Decimal(0)},
            ],
            "b": [b"\0\xff", b"", None, b"abc"],
        },
        schema={"m": dtype, "b": piko.Binary},
    )
    assert frame["m"].to_list()[0] == [
        {"key": b"\xff", "value": value},
        {"key": b"\xff", "value": None},
    ]
    for codec in ("uncompressed", "snappy", "zstd"):
        payload = frame.write_parquet(compression=codec, row_group_size=2)
        result = piko.scan_parquet(payload).collect()
        assert result.schema == frame.schema
        assert result.rows() == frame.rows()

    assert piko.Series([Decimal("0.001"), None]).dtype == piko.Decimal(38, 3)
    error_message(
        ValueError,
        lambda: piko.DataFrame({"x": [[(None, None)]]}, schema={"x": dtype}),
    )
    error_message(
        OverflowError,
        lambda: piko.Series([Decimal(100)], dtype=piko.Decimal(2)),
    )
    error_message(
        ValueError,
        lambda: piko.Series([Decimal("0.001")], dtype=piko.Decimal(3, 2)),
    )


def test_parquet_widths_and_temporal_values(piko):
    from datetime import timedelta

    schema = {
        "x": piko.Int8,
        "y": piko.UInt16,
        "z": piko.UInt32,
        "w": piko.UInt64,
        "f": piko.Float16,
        "g": piko.Float32,
        "s": piko.Int128,
        "u": piko.UInt128,
        "d": piko.Duration,
        "t": piko.TimeNs,
        "n": piko.DatetimeNsUTC,
    }
    row = (
        -128,
        65535,
        2**32 - 1,
        2**64 - 1,
        2**-24,
        2**-149,
        -(2**127),
        2**128 - 1,
        timedelta(microseconds=-1),
        86399999999999,
        -1,
    )
    frame = piko.DataFrame(
        {k: [v, None] for k, v in zip(schema, row)}, schema=schema
    )
    for source in (frame, frame.head(0)):
        result = piko.read_parquet(source.write_parquet())
        assert result.schema == source.schema
        assert result.rows() == source.rows()


def test_parquet_legacy_lists_and_int96(piko):
    from datetime import datetime

    frame = piko.DataFrame(
        {
            "xs": [[{"v": 1}, {"v": None}], [], None],
            "ts": [
                datetime(1900, 1, 1, 0, 0, 0, 1),
                None,
                datetime(2000, 1, 2),
            ],
        }
    )
    data = frame.write_parquet(
        use_legacy_lists=True, use_deprecated_int96_timestamps=True
    )
    assert piko.read_parquet(data).rows() == frame.rows()
    invalid = piko.DataFrame({"xs": [[None]]})
    error_message(
        ValueError, lambda: invalid.write_parquet(use_legacy_lists=True)
    )

    ns = piko.DataFrame(
        {"ts": [-1, 0, None, 1]}, schema={"ts": piko.DatetimeNs}
    )
    payload = ns.write_parquet(use_deprecated_int96_timestamps=True)
    error_message(ValueError, lambda: piko.read_parquet(payload))
    query = piko.scan_parquet(payload, int96_as_ns=True)
    assert query.collect_schema() == ns.schema
    assert query.collect().rows() == ns.rows()


def test_parquet_flat_runs_and_partial_map_pages(piko):
    schema = {
        "id": piko.Int32,
        "flag": piko.Boolean,
        "missing": piko.Int64,
        "m": piko.Map(piko.String, piko.Int32),
        "xs": piko.List(piko.UInt16),
    }
    frame = piko.DataFrame(
        {
            "id": [None, 0, -1, None, 2, 3, None],
            "flag": [True, None, True, False, None, True, False],
            "missing": [None] * 7,
            "m": [
                None,
                {},
                [("a", None), ("a", 1), ("b", 2)],
                {},
                None,
                {"c": 42},
                {},
            ],
            "xs": [[1, None, 2], None, [], [None], [3, 4], None, []],
        },
        schema=schema,
    )
    data = frame.write_parquet(page_entries=2, row_group_size=5)
    for count in range(8):
        result = piko.read_parquet(data, n_rows=count)
        assert result.schema == schema
        assert result.rows() == frame.head(count).rows()
    # Exporting maps must still return fresh Python containers.
    result["m"].to_list()[2][0]["key"] = "changed"
    assert result.rows() == frame.rows()


def test_parquet_delta_boundaries_and_partial_pages(piko):
    rows = range(551)
    data = {
        "up": [2**63 - 8 + i for i in rows],
        "down": [2**32 - 1 - i for i in rows],
        "sparse": [None if i % 9 == 0 else i % 31 for i in rows],
        "constant": [-(2**63)] * len(rows),
        "wide": [(-(2**63) if i % 2 else 2**63 - 1) for i in rows],
    }
    schema = {
        "up": piko.UInt64,
        "down": piko.UInt32,
        "sparse": piko.Int32,
        "constant": piko.Int64,
        "wide": piko.Int64,
    }
    frame = piko.DataFrame(data, schema=schema)
    payload = frame.write_parquet(compression="snappy", page_entries=256)
    result = piko.read_parquet(payload)
    assert result.schema == schema
    assert result.rows() == frame.rows()

    scan = piko.scan_parquet([payload, payload], n_rows=560)
    assert scan.select("down").collect().rows() == [
        (2**32 - 1 - i % 551,) for i in range(560)
    ]
