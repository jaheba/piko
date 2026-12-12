from datetime import date, datetime

from tests._assertions import error_message


def test_dataframe_typed_empty_schema_and_overrides(pk):
    schema = {"id": pk.Int64, "status": pk.String}
    empty = pk.DataFrame(schema=schema)
    assert empty.schema == schema
    assert empty.columns == ["id", "status"]
    assert empty.shape == (0, 2)

    frame = pk.DataFrame(
        {"status": ["paid", None], "id": [1, 2]},
        schema=schema,
        schema_overrides={"id": pk.Float64},
    )
    assert frame.schema == {"id": pk.Float64, "status": pk.String}
    assert frame.rows() == [(1.0, "paid"), (2.0, None)]


def test_dataframe_accepts_iterators_as_columns(pk):
    frame = pk.DataFrame(
        {
            "id": range(1, 4),
            "n": iter([2, None, 6]),
            "tag": (f"x{i}" for i in range(3)),
        }
    )
    assert frame.rows() == [(1, 2, "x0"), (2, None, "x1"), (3, 6, "x2")]
    assert frame.dtypes == [pk.Int64, pk.Int64, pk.String]


def test_dataframe_constructs_positional_rows(pk):
    records = [(1, "paid"), (2, None), (3, "draft")]
    frame = pk.DataFrame(
        (row for row in records),
        schema=[("id", pk.Int64), ("status", None)],
        orient="row",
    )
    assert frame.rows() == records
    assert frame.schema == {"id": pk.Int64, "status": pk.String}
    assert pk.DataFrame([(), ()], orient="row").shape == (2, 0)
    columns = pk.DataFrame([[1, 2], [3, 4]], orient="col")
    assert columns.columns == ["column_0", "column_1"]
    assert columns.rows() == [(1, 3), (2, 4)]


def test_dataframe_applies_nested_dtypes_and_series_casts(pk):
    frame = pk.DataFrame(
        {
            "id": pk.Series("source", ["1", "2"]),
            "samples": [[True, 1, 2.5], None],
        },
        schema_overrides={"id": pk.Int64, "samples": pk.List(pk.Float64)},
    )
    assert frame.rows() == [(1, [1.0, 1.0, 2.5]), (2, None)]
    assert frame.dtypes == [pk.Int64, pk.List(pk.Float64)]


def test_dataframe_infers_rows_from_ordered_iterables(piko):
    from collections import deque

    rows = (row for row in (iter([1, 2]), deque([3, 4]), iter([5, 6])))
    frame = piko.DataFrame(rows, schema=["x", "y"])
    assert frame.rows() == [(1, 2), (3, 4), (5, 6)]

    square = piko.DataFrame([iter([1, 2]), iter([3, 4])], schema=["x", "y"])
    assert square.rows() == [(1, 3), (2, 4)]


def test_dataframe_validates_constructor_layout(piko):
    assert "duplicate column" in error_message(
        ValueError, lambda: piko.DataFrame(schema=["id", "id"])
    )
    assert "schema names" in error_message(
        ValueError,
        lambda: piko.DataFrame({"id": [1]}, schema={"status": piko.String}),
    )
    assert "row 1 has length 1, expected 2" in error_message(
        ValueError,
        lambda: piko.DataFrame([(1, "paid"), (2,)], orient="row"),
    )
    assert "same length" in error_message(
        ValueError, lambda: piko.DataFrame({"a": range(2), "b": iter([1])})
    )
    assert "expected Int64" in error_message(
        TypeError,
        lambda: piko.DataFrame(
            {"a": [1.5]}, schema_overrides={"a": piko.Int64}
        ),
    )


def test_from_dicts_infers_and_fills_missing_fields(pk):
    inferred = pk.from_dicts(
        [{"name": "Ada"}, {}, {"score": 10, "name": "Sam"}]
    )
    typed = pk.from_dicts(
        [{"name": "Ada"}], schema={"score": pk.Int64, "name": pk.String}
    )
    empty = pk.from_dicts([], schema={"score": pk.Int64})
    result = (
        list(inferred.schema),
        inferred.to_dicts(),
        list(typed.schema),
        typed.to_dicts(),
        empty.schema,
        empty.to_dicts(),
    )
    assert result == (
        ["name", "score"],
        [
            {"name": "Ada", "score": None},
            {"name": None, "score": None},
            {"name": "Sam", "score": 10},
        ],
        ["score", "name"],
        [{"score": None, "name": "Ada"}],
        {"score": pk.Int64},
        [],
    )


def test_from_dicts_round_trips_list_columns(pk):
    frame = pk.DataFrame({"tags": [[], ["one", None], None]})
    records = frame.to_dicts()
    restored = pk.from_dicts(records)
    records[1]["tags"].append("two")
    assert restored.rows() == frame.rows()
    assert restored.schema == frame.schema

    for batch in (
        [],
        [{}],
        [{"tags": None}],
        [{"tags": []}, {"tags": [None]}],
    ):
        typed = pk.from_dicts(batch, schema=frame.schema)
        assert typed.schema == frame.schema
        assert typed.rows() == [(record.get("tags"),) for record in batch]


def test_from_dicts_validates_list_element_types(piko):
    assert "expected List(String)" in error_message(
        TypeError,
        lambda: piko.from_dicts(
            [{"tags": [1]}], schema={"tags": "List(String)"}
        ),
    )
    assert "expected String" in error_message(
        TypeError,
        lambda: piko.from_dicts([{"tags": []}], schema={"tags": piko.String}),
    )
    assert "unknown type" in error_message(
        ValueError,
        lambda: piko.from_dicts([], schema={"tags": "List(Unknown)"}),
    )


def test_from_dicts_rejects_invalid_records(piko):
    assert "record 0 must be a dict" in error_message(
        TypeError, lambda: piko.from_dicts([1])
    )
    assert "mixed types" in error_message(
        ValueError, lambda: piko.from_dicts([{"id": 1}, {"id": "1"}])
    )


def test_from_dicts_rejects_invalid_schemas(piko):
    assert "unknown column 'other'" in error_message(
        ValueError,
        lambda: piko.from_dicts([{"other": 1}], schema={"id": piko.Int64}),
    )
    assert "expected String" in error_message(
        TypeError,
        lambda: piko.from_dicts([{"id": 1}], schema={"id": piko.String}),
    )
    assert "unknown type" in error_message(
        ValueError, lambda: piko.from_dicts([], schema={"id": "Unknown"})
    )


def test_left_join_preserves_order_and_never_matches_null_keys(pk):
    left = pk.DataFrame(
        {
            "id": [2, 1, None, 1],
            "region": ["de", "uk", "uk", None],
            "amount": [10, 20, 30, 40],
        }
    )
    right = pk.DataFrame(
        {
            "region": ["uk", "de", "uk", "uk", None],
            "id": [1, 2, 1, None, 1],
            "amount": [21, 11, 22, 31, 41],
        }
    )
    joined = left.join(
        right,
        on=["id", "region"],
        how="left",
        suffix="_paid",
        validate="1:m",
        maintain_order="left_right",
    )
    result = (list(joined.schema), joined.schema, joined.rows())
    assert result == (
        ["id", "region", "amount", "amount_paid"],
        {
            "id": pk.Int64,
            "region": pk.String,
            "amount": pk.Int64,
            "amount_paid": pk.Int64,
        },
        [
            (2, "de", 10, 11),
            (1, "uk", 20, 21),
            (1, "uk", 20, 22),
            (None, "uk", 30, None),
            (1, None, 40, None),
        ],
    )


def test_left_join_preserves_typed_columns_on_empty_inputs(pk):
    left = pk.DataFrame({"id": [1, 2]})
    right = pk.from_dicts([], schema={"id": pk.Int64, "paid": pk.Boolean})
    joined = left.join(right, on="id", how="left", maintain_order="left")
    empty = left.head(0).join(right, on="id", how="left")
    result = (joined.schema, joined.rows(), empty.schema, empty.shape)
    schema = {"id": pk.Int64, "paid": pk.Boolean}
    assert result == (schema, [(1, None), (2, None)], schema, (0, 2))


def test_left_join_expands_duplicate_keys_by_default(pk):
    left = pk.DataFrame({"id": [1, 1], "invoice": ["a", "b"]})
    right = pk.DataFrame({"id": [1, 1], "paid": [10, 20]})
    result = left.join(right, on="id", how="left")
    assert sorted(result.rows()) == [
        (1, "a", 10),
        (1, "a", 20),
        (1, "b", 10),
        (1, "b", 20),
    ]


def test_left_join_float_keys_and_duplicate_nulls(pk):
    left = pk.DataFrame({"id": [float("nan"), -0.0, None, None]})
    right = pk.DataFrame(
        {"id": [0.0, float("nan"), None, None], "paid": [1, 2, 3, 4]}
    )
    result = (
        left.join(
            right, on="id", how="left", validate="1:1", maintain_order="left"
        )
        .select("paid")
        .rows()
    )
    assert result == [(2,), (1,), (None,), (None,)]


def test_join_with_different_keys_and_right_order(pk):
    left = pk.DataFrame({"id": [2, 1, 3], "amount": [20, 10, 30]})
    right = pk.DataFrame({"key": [1, 2, 1, 4], "amount": [100, 200, 101, 400]})
    inner = left.join(
        right,
        left_on="id",
        right_on="key",
        suffix="_paid",
        maintain_order="left_right",
    )
    full = left.join(
        right,
        left_on="id",
        right_on="key",
        how="full",
        suffix="_paid",
        maintain_order="right_left",
    )
    result = (inner.columns, inner.rows(), full.columns, full.rows())
    assert result == (
        ["id", "amount", "amount_paid"],
        [(2, 20, 200), (1, 10, 100), (1, 10, 101)],
        ["id", "amount", "key", "amount_paid"],
        [
            (1, 10, 1, 100),
            (2, 20, 2, 200),
            (1, 10, 1, 101),
            (None, None, 4, 400),
            (3, 30, None, None),
        ],
    )


def test_membership_joins_keep_left_duplicates_and_normalize_compound_keys(pk):
    left = pk.DataFrame(
        {
            "n": [1.0, None, float("nan"), 1.0],
            "x": [2, 2, 3, 2],
            "i": [0, 1, 2, 3],
        }
    )
    right = pk.DataFrame(
        {"n": [float("nan"), 1.0, 1.0, None], "x": [3, 2, 2, 2]}
    )
    result = left.join(right, on=["n", "x"], how="semi", maintain_order="left")
    assert result["i"].to_list() == [0, 2, 3]
    assert (
        left.join(right, on=["n", "x"], how="anti", nulls_equal=True).height
        == 0
    )


def test_semi_and_anti_joins_with_null_matches(pk):
    left = pk.DataFrame({"id": [2, None, 1, 3], "amount": [20, 0, 10, 30]})
    right = pk.DataFrame({"id": [1, None, 1]})
    result = (
        left.join(right, on="id", how="semi").rows(),
        left.join(
            right, on="id", how="semi", nulls_equal=True, maintain_order="left"
        ).rows(),
        left.join(
            right, on="id", how="anti", nulls_equal=True, maintain_order="left"
        ).rows(),
    )
    assert result == ([(1, 10)], [(None, 0), (1, 10)], [(2, 20), (3, 30)])


def test_left_join_rejects_invalid_inputs(piko):
    left = piko.DataFrame({"id": [1], "paid": [0], "paid_right": [0]})
    wrong_type = piko.DataFrame({"id": ["1"]})
    missing_key = piko.DataFrame({"other": [1]})
    collision = piko.DataFrame({"id": [1], "paid": [2]})

    assert "Int64 and String" in error_message(
        TypeError, lambda: left.join(wrong_type, on="id", how="left")
    )
    assert "unknown column 'id'" in error_message(
        ValueError, lambda: left.join(missing_key, on="id", how="left")
    )
    assert "duplicate join output column 'paid_right'" in error_message(
        ValueError, lambda: left.join(collision, on="id", how="left")
    )


def test_composite_join_validation_respects_nulls_equal(piko):
    keys = ["store", "id"]
    left = piko.DataFrame({"store": ["a", "a", "b"], "id": [None, None, 1]})
    right = piko.DataFrame({"store": ["a", "b"], "id": [None, 1]})
    result = left.join(right, on=keys, validate="1:1")
    assert result.rows() == [("b", 1)]

    for validation in ("1:m", "1:1"):
        assert "duplicate left join key" in error_message(
            ValueError,
            lambda validation=validation: left.join(
                right, on=keys, validate=validation, nulls_equal=True
            ),
        )
    assert "duplicate right join key" in error_message(
        ValueError,
        lambda: right.join(left, on=keys, validate="m:1", nulls_equal=True),
    )
    matches = left.join(right, on=keys, validate="m:1", nulls_equal=True)
    assert matches.rows() == [("a", None), ("a", None), ("b", 1)]


def test_join_keeps_earlier_matches_when_a_late_key_repeats(pk):
    left = pk.DataFrame({"k": [3, None, 1, 0, 4, 2]})
    right = pk.DataFrame(
        {"k": [0, None, 1, 2, 1, 3, 1, 0], "v": list(range(8))}
    )
    expected = [
        (3, 5),
        (None, 1),
        (1, 2),
        (1, 4),
        (1, 6),
        (0, 0),
        (0, 7),
        (4, None),
        (2, 3),
    ]
    for how in ("left", "inner"):
        joined = left.join(
            right,
            on="k",
            how=how,
            maintain_order="left_right",
            nulls_equal=True,
        )
        assert joined.rows() == [
            row for row in expected if how == "left" or row[1] is not None
        ]


def test_right_join_validation_names_the_original_input(piko):
    repeated = piko.DataFrame({"k": [1, 1]})
    unique = piko.DataFrame({"k": [1, 2]})
    for order in ("left_right", "right_left"):
        assert "duplicate left join key (1,)" in error_message(
            ValueError,
            lambda order=order: repeated.join(
                unique,
                on="k",
                how="right",
                validate="1:m",
                maintain_order=order,
            ),
        )
        assert "duplicate right join key (1,)" in error_message(
            ValueError,
            lambda order=order: unique.join(
                repeated,
                on="k",
                how="right",
                validate="m:1",
                maintain_order=order,
            ),
        )


def test_invoice_reconciliation_reports_amounts_and_missing_payments(piko):
    from examples.invoice_reconciliation import reconcile_invoices, result

    no_payments = reconcile_invoices(
        [{"invoice": "X", "expected_cents": 10}], []
    )
    assert isinstance(result, piko.DataFrame)
    assert (result.to_dicts(), no_payments.to_dicts()) == (
        [
            {
                "invoice": "B",
                "expected_cents": 1000,
                "charged_cents": 1250,
                "delta_cents": 250,
            },
            {
                "invoice": "C",
                "expected_cents": 900,
                "charged_cents": 800,
                "delta_cents": -100,
            },
            {
                "invoice": "D",
                "expected_cents": 400,
                "charged_cents": None,
                "delta_cents": None,
            },
        ],
        [
            {
                "invoice": "X",
                "expected_cents": 10,
                "charged_cents": None,
                "delta_cents": None,
            }
        ],
    )


def test_invoice_reconciliation_rejects_duplicate_ids(piko):
    from examples.invoice_reconciliation import reconcile_invoices

    invoices = [{"invoice": "X", "expected_cents": 10}]
    payments = [{"invoice": "X", "charged_cents": 10}]
    left_error = error_message(
        ValueError, lambda: reconcile_invoices(invoices * 2, payments)
    )
    right_error = error_message(
        ValueError, lambda: reconcile_invoices(invoices, payments * 2)
    )
    assert left_error == "duplicate left join key ('X',)"
    assert right_error == "duplicate right join key ('X',)"


def test_right_cross_and_partitioned_asof(pk):
    left = pk.DataFrame({"g": ["a", "b", "a"], "t": [1, 2, 5]})
    right = pk.DataFrame(
        {"g": ["a", "b", "c"], "t": [2, 1, 4], "price": [10, 20, 30]}
    )
    cross = left.head(2).join(right.head(2), how="cross")
    assert cross.select("g", "g_right").rows() == [
        ("a", "a"),
        ("a", "b"),
        ("b", "a"),
        ("b", "b"),
    ]
    joined = left.join(right, on="g", how="right", maintain_order="right_left")
    assert joined.select("g", "t", "price").rows() == [
        ("a", 1, 10),
        ("a", 5, 10),
        ("b", 2, 20),
        ("c", None, 30),
    ]
    result = left.join_asof(
        right, on="t", by="g", tolerance=3, check_sortedness=False
    )
    assert result["price"].to_list() == [None, 20, 10]


def test_join_where_applies_all_range_predicates(pk):
    left = pk.DataFrame({"x": [2, 4, None, 8]})
    right = pk.DataFrame({"lo": [1, 2, 7], "hi": [3, 5, 7]})
    result = left.join_where(
        right, pk.col("x").ge(pk.col("lo")), pk.col("x").le(pk.col("hi"))
    )
    assert result.sort("x", "lo").rows() == [(2, 1, 3), (2, 2, 5), (4, 2, 5)]


def test_join_where_accepts_reversed_range_operands(pk):
    intervals = pk.DataFrame(
        {
            "id": ["a", "b", "c", "d", "e"],
            "lo": [1, 2, 2, 4, None],
            "hi": [4, 2, 3, 1, 4],
        }
    )
    points = pk.DataFrame({"id": [0, 1, 2, 3, 4], "x": [3, 2, 2, 1, None]})
    result = intervals.join_where(
        points,
        pk.col("hi").gt(pk.col("x")),
        pk.col("lo").le(pk.col("x")),
        suffix="_point",
    )
    assert result.select("id", "id_point").sort("id", "id_point").rows() == [
        ("a", 0),
        ("a", 1),
        ("a", 2),
        ("a", 3),
        ("c", 1),
        ("c", 2),
    ]


def test_join_where_preserves_left_then_right_order(piko):
    left = piko.DataFrame({"x": [3, None, 1, 3, 2]})
    right = piko.DataFrame(
        {"lo": [2, 1, 3, 4], "hi": [4, 3, 3, None], "id": [0, 1, 2, 3]}
    )
    predicate = piko.col("x").is_between("lo", "hi", closed="both")
    expected = left.join(right, how="cross").filter(predicate)
    assert left.join_where(right, predicate).rows() == expected.rows()
    empty = left.head(0).join_where(right, predicate)
    assert empty.schema == expected.schema
    assert empty.rows() == []


def test_equality_and_bounds_only_keep_matching_pairs_in_input_order(piko):
    left = piko.DataFrame(
        {
            "k": ["a", "a", None, "b"],
            "v": [2.0, float("nan"), 4.0, 0.0],
            "i": list(range(4)),
        }
    )
    right = piko.DataFrame(
        {
            "k": ["b", "a", None, "a", "a"],
            "lo": [0.0, 1.0, 1.0, None, 2.0],
            "hi": [2.0, 5.0, 9.0, 9.0, float("nan")],
            "j": list(range(5)),
        }
    )
    k, v = piko.col("k"), piko.col("v")
    equal, lower, upper = (
        k.eq(piko.col("k_right")),
        piko.col("lo").le(v),
        v.lt(piko.col("hi")),
    )
    expected = left.join(right, how="cross").filter(equal & lower & upper)
    result = left.join_where(right, upper, equal, lower)
    assert result.select("i", "j").rows() == expected.select("i", "j").rows()

    for closed in ("left", "right", "both", "none"):
        bounded = v.is_between("lo", "hi", closed=closed)
        expected = left.join(right, how="cross").filter(equal & bounded)
        result = left.join_where(right, equal, bounded)
        assert (
            result.select("i", "j").rows() == expected.select("i", "j").rows()
        )


def test_mixed_width_predicate_join_preserves_exact_keys_and_bounds(piko):
    big = 2**53
    left = piko.DataFrame(
        {"k": [big, big + 1, None, 1], "x": [2, 3, 0, 1]},
        schema={"k": piko.UInt64, "x": piko.UInt8},
    )
    right = piko.DataFrame(
        {
            "id": [big + 1, 1, -1, big + 1],
            "lo": [1, 1, None, 3],
            "hi": [3, 4, 5, 6],
        },
        schema={"id": piko.Int64, "lo": piko.Int16, "hi": piko.UInt32},
    )
    same = piko.col("id").eq(piko.col("k"))
    inside = piko.col("x").is_between("lo", "hi", closed="left")
    cross = left.join(right, how="cross")
    for predicate in (same, inside, same & inside):
        assert (
            left.join_where(right, predicate).rows()
            == cross.filter(predicate).rows()
        )


def test_single_inequality_join_preserves_null_nan_and_duplicate_order(piko):
    nan = float("nan")
    left = piko.DataFrame(
        {"a": [2.0, nan, None, 2.0, -1.0], "i": list(range(5))}
    )
    right = piko.DataFrame(
        {"b": [nan, None, 2.0, 0.0, 2.0], "j": list(range(5))}
    )
    a, b = piko.col("a"), piko.col("b")
    cross = left.join(right, how="cross")
    for predicate in (a.lt(b), b.le(a), a.gt(b), b.ge(a)):
        expected = cross.filter(predicate).select("i", "j")
        assert (
            left.join_where(right, predicate).select("i", "j").rows()
            == expected.rows()
        )


def test_join_where_keeps_full_product_for_reductions_and_masks(piko):
    left = piko.DataFrame({"x": [1, 3]})
    right = piko.DataFrame({"y": [2, 4]})
    cross = left.join(right, how="cross")
    total = piko.col("x").sum()
    predicate = total.eq(8) & piko.col("y").gt(piko.col("x"))
    assert left.join_where(right, predicate).rows() == [(1, 2), (1, 4), (3, 4)]
    mask = [False, True, True, False]
    assert left.join_where(right, mask).rows() == cross.filter(mask).rows()


def test_nested_record_ingestion_round_trips(pk):
    rows = [
        {
            "id": 1,
            "buyer": {"region": "DE"},
            "items": [{"sku": "A", "units": 2}, {"sku": "B", "units": None}],
        },
        {"id": 2, "buyer": {"region": None}, "items": []},
        {"id": 3, "buyer": None, "items": None},
    ]
    frame = pk.from_dicts(rows)
    assert frame.schema["buyer"] == pk.Struct({"region": pk.String})
    assert frame.schema["items"] == pk.List(
        pk.Struct({"sku": pk.String, "units": pk.Int64})
    )
    assert frame.to_dicts() == rows
    assert frame["items"].to_list() == [row["items"] for row in rows]
    assert pk.read_json(frame.write_json().encode("utf-8")).to_dicts() == rows


def test_nested_declared_schema_preserves_missing_fields(piko):
    item = piko.Struct({"sku": piko.String, "units": piko.Int64})
    schema = {"items": piko.List(item)}
    data = piko.from_dicts(
        [{"items": [{"sku": "A"}, {}]}, {"items": []}, {}], schema=schema
    )
    assert data.schema == schema
    assert data.to_dicts() == [
        {"items": [{"sku": "A", "units": None}, {"sku": None, "units": None}]},
        {"items": []},
        {"items": None},
    ]
    assert piko.from_dicts([], schema=schema).schema == schema
    bad = [{"items": [{"sku": "A", "other": 1}]}]
    assert "unknown field" in error_message(
        ValueError, lambda: piko.from_dicts(bad, schema=schema)
    )


def test_non_strict_nested_cast_keeps_valid_children(pk):
    source = pk.DataFrame(
        {
            "items": [["2", "bad", "3"], None, []],
            "info": [
                {"qty": "4", "sku": "A", "other": 1},
                {"qty": "bad", "sku": "B", "other": 2},
                None,
            ],
        }
    )
    info = pk.Struct({"sku": pk.String, "qty": pk.Int64})
    result = source.cast(
        {"items": pk.List(pk.Int64), "info": info},
        strict=False,
    )
    assert result.rows() == [
        ([2, None, 3], {"sku": "A", "qty": 4}),
        (None, {"sku": "B", "qty": None}),
        ([], None),
    ]
    assert pk.Series(
        [["2", "bad", "3"]], dtype=pk.List(pk.Int64), strict=False
    ).to_list() == [[2, None, 3]]


def test_nested_values_are_independent_copies_and_can_group(piko):
    records = [
        {"key": {"tags": ["a"]}, "amount": 1},
        {"key": {"tags": ["a"]}, "amount": 2},
        {"key": None, "amount": 3},
    ]
    frame = piko.from_dicts(records)
    records[0]["key"]["tags"].append("original")
    exported = frame.to_dicts()
    exported[1]["key"]["tags"].append("exported")
    assert frame["key"].to_list() == [{"tags": ["a"]}, {"tags": ["a"]}, None]
    assert frame.unique("key")["amount"].to_list() == [1, 3]
    assert frame.group_by("key").agg(piko.col("amount").sum()).rows() == [
        ({"tags": ["a"]}, 3),
        (None, 3),
    ]


def test_order_lines_from_nested_json(pk):
    data = b"""[
      {"order":1,"customer":{"country":"DE"},"items":[{"sku":"A","quantity":2},{"sku":"B","quantity":1}]},
      {"order":2,"customer":{"country":"DE"},"items":[{"sku":"A","quantity":3}]},
      {"order":3,"customer":null,"items":[]},
      {"order":4,"customer":{"country":"GB"},"items":[{"sku":"A","quantity":4}]},
      {"order":5,"customer":{"country":"GB"},"items":null}
    ]"""
    frame = pk.read_json(data)
    lines = (
        frame.with_columns(pk.col("customer").struct.field("country"))
        .drop("customer")
        .explode("items")
        .unnest("items")
    )
    totals = (
        lines.drop_nulls("sku")
        .group_by("country", "sku")
        .agg(pk.col("quantity").sum())
        .sort("country", "sku")
    )
    assert totals.rows() == [("DE", "A", 5), ("DE", "B", 1), ("GB", "A", 4)]
    assert frame["customer"].struct.field("country").to_list() == [
        "DE",
        "DE",
        None,
        "GB",
        "GB",
    ]
    assert frame["customer"].struct.unnest()["country"].to_list() == [
        "DE",
        "DE",
        None,
        "GB",
        "GB",
    ]


def test_struct_expression_packs_selectors_and_unnests_fields(pk):
    frame = pk.DataFrame({"n": [2, 1], "side": ["a", "b"], "limit": [8, None]})
    packed = frame.select(
        pk.struct(pk.col("n", "side"), cap=pk.col("limit")).alias("row")
    )
    assert packed.unnest("row", separator="_").columns == [
        "row_n",
        "row_side",
        "row_cap",
    ]
    assert packed.select(pk.col("row").struct.field("side")).rows() == [
        ("a",),
        ("b",),
    ]
    assert packed.unnest().rows() == [(2, "a", 8), (1, "b", None)]
    assert packed.head(0).unnest("row").schema == {
        "n": pk.Int64,
        "side": pk.String,
        "cap": pk.Int64,
    }


def test_unnest_position_and_collision_validation(piko):
    frame = piko.DataFrame({"a": [1], "s": [{"a": 2, "b": 3}], "z": [4]})
    assert "duplicate" in error_message(ValueError, lambda: frame.unnest("s"))
    assert frame.unnest("s", separator="_").columns == ["a", "s_a", "s_b", "z"]
    assert "unknown struct field" in error_message(
        ValueError, lambda: frame.select(piko.col("s").struct.field("c"))
    )


def test_relaxed_concat_merges_struct_fields_and_list_types(pk):
    left = pk.from_dicts([{"item": {"id": 4, "stock": [2, 3]}}])
    right = pk.from_dicts(
        [{"item": {"id": 7.5, "in_sale": True, "stock": []}}]
    )
    result = pk.concat([left, right], how="vertical_relaxed")
    assert result.schema["item"] == pk.Struct(
        {
            "id": pk.Float64,
            "in_sale": pk.Boolean,
            "stock": pk.List(pk.Int64),
        }
    )
    assert result.to_dicts() == [
        {"item": {"id": 4.0, "stock": [2, 3], "in_sale": None}},
        {"item": {"id": 7.5, "stock": [], "in_sale": True}},
    ]


def test_relaxed_concat_nulls_only_the_overflowing_field(pk):
    wide = pk.DataFrame(
        {
            "events": [
                [{"id": 2**127, "score": 0.1}, {"id": 7, "score": None}],
                [],
                None,
            ]
        },
        schema={
            "events": pk.List(
                pk.Struct({"id": pk.UInt128, "score": pk.Float32})
            )
        },
    )
    signed = pk.DataFrame(
        {"events": [[{"id": -1, "score": "ok"}]], "source": ["new"]},
        schema={
            "events": pk.List(pk.Struct({"id": pk.Int64, "score": pk.String})),
            "source": pk.String,
        },
    )
    result = pk.concat([signed, wide], how="diagonal_relaxed")
    assert result.schema["events"] == pk.List(
        pk.Struct({"id": pk.Int128, "score": pk.String})
    )
    assert result.rows() == [
        ([{"id": -1, "score": "ok"}], "new"),
        ([{"id": None, "score": "0.1"}, {"id": 7, "score": None}], None),
        ([], None),
        (None, None),
    ]


def test_ndjson_round_trips_nested_rows_with_unicode_and_line_breaks(pk):
    data = pk.from_dicts(
        [
            {
                "id": 1,
                "events": [{"text": 'a\u2028b\n"quote"'}, {"text": "ü"}],
            },
            {"id": 2, "events": []},
            {"id": 3, "events": None},
        ]
    )
    encoded = data.write_ndjson()
    assert encoded.count("\n") == 3
    assert (
        pk.read_ndjson(encoded.encode("utf-8")).to_dicts() == data.to_dicts()
    )
    assert pk.read_ndjson(encoded.encode("utf-8")).schema == data.schema
    assert data.head(0).write_ndjson() == ""


def test_json_readers_round_trip_typed_dates_and_datetimes(pk):
    from datetime import date, datetime

    moment = datetime(2026, 12, 10, 12, 30, 45, 654321)
    day = date(2026, 12, 10)
    source = pk.DataFrame(
        {"day": [day, None], "events": [[{"at": moment}], None]}
    )
    codecs = (
        (pk.read_json, source.write_json),
        (pk.read_ndjson, source.write_ndjson),
    )
    for read, write in codecs:
        restored = read(write().encode("utf-8"), schema=source.schema)
        assert restored.schema == source.schema
        assert restored.rows() == source.rows()


def test_json_readers_project_declared_fields_and_convert_numeric_values(pk):
    from datetime import date

    raw = b'{"amount":3,"trade":{"day":"2026-12-10","source":"app"},"drop":9}'
    schema = {
        "trade": pk.Struct({"day": pk.Date, "code": pk.String}),
        "amount": pk.Float64,
    }
    json = pk.read_json(b"[" + raw + b"]", schema=schema)
    ndjson = pk.read_ndjson(raw + b"\n", schema=schema)
    for result in (json, ndjson):
        assert result.schema == schema
        assert result.columns == ["trade", "amount"]
        assert result.rows() == [
            ({"day": date(2026, 12, 10), "code": None}, 3.0)
        ]


def test_json_string_ids_bypass_only_the_integer_storage_limit(piko):
    record = b'{"id":9223372036854775808}'
    for read, source in (
        (piko.read_json, b"[" + record + b"]"),
        (piko.read_ndjson, record),
    ):
        assert (
            read(source, schema={"id": piko.String}).item()
            == "9223372036854775808"
        )
        assert "64" in error_message(
            OverflowError,
            lambda read=read, source=source: read(
                source, schema={"id": piko.Int64}
            ),
        )


def test_text_readers_round_trip_piko_duration_and_offset_formats(piko):
    from datetime import datetime, timedelta, timezone

    interval = timedelta(days=-2, microseconds=123456)
    moment = datetime(2026, 12, 10, 8, tzinfo=timezone(timedelta(hours=2)))
    frame = piko.DataFrame({"elapsed": [interval, None], "at": [moment, None]})
    for read, write in (
        (piko.read_csv, frame.write_csv),
        (piko.read_json, frame.write_json),
        (piko.read_ndjson, frame.write_ndjson),
    ):
        restored = read(write().encode("utf-8"), schema=frame.schema)
        assert restored.schema == frame.schema
        assert restored.rows() == frame.rows()
        assert restored["at"].to_list()[0].isoformat() == moment.isoformat()


def test_ndjson_streams_chunks_and_keeps_late_fields_and_empty_records(piko):
    class Source:
        def __init__(self):
            self.parts = iter(
                [
                    b"\xef\xbb",
                    b'\xbf{}\n{"text":"caf\xc3',
                    b'\xa9"}\r',
                    b'\n{"v":\r42}\n',
                    b"{}",
                ]
            )

        def read(self, size):
            assert 0 < size <= 8192
            return next(self.parts, b"")

    assert piko.read_ndjson(Source()).rows() == [
        (None, None),
        ("café", None),
        (None, 42),
        (None, None),
    ]
    assert piko.read_ndjson(Source(), schema={}).shape == (4, 0)


def test_ndjson_handles_blank_lines_and_reports_invalid_records(piko):
    assert piko.read_ndjson(b'\n{"x":1}\r\n\n{"x":2}\n').rows() == [(1,), (2,)]
    schema = {"key": piko.Struct({"x": piko.Int64})}
    assert piko.read_ndjson(b"\n\n", schema=schema).schema == schema
    assert "line 3" in error_message(
        ValueError, lambda: piko.read_ndjson(b'{"x":1}\n\n{"x"')
    )
    assert "line 2 must contain an object" in error_message(
        TypeError, lambda: piko.read_ndjson(b'{"x":1}\n[2]')
    )


def test_list_filter_uses_threshold_from_containing_row(pk):
    data = pk.DataFrame(
        {
            "items": [[1, 3, None], [3, 5], [], None, [7]],
            "minimum": [2, 4, 0, 0, None],
            "keep": [True, False, True, True, None],
        }
    )
    items = pk.col("items")
    threshold = items.list.filter(pk.element().gt(pk.col("minimum")))
    by_row = items.list.filter(pk.col("keep"))
    assert data.select(threshold).rows() == [
        ([3],),
        ([5],),
        ([],),
        (None,),
        ([],),
    ]
    assert data.select(by_row).rows() == [
        ([1, 3, None],),
        ([],),
        ([],),
        (None,),
        ([],),
    ]
    assert data.head(0).select(threshold).schema == {
        "items": pk.List(pk.Int64)
    }


def test_list_filter_broadcasts_literal_source_by_row_in_groups_and_windows(
    pk,
):
    data = pk.DataFrame({"team": ["a", "b", "a"], "minimum": [2, 1, 4]})
    expr = pk.lit([1, 3, 5]).list.filter(pk.element().gt(pk.col("minimum")))
    assert data.select(result=expr).rows() == [([3, 5],), ([3, 5],), ([5],)]
    assert (
        data.select(result=expr.over("team")).rows()
        == data.select(result=expr).rows()
    )
    grouped = data.group_by("team", maintain_order=True).agg(result=expr)
    assert grouped.rows() == [("a", [[3, 5], [5]]), ("b", [[3, 5]])]
    assert (
        data.head(0).group_by("team").agg(result=expr).schema == grouped.schema
    )


def test_list_eval_filters_and_transforms_struct_elements(pk):
    data = pk.DataFrame(
        {
            "items": [
                [{"sku": "A", "units": 2}, {"sku": "B", "units": 0}, None],
                [],
                None,
                [{"sku": "D", "units": 3}],
            ]
        }
    )
    items = pk.col("items")
    units = pk.element().struct.field("units")
    result = data.select(
        totals=items.list.eval(units.sum()),
        quantities=items.list.eval(units * 2),
        cleaned=items.list.filter(units.gt(0)),
    )
    assert result.rows() == [
        ([2], [4, 0, None], [{"sku": "A", "units": 2}]),
        ([0], [], []),
        (None, None, None),
        ([3], [6], [{"sku": "D", "units": 3}]),
    ]


def test_list_eval_schema_and_independent_nested_cardinality(pk):
    data = pk.DataFrame({"n": [[2, None, 4], [], None]})
    n = pk.col("n")
    result = data.select(
        constant=n.list.eval(pk.lit(True)),
        last=n.list.eval(pk.element().get(-1, null_on_oob=True) + 1),
        counted=n.list.eval(pk.element().count().cast(pk.Int64)),
        collected=n.list.eval(pk.element().implode()),
    )
    assert result.rows() == [
        ([True, True, True], [5], [2], [[2, None, 4]]),
        ([], [None], [0], [[]]),
        (None, None, None, None),
    ]
    assert result.schema["collected"] == pk.List(pk.List(pk.Int64))
    empty = data.head(0).select(n.list.eval(pk.element().cast(pk.Float64)))
    assert empty.schema["n"] == pk.List(pk.Float64)


def test_list_eval_reuses_body_across_different_list_lengths(pk):
    data = pk.DataFrame({"n": [[3, None], [], None, [7]]})
    n, v = pk.col("n"), pk.element()
    result = data.select(
        increment=n.list.eval(v + 1), total=n.list.eval(v.sum())
    )
    assert result.rows() == [
        ([4, None], [3]),
        ([], [0]),
        (None, None),
        ([8], [7]),
    ]


def test_list_eval_reads_outer_values_and_preserves_struct_field_names(pk):
    data = pk.DataFrame(
        {"items": [[1, 3], [], None, [5, None]], "fee": [2, 4, 0, None]}
    )
    items, fee = pk.col("items"), pk.col("fee")
    element = pk.element()
    result = data.select(
        adjusted=items.list.eval(element + fee),
        fee_only=items.list.eval(fee),
        details=items.list.eval(pk.struct(fee, element.alias("item"))),
    )
    assert result.rows() == [
        ([3, 5], [2], [{"fee": 2, "item": 1}, {"fee": 2, "item": 3}]),
        ([], [4], []),
        (None, None, None),
        (
            [None, None],
            [None],
            [{"fee": None, "item": 5}, {"fee": None, "item": None}],
        ),
    ]
    assert result.schema["details"] == pk.List(
        pk.Struct({"fee": pk.Int64, "item": pk.Int64})
    )


def test_list_eval_reductions_keep_outer_values_scalar(pk):
    data = pk.DataFrame({"items": [[1, 3], [], None], "fee": [2, 4, 0]})
    items, fee = pk.col("items"), pk.col("fee")
    result = data.select(
        total=items.list.eval(pk.element().sum() + fee),
        fee_total=items.list.eval(fee.sum()),
    )
    assert result.rows() == [([6], [2]), ([4], [4]), (None, None)]


def test_nested_list_eval_captures_original_row_through_named_selectors(pk):
    data = pk.DataFrame(
        {
            "items": [[[1, 4], [3], [], None], [], None],
            "minimum": [3, 0, 0],
            "fallback": [2, 1, 0],
        }
    )
    items, element = pk.col("items"), pk.element()
    minimum = pk.coalesce(pk.col("minimum", "fallback"))
    result = data.select(
        kept=items.list.eval(element.list.filter(element.gt(minimum))),
        adjusted=items.list.eval(element.list.eval(element + minimum)),
    )
    assert result.rows() == [
        ([[4], [], [], None], [[4, 7], [6], [], None]),
        ([], []),
        (None, None),
    ]


def test_list_eval_validates_missing_names_and_parent_lengths(piko):
    data = piko.DataFrame({"items": [[1], [2]], "fee": [3, 4]})
    items = piko.col("items")
    for frame in (data, data.head(0)):
        assert "unknown column 'missing'" in error_message(
            ValueError,
            lambda frame=frame: frame.select(
                items.list.eval(piko.col("missing"))
            ),
        )
    short = items.gather_every(2).list.eval(piko.element() + piko.col("fee"))
    assert "must match the source length" in error_message(
        ValueError, lambda: data.select(short)
    )


def test_join_where_reads_columns_captured_in_list_filter(piko):
    left = piko.DataFrame({"minimum": [3, 6]})
    right = piko.DataFrame({"items": [[1, 4], [5, 7], [], None]})
    kept = piko.col("items").list.filter(
        piko.element().gt(piko.col("minimum"))
    )
    assert left.join_where(right, kept.list.len().gt(0)).rows() == [
        (3, [1, 4]),
        (3, [5, 7]),
        (6, [5, 7]),
    ]


def test_join_eager_computed_keys_keep_original_columns(pk):
    left = pk.DataFrame({"sku": [" A ", "b", "q"], "units": [3, 5, 2]})
    right = pk.DataFrame({"sku": ["B", "a"], "price": [4, 7]})
    result = left.join(
        right,
        left_on=pk.col("sku").str.strip_chars().str.to_lowercase(),
        right_on=pk.col("sku").str.to_lowercase(),
        how="left",
        maintain_order="left",
    )
    assert result.columns == ["sku", "units", "sku_right", "price"]
    assert result.rows() == [
        (" A ", 3, "a", 7),
        ("b", 5, "B", 4),
        ("q", 2, None, None),
    ]


def test_full_join_coalesces_separate_key_names(pk):
    left = pk.DataFrame({"id": [None, 1, 2], "x": [0, 10, 20]})
    right = pk.DataFrame({"key": [1, 3, None], "y": [15, 30, 0]})
    result = left.join(
        right,
        left_on="id",
        right_on="key",
        how="full",
        coalesce=True,
        nulls_equal=True,
        maintain_order="left_right",
    )
    assert result.columns == ["id", "x", "y"]
    assert result.rows() == [
        (None, 0, 0),
        (1, 10, 15),
        (2, 20, None),
        (3, None, 30),
    ]
    ordered = left.join(
        right, left_on="id", right_on="key", how="right", coalesce=False
    )
    assert ordered.columns == ["id", "x", "key", "y"]


def test_mixed_integer_joins_keep_visible_key_widths(pk):
    left = pk.DataFrame({"id": [-1, 1, None]}, schema={"id": pk.Int8})
    right = pk.DataFrame(
        {"id": [1, 2**64 - 1, None]}, schema={"id": pk.UInt64}
    )
    for how in ("inner", "left", "semi", "anti"):
        assert left.join(right, on="id", how=how).dtypes == [pk.Int8]
    assert left.join(right, on="id", how="right").dtypes == [pk.UInt64]
    assert left.join(right, on="id", how="full").dtypes == [pk.Int8, pk.UInt64]

    merged = left.join(
        right,
        on="id",
        how="full",
        coalesce=True,
        nulls_equal=True,
        maintain_order="left_right",
    )
    assert merged.schema == {"id": pk.Int128}
    assert merged.rows() == [(-1,), (1,), (None,), (2**64 - 1,)]
    assert left.dtypes == [pk.Int8]
    assert right.dtypes == [pk.UInt64]


def test_mixed_integer_composite_join_preserves_exact_values(pk):
    # Adjacent integers above 2**53 must stay distinct during matching.
    big = 2**53
    left = pk.DataFrame(
        {"a": [big, big + 1, None], "b": [1, 1, 2]},
        schema={"a": pk.UInt64, "b": pk.Int8},
    )
    right = pk.DataFrame(
        {"x": [big + 1, None, -1], "y": [1, 2, 255]},
        schema={"x": pk.Int64, "y": pk.UInt8},
    )
    result = left.join(
        right,
        left_on=["a", "b"],
        right_on=["x", "y"],
        how="full",
        coalesce=True,
        nulls_equal=True,
        maintain_order="left_right",
    )
    assert result.dtypes == [pk.Int128, pk.Int16]
    assert result.rows() == [(big, 1), (big + 1, 1), (None, 2), (-1, 255)]

    computed = left.join(right, left_on=pk.col("a") + 1, right_on="x")
    assert computed.dtypes == [pk.UInt64, pk.Int8, pk.Int64, pk.UInt8]
    assert computed.rows() == [(big, 1, big + 1, 1)]


def test_mixed_float_join_compares_stored_values(pk):
    from math import isnan

    left = pk.DataFrame(
        {"k": [0.1, -0.0, float("nan")]}, schema={"k": pk.Float16}
    )
    right = pk.DataFrame(
        {"k": [0.1, 0.0, float("nan")]}, schema={"k": pk.Float64}
    )
    # Widening Float16 preserves its rounded 0.1, distinct from Float64's.
    result = left.join(
        right, on="k", how="full", coalesce=True, maintain_order="left_right"
    )
    assert result.dtypes == [pk.Float64]
    values = result["k"].to_list()
    assert values[:2] == [0.0999755859375, 0.0]
    assert isnan(values[2])
    assert values[3:] == [0.1]
    assert left.join(right, on="k", how="anti").rows() == [(0.0999755859375,)]


def test_mixed_integer_join_empty_schema_and_validation(piko):
    left = piko.DataFrame(schema={"k": piko.UInt8})
    right = piko.DataFrame(schema={"k": piko.UInt128})
    query = left.lazy().join(right.lazy(), on="k", how="full", coalesce=True)
    assert query.collect_schema() == {"k": piko.UInt128}
    assert query.collect().dtypes == [piko.UInt128]

    signed = piko.DataFrame(schema={"k": piko.Int128})
    assert "Int128 and UInt128" in error_message(
        TypeError, lambda: signed.join(right, on="k", how="semi")
    )
    repeated = piko.DataFrame({"k": [1, 1]}, schema={"k": piko.Int16})
    assert "duplicate right join key" in error_message(
        ValueError, lambda: left.join(repeated, on="k", validate="m:1")
    )


def test_join_matches_nested_keys_and_outer_nulls(pk):
    left = pk.from_dicts(
        [
            {"key": {"store": "DE", "items": [1, None]}, "x": 1},
            {"key": None, "x": 2},
            {"key": {"store": "GB", "items": [2]}, "x": 3},
        ]
    )
    right = left.rename({"x": "y"})
    assert left.join(right, on="key", maintain_order="left").select(
        "x", "y"
    ).rows() == [(1, 1), (3, 3)]
    result = left.join(
        right, on="key", nulls_equal=True, maintain_order="left"
    )
    assert result.select("x", "y").rows() == [(1, 1), (2, 2), (3, 3)]
    exploded = left.unnest("key")
    assert exploded.join(exploded.rename({"x": "y"}), on="items").height == 2


def test_join_rejects_repeated_keys_and_aliases(piko):
    frame = piko.DataFrame({"id": [1, 2]})
    assert "distinct key" in error_message(
        ValueError, lambda: frame.join(frame, on=["id", "id"])
    )
    assert "alias is not allowed" in error_message(
        ValueError, lambda: frame.join(frame, on=piko.col("id").alias("key"))
    )


def test_asof_durations_and_unmerged_expression_keys(pk):
    from datetime import date

    left = pk.DataFrame({"day": [date(2025, 1, n) for n in (1, 2, 4, 8)]})
    right = pk.DataFrame(
        {"day": [date(2025, 1, n) for n in (1, 3, 5)], "v": [10, 30, 50]}
    )
    result = left.join_asof(right, on="day", tolerance="2d", coalesce=False)
    assert result.rows() == [
        (date(2025, 1, 1), date(2025, 1, 1), 10),
        (date(2025, 1, 2), date(2025, 1, 1), 10),
        (date(2025, 1, 4), date(2025, 1, 3), 30),
        (date(2025, 1, 8), None, None),
    ]
    n = pk.DataFrame({"t": [1, 2, 4]})
    m = pk.DataFrame({"t": [1, 3], "v": [2, 4]})
    expr_result = n.join_asof(
        m, left_on=pk.col("t") + 1, right_on="t", tolerance=1, coalesce=False
    )
    assert expr_result.rows() == [(1, 1, 2), (2, 3, 4), (4, None, None)]


def test_asof_matches_only_complete_compound_partition_keys(piko):
    left = piko.DataFrame(
        {
            "t": [1, 2, 3, 4],
            "a": ["x", "x", None, "x"],
            "b": [0, 1, 0, None],
        }
    )
    right = piko.DataFrame(
        {
            "t": [0, 0, 0, 1],
            "a": ["x", "x", None, "x"],
            "b": [0, 1, 0, None],
            "value": [10, 11, 12, 13],
        }
    )
    matched = left.join_asof(right, on="t", by=["a", "b"])
    assert matched["value"].to_list() == [10, 11, None, None]


def test_asof_rejects_unsupported_distances_and_nan(piko):
    frame = piko.DataFrame({"x": ["a", "b"]})
    assert "nearest" in error_message(
        TypeError, lambda: frame.join_asof(frame, on="x", strategy="nearest")
    )
    assert "invalid as-of tolerance" in error_message(
        TypeError, lambda: frame.join_asof(frame, on="x", tolerance=1)
    )
    numeric = piko.DataFrame({"x": [1.0, float("nan")]})
    assert "NaN" in error_message(
        ValueError, lambda: numeric.join_asof(numeric, on="x")
    )


def test_distinct_masks_and_partitions(pk):
    data = pk.DataFrame(
        {"team": ["b", "a", "b", None, "b"], "n": [2, 1, 2, 3, 5]}
    )
    assert data.is_duplicated().to_list() == [True, False, True, False, False]
    assert data.filter(data.is_unique()).rows() == [
        ("a", 1),
        (None, 3),
        ("b", 5),
    ]
    assert data.n_unique() == 4
    assert data.n_unique("team") == 3
    assert data.select(pk.col("team").is_last_distinct()).rows() == [
        (False,),
        (True,),
        (False,),
        (True,),
        (True,),
    ]
    assert data["team"].is_first_distinct().to_list() == [
        True,
        True,
        False,
        True,
        False,
    ]
    assert data["team"].is_duplicated().to_list() == [
        True,
        False,
        True,
        False,
        True,
    ]
    groups = data.partition_by("team", include_key=False, as_dict=True)
    assert list(groups) == [("b",), ("a",), (None,)]
    assert groups[("b",)].rows() == [(2,), (2,), (5,)]
    assert data.select("team").partition_by("team", include_key=False)[
        0
    ].shape == (3, 0)


def test_resample_and_interpolate_month_end_values(pk):
    from datetime import date

    data = pk.DataFrame(
        {
            "team": ["a", "a", "b", "b"],
            "day": [
                date(2026, 1, 31),
                date(2026, 4, 30),
                date(2026, 1, 31),
                date(2026, 3, 31),
            ],
            "value": [10, 40, 20, 40],
        }
    )
    grid = data.upsample(
        "day", every="1mo", group_by="team", maintain_order=True
    )
    smoothed = grid.with_columns(pk.col("value").interpolate().over("team"))
    assert smoothed["value"].to_list() == [
        10.0,
        20.0,
        30.0,
        40.0,
        20.0,
        30.0,
        40.0,
    ]
    assert smoothed.rows()[:3] == [
        ("a", date(2026, 1, 31), 10.0),
        ("a", date(2026, 2, 28), 20.0),
        ("a", date(2026, 3, 31), 30.0),
    ]


def test_interpolation_between_extreme_finite_values(piko):
    integers = piko.Series([-100, None, None, 200])
    assert integers.interpolate().to_list() == [-100.0, 0.0, 100.0, 200.0]
    for sign in (1, -1):
        scale = sign * 1e308
        x = piko.Series("x", [-scale, None, scale])
        assert x.interpolate().to_list() == [-scale, 0.0, scale]
        frame = x.to_frame().with_columns(
            piko.Series("t", [-1e308, 0.0, 1e308])
        )
        assert frame.select(piko.col("x").interpolate_by("t"))[
            "x"
        ].to_list() == [-scale, 0.0, scale]
        result = x.interpolate_by(piko.Series([0, 1, 4]))[1]
        assert abs(result / scale + 0.5) < 1e-15


def test_interpolate_nonuniform_coordinates_restores_input_order(pk):
    data = pk.DataFrame({"n": [10, None, 40, None, 20], "t": [1, 3, 4, 0, 2]})
    assert data.select(pk.col("n").interpolate_by("t")).rows() == [
        (10.0,),
        (30.0,),
        (40.0,),
        (None,),
        (20.0,),
    ]
    assert data["n"].interpolate_by(data["t"]).to_list() == [
        10.0,
        30.0,
        40.0,
        None,
        20.0,
    ]
    nearest = pk.Series("n", [None, 1, None, None, 7, None]).interpolate(
        method="nearest"
    )
    assert nearest.to_list() == [None, 1, 1, 7, 7, None]


def test_relaxed_concat_preserves_original_struct_fields(pk):
    left = pk.DataFrame({"record": [{"a": 1}]})
    right = pk.DataFrame({"record": [{"b": 2}]})
    combined = pk.concat([left, right], how="vertical_relaxed")

    assert combined.unnest("record").rows() == [(1, None), (None, 2)]
    assert left.unnest("record").columns == ["a"]
    assert right.unnest("record").columns == ["b"]


def test_gather_accepts_index_columns_nulls_and_strides(pk):
    frame = pk.DataFrame(
        {"name": ["a", "b", "c", "d"], "index": [-1, None, 7, 0]}
    )
    expected = [("d", 0), (None, None), (None, None), ("a", -1)]
    assert frame.gather("index", null_on_oob=True).rows() == expected
    assert frame.select(
        pk.col("name").gather("index", null_on_oob=True)
    ).to_series().to_list() == ["d", None, None, "a"]
    assert frame["name"].gather(
        [-1, 0, None, -5], null_on_oob=True
    ).to_list() == [
        "d",
        "a",
        None,
        None,
    ]

    assert frame.gather_every(2, 1).rows() == [("b", None), ("d", 0)]
    assert frame["name"].gather_every(3).to_list() == ["a", "d"]
    assert frame.select(pk.col("name").gather_every(2, 1)).rows() == [
        ("b",),
        ("d",),
    ]
    assert frame.gather_every(4, 9).schema == frame.schema


def test_gather_and_get_use_partition_relative_positions(pk):
    frame = pk.DataFrame(
        {"group": ["x", "y", "x", "x"], "n": [5, 6, 8, 3], "i": [1, 0, 0, -1]}
    )
    value = pk.col("n")
    aggregations = [
        value.gather([0, -1, None]).alias("ends"),
        value.get(pk.col("i").first()).alias("picked"),
        value.get(10, null_on_oob=True).alias("missing"),
        value.gather_every(2).alias("every_other"),
    ]
    grouped = frame.group_by("group", maintain_order=True).agg(aggregations)
    assert grouped.rows() == [
        ("x", [5, 3, None], 8, None, [5, 3]),
        ("y", [6, 6, None], 6, None, [6]),
    ]
    empty = frame.head(0).group_by("group").agg(aggregations)
    assert empty.columns == grouped.columns
    assert empty.rows() == []


def test_gather_reports_invalid_indices_without_a_fallback(piko):
    frame = piko.DataFrame({"n": [2, 4], "bad": ["a", "b"]})
    empty = frame.head(0).group_by("bad").agg(piko.col("n").gather([0]))
    assert empty.schema == {"bad": piko.String, "n": piko.List(piko.Int64)}

    assert "out of bounds" in error_message(
        IndexError, lambda: frame.gather([2])
    )
    assert "integer indices" in error_message(
        TypeError, lambda: frame.select(piko.col("n").gather("bad"))
    )
    assert "scalar index" in error_message(
        ValueError, lambda: frame.select(piko.col("n").get("n"))
    )
    assert "positive integer step" in error_message(
        ValueError, lambda: frame.gather_every(0)
    )


def test_gather_validates_series_dtype_even_without_values(piko):
    frame = piko.DataFrame({"x": [10, 20]})
    for values in ([], [None]):
        indices = piko.Series("ix", values, dtype=piko.String)
        for source in (frame, frame["x"], piko.col("x")):
            assert "integer indices" in error_message(
                TypeError, lambda src=source, ix=indices: src.gather(ix)
            )

        valid = piko.Series("ix", values, dtype=piko.Int64)
        assert frame.gather(valid)["x"].to_list() == values
        assert frame["x"].gather(valid).to_list() == values


def test_relaxed_diagonal_concat_reads_schema_evolution(pk):
    first = pk.DataFrame(
        {
            "id": [1, 2],
            "label": [10, 20],
            "arrived": [date(2025, 1, 1), None],
            "items": [[{"sku": 10, "count": 1}], None],
        }
    )
    second = pk.DataFrame(
        {
            "id": [3.5],
            "label": ["backorder"],
            "arrived": [datetime(2025, 1, 2, 1)],
            "items": [[{"sku": "A", "count": 2, "staged": True}]],
            "verified": [True],
        }
    )
    result = pk.concat((first, second), how="diagonal_relaxed")
    assert result.columns == ["id", "label", "arrived", "items", "verified"]
    assert result.rows() == [
        (
            1.0,
            "10",
            datetime(2025, 1, 1),
            [{"sku": "10", "count": 1, "staged": None}],
            None,
        ),
        (2.0, "20", None, None, None),
        (
            3.5,
            "backorder",
            datetime(2025, 1, 2, 1),
            [{"sku": "A", "count": 2, "staged": True}],
            True,
        ),
    ]
    assert first["label"].to_list() == [10, 20]


def test_aligned_concat_joins_multiple_tables_in_key_order(pk):
    sales = pk.DataFrame(
        {"team": ["east", "west"], "day": [1, 1], "revenue": [5, 7]}
    )
    costs = pk.DataFrame(
        {"day": [2, 1], "team": ["east", "west"], "cost": [2, 4]}
    )
    goals = pk.DataFrame(
        {"team": ["west", "east"], "day": [1, 2], "target": [8, 3]}
    )
    frames = [sales, costs, goals]

    assert pk.concat(frames, how="align").rows() == [
        ("east", 1, 5, None, None),
        ("east", 2, None, 2, 3),
        ("west", 1, 7, 4, 8),
    ]
    assert pk.concat(frames, how="align_left").rows() == [
        ("east", 1, 5, None, None),
        ("west", 1, 7, 4, 8),
    ]
    assert pk.concat(frames, how="align_inner").rows() == [
        ("west", 1, 7, 4, 8),
    ]
    assert pk.concat(frames, how="align_right").rows() == [
        ("east", 2, None, 2, 3),
        ("west", 1, 7, 4, 8),
    ]


def test_vertical_stack_for_series_and_dataframes(pk):
    first = pk.Series("source", [1, None], dtype=pk.Int64)
    second = pk.Series("next", [3], dtype=pk.Int64)
    result = pk.concat(series for series in (first, second))
    assert result.name == "source"
    assert result.dtype == pk.Int64
    assert result.to_list() == [1, None, 3]
    assert first.to_frame().vstack(
        second.alias("source").to_frame()
    ).rows() == [(1,), (None,), (3,)]
    assert first.to_list() == [1, None]


def test_aligned_concat_requires_keys_and_unambiguous_output_columns(piko):
    first = piko.DataFrame({"id": [1], "amount": [1]})
    second = piko.DataFrame({"id": [1], "amount": [2]})
    third = piko.DataFrame({"id": [1], "other": [3]})
    assert "duplicate non-key column" in error_message(
        ValueError,
        lambda: piko.concat([first, second, third], how="align_full"),
    )
    assert "at least one common column" in error_message(
        ValueError,
        lambda: piko.concat(
            [first, piko.DataFrame({"name": ["x"]})], how="align"
        ),
    )


def test_frame_equality_respects_column_order_and_compares_nan(pk):
    nan = float("nan")
    first = pk.DataFrame(
        {"n": [2, None, 4], "rate": [nan, 2.5, 5.0], "tags": [[1], [None], []]}
    )
    second = pk.DataFrame(
        {
            "n": [2.0, None, 4.0],
            "rate": [nan, 2.5, 5.0],
            "tags": [[1.0], [None], []],
        }
    )
    assert first.equals(second)
    assert not first.equals(second, null_equal=False)
    assert not first.equals(second.select("rate", "n", "tags"))
    assert not first.equals(second.reverse())
    assert first.head(0).equals(second.head(0))
    assert not pk.Series([], dtype=pk.Int64).equals(
        pk.Series([], dtype=pk.String)
    )


def test_series_equality_compares_struct_fields_by_name(pk):
    first = pk.Series(
        "left", [{"value": 2, "tag": None}, {"value": 4, "tag": "x"}]
    )
    second = pk.Series(
        "right", [{"tag": None, "value": 2.0}, {"tag": "x", "value": 4.0}]
    )
    assert first.equals(second)
    assert first.equals(second, null_equal=False)
    assert not first.equals(second, check_dtypes=True)
    assert not first.equals(second, check_names=True)
    assert first.equals(
        first.rename("left"), check_names=True, check_dtypes=True
    )


def test_equality_keeps_temporal_units_and_large_integers_exact(piko):
    assert not piko.Series([date(1970, 1, 2)]).equals(piko.Series([1]))
    assert piko.Series([date(1970, 1, 2)]).equals(
        piko.Series([datetime(1970, 1, 2)])
    )
    assert not piko.Series([2**53 + 1]).equals(piko.Series([float(2**53)]))
    assert not piko.from_dicts([{}]).equals(piko.DataFrame({}))


def test_join_where_compound_equality_preserves_pair_order(piko):
    left = piko.DataFrame({"k": [2, 1, None, 2], "x": [[1], [], [], [1]]})
    right = piko.DataFrame({"k": [1, 2, None, 2], "y": [[], [1], [], [1]]})
    keys = piko.col("k_right").eq(piko.col("k"))
    lists = piko.col("x").eq(piko.col("y"))
    result = left.join_where(right, keys, lists)
    assert result.height == 5
    assert (
        result.rows()
        == left.join(right, how="cross").filter(keys, lists).rows()
    )
