from tests._assertions import error_message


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
