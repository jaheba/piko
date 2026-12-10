from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
INVOICE_EXAMPLE = (ROOT / "examples" / "invoice_reconciliation.py").read_text()


@pytest.fixture(scope="module")
def monty_runner():
    monty = pytest.importorskip("pydantic_monty")
    with (
        monty.MountDir(
            host_path=ROOT / "src", virtual_path="/data", mode="read-only"
        ) as mount,
        monty.Monty() as pool,
    ):

        def run(source):
            with pool.checkout() as session:
                return session.feed_run(
                    source + "\nresult",
                    mount=mount,
                    print_callback=lambda *_: None,
                )

        yield run


@pytest.fixture(params=["cpython", "monty"])
def run_piko(request):
    def run_cpython(source):
        namespace = {"__name__": "__test__"}
        exec(source, namespace)  # noqa: S102 (shared test fixtures)
        return namespace["result"]

    run = (
        run_cpython
        if request.param == "cpython"
        else request.getfixturevalue("monty_runner")
    )
    return lambda source: run("import piko as pk\n" + source)


def test_from_dicts_infers_and_fills_missing_fields(run_piko):
    result = run_piko(
        """
inferred = pk.from_dicts([{"name": "Ada"}, {}, {"score": 10, "name": "Sam"}])
typed = pk.from_dicts([{"name": "Ada"}], schema={"score": pk.Int64, "name": pk.String})
empty = pk.from_dicts([], schema={"score": pk.Int64})
zero_columns = pk.from_dicts([{}, {}])
result = (
    list(inferred.schema), inferred.to_dicts(),
    list(typed.schema), typed.to_dicts(),
    empty.schema, empty.to_dicts(),
    zero_columns.shape, zero_columns.rows(), zero_columns.to_dicts(),
)
"""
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
        {"score": "Int64"},
        [],
        (2, 0),
        [(), ()],
        [{}, {}],
    )


@pytest.mark.parametrize(
    ("expression", "error", "message"),
    [
        ("pk.from_dicts([1])", "TypeError", "record 0 must be a dict"),
        (
            'pk.from_dicts([{"other": 1}], schema={"id": pk.Int64})',
            "ValueError",
            "unknown column 'other'",
        ),
        (
            'pk.from_dicts([{"id": 1}], schema={"id": pk.String})',
            "TypeError",
            "expected String",
        ),
        (
            'pk.from_dicts([{"id": 1}, {"id": "1"}])',
            "ValueError",
            "mixed types",
        ),
        (
            'pk.from_dicts([], schema={"id": "Unknown"})',
            "ValueError",
            "unknown type",
        ),
    ],
)
def test_from_dicts_rejects_invalid_data(run_piko, expression, error, message):
    actual = run_piko(
        f"""
result = ""
try:
    {expression}
except {error} as exc:
    result = str(exc)
"""
    )
    assert message in actual


def test_left_join_preserves_order_and_never_matches_null_keys(run_piko):
    result = run_piko(
        """
left = pk.DataFrame({
    "id": [2, 1, None, 1], "region": ["de", "uk", "uk", None],
    "amount": [10, 20, 30, 40],
})
right = pk.DataFrame({
    "region": ["uk", "de", "uk", "uk", None], "id": [1, 2, 1, None, 1],
    "amount": [21, 11, 22, 31, 41],
})
joined = left.join(right, on=["id", "region"], how="left", suffix="_paid", validate="1:m")
result = (list(joined.schema), joined.schema, joined.rows())
"""
    )
    assert result == (
        ["id", "region", "amount", "amount_paid"],
        {
            "id": "Int64",
            "region": "String",
            "amount": "Int64",
            "amount_paid": "Int64",
        },
        [
            (2, "de", 10, 11),
            (1, "uk", 20, 21),
            (1, "uk", 20, 22),
            (None, "uk", 30, None),
            (1, None, 40, None),
        ],
    )


def test_left_join_preserves_typed_columns_on_empty_inputs(run_piko):
    result = run_piko(
        """
left = pk.DataFrame({"id": [1, 2]})
right = pk.from_dicts([], schema={"id": pk.Int64, "paid": pk.Boolean})
joined = left.join(right, on="id", how="left")
empty = left.head(0).join(right, on="id", how="left")
result = (joined.schema, joined.rows(), empty.schema, empty.shape)
"""
    )
    schema = {"id": "Int64", "paid": "Boolean"}
    assert result == (schema, [(1, None), (2, None)], schema, (0, 2))


def test_left_join_expands_duplicate_keys_by_default(run_piko):
    result = run_piko(
        """
left = pk.DataFrame({"id": [1, 1], "invoice": ["a", "b"]})
right = pk.DataFrame({"id": [1, 1], "paid": [10, 20]})
result = left.join(right, on="id", how="left").rows()
"""
    )
    assert result == [
        (1, "a", 10),
        (1, "a", 20),
        (1, "b", 10),
        (1, "b", 20),
    ]


def test_left_join_float_keys_and_duplicate_nulls(run_piko):
    result = run_piko(
        """
left = pk.DataFrame({"id": [float("nan"), -0.0, None, None]})
right = pk.DataFrame({"id": [0.0, float("nan"), None, None], "paid": [1, 2, 3, 4]})
result = left.join(right, on="id", how="left", validate="1:1").select("paid").rows()
"""
    )
    assert result == [(2,), (1,), (None,), (None,)]


def test_join_with_different_keys_and_right_order(run_piko):
    result = run_piko(
        """
left = pk.DataFrame({"id": [2, 1, 3], "amount": [20, 10, 30]})
right = pk.DataFrame({"key": [1, 2, 1, 4], "amount": [100, 200, 101, 400]})
inner = left.join(right, left_on="id", right_on="key", suffix="_paid")
full = left.join(
    right, left_on="id", right_on="key", how="full",
    suffix="_paid", maintain_order="right_left",
)
result = (inner.columns, inner.rows(), full.columns, full.rows())
"""
    )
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


def test_semi_and_anti_joins_with_null_matches(run_piko):
    result = run_piko(
        """
left = pk.DataFrame({"id": [2, None, 1, 3], "amount": [20, 0, 10, 30]})
right = pk.DataFrame({"id": [1, None, 1]})
result = (
    left.join(right, on="id", how="semi").rows(),
    left.join(right, on="id", how="semi", nulls_equal=True).rows(),
    left.join(right, on="id", how="anti", nulls_equal=True).rows(),
)
"""
    )
    assert result == ([(1, 10)], [(None, 0), (1, 10)], [(2, 20), (3, 30)])


@pytest.mark.parametrize(
    ("right", "error", "message"),
    [
        ('{"id": ["1"]}', "TypeError", "Int64 and String"),
        ('{"other": [1]}', "ValueError", "unknown column 'id'"),
        (
            '{"id": [1], "paid": [2]}',
            "ValueError",
            "duplicate join output column 'paid_right'",
        ),
    ],
)
def test_left_join_rejects_invalid_inputs(run_piko, right, error, message):
    result = run_piko(
        f"""
left = pk.DataFrame({{"id": [1], "paid": [0], "paid_right": [0]}})
result = ""
try:
    left.join(pk.DataFrame({right}), on="id", how="left")
except {error} as exc:
    result = str(exc)
"""
    )
    assert message in result


def test_invoice_reconciliation_reports_amounts_and_missing_payments(run_piko):
    result = run_piko(
        INVOICE_EXAMPLE
        + """
no_payments = reconcile_invoices([{"invoice": "X", "expected_cents": 10}], [])
result = (result.to_dicts(), no_payments.to_dicts())
"""
    )
    assert result == (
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


@pytest.mark.parametrize("side", ["left", "right"])
def test_invoice_reconciliation_rejects_duplicate_ids(run_piko, side):
    actual = run_piko(
        INVOICE_EXAMPLE
        + f"""
invoices = [{{"invoice": "X", "expected_cents": 10}}]
payments = [{{"invoice": "X", "charged_cents": 10}}]
if {side!r} == "left":
    invoices.append(invoices[0])
else:
    payments.append(payments[0])
result = ""
try:
    reconcile_invoices(invoices, payments)
except ValueError as exc:
    result = str(exc)
"""
    )
    assert actual == f"duplicate {side} join key ('X',)"
