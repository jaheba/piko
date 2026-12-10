"""Find missing payments and amount discrepancies before approving invoices."""

import piko as pk


def reconcile_invoices(
    invoices: list[dict[str, pk.Scalar]], payments: list[dict[str, pk.Scalar]]
) -> pk.DataFrame:
    """Return invoices that need review, requiring one row per ID in each feed."""
    expected = pk.from_dicts(
        invoices, schema={"invoice": pk.String, "expected_cents": pk.Int64}
    )
    charged = pk.from_dicts(
        payments, schema={"invoice": pk.String, "charged_cents": pk.Int64}
    )
    return (
        expected.join(charged, on="invoice", how="left", validate="1:1")
        .with_columns(
            delta_cents=pk.col("charged_cents") - pk.col("expected_cents")
        )
        .filter(
            pk.col("charged_cents").is_null() | pk.col("delta_cents").ne(0)
        )
        .sort("delta_cents", descending=True, nulls_last=True)
        .select("invoice", "expected_cents", "charged_cents", "delta_cents")
    )


result = reconcile_invoices(
    [
        {"invoice": "A", "expected_cents": 1200},
        {"invoice": "B", "expected_cents": 1000},
        {"invoice": "C", "expected_cents": 900},
        {"invoice": "D", "expected_cents": 400},
    ],
    [
        {"invoice": "C", "charged_cents": 800},
        {"invoice": "B", "charged_cents": 1250},
        {"invoice": "A", "charged_cents": 1200},
        {"invoice": "E", "charged_cents": 600},
    ],
)

if __name__ == "__main__":
    print(result)
