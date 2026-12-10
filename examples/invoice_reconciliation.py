"""Find invoice discrepancies to review before approving a batch."""

import piko as pk

frame = pk.DataFrame(
    {
        "invoice": ["A", "B", "C"],
        "expected_cents": [1200, 1000, 900],
        "charged_cents": [1200, 1250, 800],
    }
)

result = (
    frame.with_columns(
        (pk.col("charged_cents") - pk.col("expected_cents")).alias(
            "delta_cents"
        )
    )
    .filter(pk.col("delta_cents").ne(0))
    .sort("delta_cents", descending=True)
    .select("invoice", "delta_cents")
    .rows()
)

print(result)
