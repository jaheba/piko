"""Convert expense amounts using supplied rates and total them by category."""

import piko as pk

frame = pk.DataFrame(
    {
        "category": ["compute", "storage", "compute"],
        "amount": [60.0, 20.0, 40.0],
        "usd_per_unit": [1.0, 0.5, 1.25],
    }
)

result = (
    frame.with_columns(
        (pk.col("amount") * pk.col("usd_per_unit")).alias("usd")
    )
    .group_by("category")
    .agg(total_usd=pk.col("usd").sum())
    .sort("total_usd", descending=True)
    .rows()
)

print(result)
