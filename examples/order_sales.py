"""Summarize paid order revenue and gross profit by region and category."""

from pathlib import Path

import piko as pk

source = Path(__file__).parent / "data" / "orders.csv"
frame = pk.read_csv(source)

# The discount applies to the whole order. Keep money in integer cents.
result = (
    frame.filter(pk.col("status").eq("paid"))
    .with_columns(
        (
            pk.col("quantity") * pk.col("unit_price_cents")
            - pk.col("discount_cents")
        ).alias("revenue")
    )
    .with_columns(
        (
            pk.col("revenue") - pk.col("quantity") * pk.col("unit_cost_cents")
        ).alias("gross_profit")
    )
    .group_by("region", "category")
    .agg(
        units_sold=pk.col("quantity").sum(),
        revenue_cents=pk.col("revenue").sum(),
        gross_profit_cents=pk.col("gross_profit").sum(),
    )
    .sort("revenue_cents", descending=True)
)

print(result)
