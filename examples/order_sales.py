"""Summarize paid order revenue and gross profit by region and category."""

from csv import DictReader
from pathlib import Path

import piko as pk

source = Path(__file__).parent / "data" / "orders.csv"
with source.open(encoding="utf-8", newline="") as stream:
    orders = list(DictReader(stream))

frame = pk.DataFrame(
    {
        "region": [order["region"] for order in orders],
        "category": [order["category"] for order in orders],
        "status": [order["status"] for order in orders],
        "quantity": [int(order["quantity"]) for order in orders],
        "unit_price": [int(order["unit_price_cents"]) for order in orders],
        "discount": [int(order["discount_cents"]) for order in orders],
        "unit_cost": [int(order["unit_cost_cents"]) for order in orders],
    }
)

# The discount applies to the whole order. Keep money in integer cents.
result = (
    frame.filter(pk.col("status").eq("paid"))
    .with_columns(
        (pk.col("quantity") * pk.col("unit_price") - pk.col("discount")).alias(
            "revenue"
        )
    )
    .with_columns(
        (pk.col("revenue") - pk.col("quantity") * pk.col("unit_cost")).alias(
            "gross_profit"
        )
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
