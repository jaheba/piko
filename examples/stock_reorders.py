"""Draft reorder quantities when unreserved stock falls below minimum."""

import piko as pk

frame = pk.DataFrame(
    {
        "sku": ["cable", "adapter", "charger"],
        "on_hand": [12, 3, 6],
        "reserved": [9, 0, 1],
        "minimum": [4, 2, 5],
        "target": [10, 7, 8],
    }
)

result = (
    frame.with_columns(
        (pk.col("on_hand") - pk.col("reserved")).alias("available")
    )
    .filter(pk.col("available").lt(pk.col("minimum")))
    .select(
        "sku", (pk.col("target") - pk.col("available")).alias("reorder_units")
    )
    .sort("reorder_units", descending=True)
    .rows()
)

print(result)
