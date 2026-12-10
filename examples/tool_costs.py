"""Identify expensive tools by total cost and cost per call."""

import piko as pk

frame = pk.DataFrame(
    {
        "tool": ["search", "extract", "search", "summarize"],
        "cost_cents": [10, 4, 5, 0],
        "calls": [2, 1, 3, 0],
    }
)

result = (
    frame.group_by("tool")
    .agg(cost_cents=pk.col("cost_cents").sum(), calls=pk.col("calls").sum())
    .filter(pk.col("calls").gt(0))
    .with_columns(
        (pk.col("cost_cents") / pk.col("calls")).alias("cents_per_call")
    )
    .sort("cost_cents", descending=True)
    .rows()
)

print(result)
