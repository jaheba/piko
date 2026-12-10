"""Select two documents for the next step from relevance and freshness scores."""

import piko as pk

frame = pk.DataFrame(
    {
        "document": ["doc-a", "doc-b", "doc-c"],
        "relevance": [1.0, 0.75, 0.5],
        "freshness": [0.5, 1.0, 0.5],
    }
)

result = (
    frame.select(
        "document",
        (pk.col("relevance") * 0.75 + pk.col("freshness") * 0.25).alias(
            "score"
        ),
    )
    .sort("score", descending=True)
    .head(2)
    .rows()
)

print(result)
