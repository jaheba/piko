"""Find extracted claims that need a source or a supporting quote."""

import piko as pk

frame = pk.DataFrame(
    {
        "claim": ["A", "B", "C"],
        "source_url": [
            "https://example.test/a",
            None,
            "https://example.test/c",
        ],
        "quote": ["Excerpt A", "Excerpt B", None],
    }
)

result = (
    frame.filter(pk.col("source_url").is_null() | pk.col("quote").is_null())
    .select("claim", "source_url", "quote")
    .rows()
)

print(result)
