---
hide:
  - navigation
---

# Recipes

Each example runs independently. You can paste it into a Python session
or a cell in the [browser notebook](browser.md).

## Preserve IDs when reading CSV

An ID like `007` looks numeric. Set its type when reading the file so that
the zeros survive. Use `null_values` to distinguish a missing amount from zero.

```python
import piko as pk

csv = b"id,cents\n007,500\n012,NA\n"
payments = pk.read_csv(
    csv, schema_overrides={"id": pk.String}, null_values="NA"
)

assert payments.filter(pk.col("cents").is_null()).to_dicts() == [
    {"id": "012", "cents": None}
]
assert payments["id"].to_list() == ["007", "012"]
```

For a file on disk, replace `csv` with its path. See
[text input and output](api.md#text-input-and-output) for more options.

## Find orders without a payment

An anti join keeps rows on the left whose key has no match on the right.
A payment of zero still counts as a match.

```python
import piko as pk

orders = pk.DataFrame({"id": [1, 2, 3], "item": ["Tea", "Coffee", "Tea"]})
payments = pk.DataFrame({"id": [1, 3], "cents": [250, 0]})

missing = orders.join(payments, on="id", how="anti")
assert missing.to_dicts() == [{"id": 2, "item": "Coffee"}]
```

Use `how="left"` if you want to keep every order and add payment columns.
Multiple payments for one order then produce multiple rows.

## Compare each sale with its group

Use `group_by().agg()` for one row per item. To keep every sale, use
`over("item")` to put the group mean alongside each original value.

```python
import piko as pk

sales = pk.DataFrame({"item": ["Tea", "Coffee", "Tea"], "cups": [2, 1, 4]})
cups = pk.col("cups")
report = sales.with_columns(average=cups.mean().over("item"))

assert report.filter(cups > pk.col("average")).to_dicts() == [
    {"item": "Tea", "cups": 4, "average": 3.0}
]
```

The two tea sales average three cups. Coffee has only one sale, so it
equals its own average. See [window expressions](api.md#windows-and-ordered-expressions)
for calculations that also depend on row order.
