# Piko API reference

Import `DataFrame`, `Expr`, `GroupBy`, and `col` from `piko`. The examples use
`import piko as pk`. See [Using Piko](usage.md) for complete CPython and Monty
queries.

## Column types

| Type name | Python values |
| --- | --- |
| `Boolean` | `bool` |
| `Int64` | `int` from −2⁶³ through 2⁶³ − 1 |
| `Float64` | `float` |
| `String` | `str` |
| `Null` | `None` |

A column has one type for its non-null values and may also contain `None`. Piko
infers `Null` for empty and all-null inputs. Operations that produce an empty
frame retain their output schema.

## DataFrame

### `DataFrame(data)`

Create a frame from a dictionary of non-empty string names to equal-length
lists or tuples. Column order follows the dictionary's insertion order. Piko
copies the input values and rejects mixed types within a column, including
mixed integers and floats. Use `DataFrame({})` for a frame with no columns or rows.

Frame transformations run immediately and return a new frame.

### `select(*columns) → DataFrame`

Return the requested columns in the given order. Each argument is an exact
column name or an `Expr`. Use `alias(name)` to name a computed output or avoid
duplicate output names. Supply at least one column.

### `with_columns(*columns) → DataFrame`

Add or replace columns using exact names or expressions. Matching output names
replace existing columns in place in the output order, and new names append in
argument order. Expressions in the same call all read from the input frame. Use
two calls when an expression depends on a column computed by another expression.
Supply at least one column and give each argument a distinct output name.

### `filter(predicate) → DataFrame`

Keep rows where a Boolean or Null expression evaluates to `True`, in their
original order. A result of `False` or `None` drops the row.

### `sort(*columns, descending=False) → DataFrame`

Sort stably by one or more exact column names. The first name is the primary
key, and the same direction applies to all keys. Nulls sort last for each key
in either direction.

### `head(n=5) → DataFrame`

Return up to the first `n` rows, where `n` is a non-negative integer.
`head(0)` returns an empty frame with the same schema.

### `group_by(*columns) → GroupBy`

Group by one or more distinct column names. Use `agg()` on the resulting
`GroupBy` to produce the result frame.

### `schema() → dict[str, str]`

Return a copy of the mapping from column names to [type names](#column-types).

### `rows(*, named=False) → list`

Return all rows as tuples in column order. Pass `named=True` to get dictionaries
keyed by column name. Nulls are represented by `None`.

### `to_dicts() → list[dict]`

Return all rows as dictionaries, equivalent to `rows(named=True)`. Use
`head(n).to_dicts()` to export a preview.

## Expressions

### `col(name) → Expr`

Refer to a column by its exact, non-empty name. Characters such as `*` are
literal. The column must exist in the frame evaluating the expression.

### Arithmetic and comparisons

These operations build expressions from an `Expr` and another expression or a
compatible scalar.

| Operation | Operand types and result |
| --- | --- |
| `+`, `-`, `*` | Accept numeric or Null operands. The result type is Float64 if either operand has that type, Int64 if either has that type and neither is Float64, and Null if both have type Null. |
| `/` | Accepts numeric or Null operands and produces Float64. |
| `eq(other)`, `ne(other)` | Compare for equality or inequality and produce Boolean. |
| `lt(other)`, `le(other)`, `gt(other)`, `ge(other)` | Compare order and produce Boolean. |

Comparisons accept matching operand types, mixed Int64 and Float64 operands,
or a Null operand. Arithmetic and comparison values are null whenever either
operand value is null. Use the named comparison methods to build predicates
such as `pk.col("score").ge(80)`. Integer results outside the Int64 range raise
`OverflowError`.

### Boolean operations

Use Boolean or Null expressions with these operators. Binary operators also
accept `True`, `False`, and `None` on the right. Parenthesize each predicate when
combining it with other operators.

- `left & right` returns false if either operand is false, and null if either is
  null and neither is false.
- `left | right` returns true if either operand is true, and null if either is
  null and neither is true.
- `~expr` negates a Boolean result and preserves nulls.

### `Expr.alias(name) → Expr`

Set the output name used by `select()` or `with_columns()`. Without an alias,
expressions inherit their output name from the leftmost column reference.
`GroupBy.agg()` uses its keyword names for output names.

### `Expr.is_null() → Expr`

Return a Boolean expression that evaluates to true for null values and false
for all other values.

### `Expr.sum() → Expr` and `Expr.mean() → Expr`

Build a numeric reduction for use in `group_by(...).agg(...)`. Both skip null
values. `sum()` returns zero for an all-null group and has type Float64 for
Float64 input or Int64 for Int64 and Null inputs. `mean()` has type Float64 and
returns null for an all-null group.

## GroupBy

### `agg(**columns) → DataFrame`

Evaluate at least one named expression per group. Column references inside
these expressions must be inside `sum()` or `mean()`. Keyword names become
output column names and must be distinct from the grouping keys.

The result contains the grouping keys followed by the named aggregates. Groups
appear in first-seen order, with equal key tuples in the same group, including
tuples containing nulls. Grouping an empty frame returns an empty result with
the grouping and aggregation schema.

```python
import piko as pk

frame = pk.DataFrame({"team": ["b", "a", "b"], "score": [2, None, 4]})
result = frame.group_by("team").agg(
    total=pk.col("score").sum(),
    average=pk.col("score").mean(),
)
assert result.to_dicts() == [
    {"team": "b", "total": 6, "average": 3.0},
    {"team": "a", "total": 0, "average": None},
]
```
