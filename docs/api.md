# Piko API reference

Import `DataFrame`, `Expr`, `GroupBy`, `col`, `concat`, `from_dicts`, and
`lit` from `piko`. The examples use `import piko as pk`. See
[Using Piko](usage.md) for complete CPython and Monty queries.

## Column types

| Type name | Python values |
| --- | --- |
| `Boolean` | `bool` |
| `Int64` | `int` from −2⁶³ through 2⁶³ − 1 |
| `Float64` | `float` |
| `String` | `str` |
| `Null` | `None` |
| `List(T)` | A list of scalar values of type `T`, with optional `None` elements |

A column has one type for its non-null values and may also contain `None`. The
type names are string constants exported by Piko, such as `pk.Int64`. Piko
infers `Null` for empty and all-null columns and `List(Null)` for list columns
with no non-null elements. Operations that produce an empty frame retain
their output schema. Grouped collection also produces list columns.

## DataFrame

### `DataFrame(data)`

Create a frame from a dictionary of non-empty string names to equal-length
lists or tuples. Column order follows the dictionary's insertion order. Piko
copies the input values, including list cells, and rejects mixed types within
a column, including mixed integers and floats. Use `DataFrame({})`,
`DataFrame([])`, or `DataFrame(())` for a frame with no columns or rows.

Frame transformations run immediately and return a new frame.

### `from_dicts(records, *, schema=None) → DataFrame`

Convert a list of row dictionaries to a frame. Without a schema, columns follow
the order in which their names first appear across records. Missing fields are
filled with null. An explicit schema maps column names to [type names](#column-types)
and fixes their order and types, even when the input is empty or all-null.
List-valued fields accept the same values as list columns in `DataFrame(data)`.
Use `from_dicts(frame.to_dicts(), schema=frame.schema)` to retain list element
types when a batch contains only empty lists, null lists, or null elements.
Unknown fields and values that do not match the declared type raise errors.

### `concat(items, *, how="vertical") → DataFrame`

Stack a non-empty iterable of frames. The result preserves frame order and row
order. Typed empty frames contribute their schema and zero rows. `frames=` is
also accepted as a keyword for the input iterable.

| `how` | Behavior |
| --- | --- |
| `"vertical"` (default) | Require identical ordered schemas. Leading schema-less empty frames let the first frame with a schema establish it. |
| `"vertical_relaxed"` | Require identical ordered column names. A `Null` column takes the other type, and Boolean, integers, and floats promote in that order. The same rules apply to list elements. |
| `"diagonal"` | Use the union of columns in first-seen order and fill missing values with nulls. Shared columns must have the same type. |

An empty iterable or incompatible schemas raise `ValueError`.

### `select(*columns) → DataFrame`

Return the requested columns in the given order. Supply exact column names or
expressions individually or as a single list or tuple. Use `alias(name)` to
name a computed output or avoid duplicate output names. An empty selection
returns a frame with shape `(0, 0)`.

A selection containing only literals, literal-only expressions, or reductions
returns one row even for an empty frame. When selected alongside a row-level
column, literals broadcast to that column's height. A reduction over a literal or a
literal-only expression has one input value per frame or group. For example,
`pk.lit(2).sum()` returns `2` and `pk.lit(2).count()` returns `1`.

### `min() → DataFrame` and `max() → DataFrame`

Return one row with the smallest or largest value for each column. The
result keeps the column names and types and follows the rules for
`Expr.min()` and `Expr.max()`.

### `median() → DataFrame` and `quantile(quantile, interpolation="nearest") → DataFrame`

Return one summary row in the original column order. `median()` reduces numeric
and Boolean columns, and `quantile()` reduces numeric columns. Other columns
retain their types and return null. Pass a list or tuple of fractions to
`quantile()` for a list of results per numeric column.

### `std(ddof=1) → DataFrame` and `var(ddof=1) → DataFrame`

Return one summary row with the standard deviation or variance of each numeric
or Boolean column. Other columns retain their types and return null.

### `with_columns(*columns, **named_columns) → DataFrame`

Add or replace columns using exact names or expressions. Matching output names
replace existing columns in place in the output order, and new names append in
argument order. Keyword arguments name their results. String arguments refer to
columns, and other supported scalar keyword values are broadcast across rows.
Use `pk.lit(value)` for a literal string. Expressions in the same call all read
from the input frame. Use two calls when an expression depends on a column
computed by another expression. Supply at least one column and give each
argument a distinct output name.

### `filter(predicate) → DataFrame`

Keep rows where a Boolean or Null expression evaluates to `True`, in their
original order. A result of `False` or `None` drops the row.

### `sort(by, *more_by, descending=False, nulls_last=False, maintain_order=False) → DataFrame`

Sort stably by exact column names, passed individually or as a single list or
tuple. The first name is the primary key. Both `descending` and `nulls_last`
accept a Boolean applied to every key or a list or tuple with one Boolean per
key. Nulls are first by default in either direction. Equal sort keys retain
their input order with either value of `maintain_order`.
NaNs sort after numbers in ascending order and before them in descending order.
List keys compare element by element, with null elements first in ascending
order. The `nulls_last` flag controls the placement of whole null cells.

### `head(n=5) → DataFrame`

Return up to the first `n` rows, where `n` is a non-negative integer.
`head(0)` returns an empty frame with the same schema.

### `reverse() → DataFrame`

Reverse the row order while retaining the column order and types.

### `unique(subset=None, *, keep="first", maintain_order=False) → DataFrame`

Compare all columns by default, or pass a column name or a list or tuple of
names as the key. Use `keep="first"` or `keep="last"` to choose which
occurrence survives. Piko uses the first occurrence for `keep="any"`.
`keep="none"` keeps only rows whose key appears once. Nulls compare equal
to other nulls, float NaNs compare equal to other NaNs, and list cells compare
element by element.

The retained rows stay in input order with either value of `maintain_order`.
The [ticket triage example](https://github.com/jaheba/piko/blob/main/examples/ticket_triage.py) sorts chronologically
before keeping the last row per ticket.

### `join(other, on=None, how="inner", **options) → DataFrame`

Use `on` for shared keys, or provide both `left_on` and `right_on` for keys
named separately. Each accepts a column name or a list or tuple of names.
Corresponding key columns must have the same scalar type. Set `nulls_equal=True`
to match null key components. Float NaN keys match other NaNs.

| `how` | Output |
| --- | --- |
| `"inner"` (default) | Every matching pair. |
| `"left"` | Every left row, with nulls on the right for unmatched rows. |
| `"full"` | All matching pairs and unmatched rows from either side. Both sets of key columns appear. |
| `"semi"` | Left rows with a match, once per left row. |
| `"anti"` | Left rows without a match. |

Inner and left joins keep the left key columns. Overlapping right column names
receive `suffix="_right"` by default. Any remaining output-name collision raises
`ValueError`.

Piko uses left-first order by default. `maintain_order="left"` and
`"left_right"` also use left-first order, with matches expanded in right row
order. `"right"` and `"right_left"` use right-first order, with matches expanded
in left row order. In each case, unmatched rows from the other side come last.
Semi and anti joins retain the original left row order.

| `validate` | Required uniqueness |
| --- | --- |
| `"m:m"` | No uniqueness check |
| `"1:1"` | Both frames |
| `"1:m"` | Left frame |
| `"m:1"` | Right frame |

Uniqueness checks apply to matchable keys, including null keys when
`nulls_equal=True`. Semi and anti joins use the default `validate="m:m"`.
See the [invoice reconciliation example](https://github.com/jaheba/piko/blob/main/examples/invoice_reconciliation.py)
for a one-to-one left join.

### `group_by(*columns, maintain_order=False) → GroupBy`

Group by distinct column names supplied individually or as a list or tuple.
Groups appear in first-seen order with either value of `maintain_order`.

### `schema → dict[str, str]`

A snapshot that maps column names to [type names](#column-types) in column
order. Editing the snapshot leaves the underlying column types intact.

### `columns → list[str]`

Column names in frame order. Use `frame[name].to_list()` to export the values
of a single column. The column view also exposes its `name` and `dtype`.

### `shape → tuple[int, int]`

A pair containing the row count followed by the column count.

### `rows(*, named=False) → list`

Return all rows as tuples in column order. Pass `named=True` to get dictionaries
keyed by column name. Nulls are represented by `None`.

### `to_dict(*, as_series=True) → dict[str, list]`

Pass `as_series=False` to return a dictionary of copied column lists in column
order.

### `to_dicts() → list[dict]`

Return all rows as dictionaries, equivalent to `rows(named=True)`. Use
`head(n).to_dicts()` to export a preview.

## Expressions

### `col(name) → Expr`

Refer to a column by its exact, non-empty name. Characters such as `*` are
literal. The column must exist in the frame evaluating the expression.

### `lit(value) → Expr`

Create an expression from a supported scalar, including `None` for a null.
In `with_columns()`, the value broadcasts to every row. The default column
name is `literal`.

### Arithmetic and comparisons

These operations build expressions from an `Expr` and another expression or a
compatible scalar.

| Operation | Operand types and result |
| --- | --- |
| `+`, `-`, `*` | Accept numeric or Null operands. The result type is Float64 if either operand has that type, Int64 if either has that type and neither is Float64, and Null if both have type Null. |
| `/` | Accepts numeric or Null operands and produces Float64. |
| `eq(other)`, `ne(other)` | Compare for equality or inequality and produce Boolean. |
| `lt(other)`, `le(other)`, `gt(other)`, `ge(other)` | Compare order and produce Boolean. |

Scalar comparisons accept matching operand types, mixed Int64 and Float64
operands, or a Null operand. NaNs compare equal to each other and greater
than every other number. Equality and inequality also accept matching list
types, comparing elements in order with equal null elements and equal NaNs.
Arithmetic and comparison values are null whenever either
operand value is null. On CPython, the operators `==`, `!=`, `<`, `<=`, `>`, and
`>=` also build expressions. Use a named method such as `pk.col("score").ge(80)`
for queries that run in Monty. Integer results outside the Int64 range raise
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
expressions inherit their output name from the leftmost operand. For example,
`pk.lit(2) - pk.col("score")` has the default name `literal`.
`GroupBy.agg()` uses its keyword names for output names.

### `Expr.is_null() → Expr`

Return a Boolean expression that evaluates to true for null values and false
for all other values.

### `Expr.all(*, ignore_nulls=True) → Expr` and `Expr.any(*, ignore_nulls=True) → Expr`

Return a Boolean indicating whether all values are true or whether at least
one value is true, in a group or the entire frame. Numeric operands treat zero
as false and other numbers as true.

By default, nulls are ignored. When no values remain, `all()` returns true
and `any()` returns false. With `ignore_nulls=False`, a false value still
decides `all()` and a true value still decides `any()`. If nulls are present
and there is no decisive value, the result is null.

### `Expr.sum() → Expr`, `Expr.mean() → Expr`, and `Expr.count() → Expr`

Build a reduction for `group_by(...).agg(...)` or `select()`. Reductions skip
null values. `sum()` returns zero for empty and all-null inputs and has type
Float64 for Float64 inputs or Int64 for Int64 and Null inputs. `mean()` accepts
numeric and Boolean expressions, returns Float64, and yields null when there
are no non-null values. `count()` counts non-null values and returns Int64.
Piko sums Int64 values exactly before dividing for the mean. Large integers
that nearly cancel can therefore give a different result from Polars.

### `Expr.min() → Expr` and `Expr.max() → Expr`

Return the smallest or largest value in a group or the entire frame,
preserving the expression's type. Nulls are skipped. Empty and all-null
inputs return null. Float NaNs are skipped when other numbers are present,
and NaN is returned when every non-null value is NaN.

Lists compare element by element, with null elements before other values
and NaN elements after numbers.

### `Expr.median() → Expr` and `Expr.quantile(quantile, interpolation="nearest") → Expr`

Compute the median or quantile of numeric or Boolean values, returning a
Float64 result. Nulls are skipped and empty or all-null inputs return null.
An expression with type Null retains that type. NaNs sort after numeric
values and can be part of the result. The median uses linear interpolation
at 0.5.
Piko interpolates between finite endpoints even when their sum or difference
exceeds the Float64 range. In those cases Polars can return infinity.

Quantile fractions range from 0 to 1. Accepts a number, `None` for a null
result, or an expression that produces one number or null per group or frame.
In `select()`, a list or tuple of fractions produces a list of results in
fraction order. Supported interpolation methods are `nearest`, `higher`,
`lower`, `midpoint`, `linear`, and `equiprobable`.

### `Expr.std(ddof=1) → Expr` and `Expr.var(ddof=1) → Expr`

Compute the standard deviation or variance of numeric or Boolean values in a
group or the entire frame. Both use a divisor of `N - ddof`, where `N` counts
non-null values. Use `ddof=1` for the sample calculation or `ddof=0` for the
population calculation. The accepted integer range is 0 through 255.

The result is Float64, except that an input of type Null retains that type.
If `N <= ddof`, the result is null. Otherwise, a NaN or infinite input
produces NaN.
Piko subtracts the first Int64 observation before converting differences to
Float64. This preserves small spreads that Polars can round to zero for
large integer inputs.

### `Expr.first(*, ignore_nulls=False) → Expr` and `Expr.last(*, ignore_nulls=False) → Expr`

Return the first or last value in input order within a group or the entire
frame, preserving the expression's type. By default a null at the selected
end is returned. Set `ignore_nulls=True` to choose the first or last non-null
value. An empty column or a column with no eligible value returns null.

### `Expr.n_unique() → Expr`

Count distinct values in a group or the entire frame. Null counts as one
distinct value, NaNs compare equal to one another, and positive and negative
zero compare equal. Lists are compared element by element using the same
rules. An empty column returns zero. The result has type Int64.

### `len() → Expr`

Count all rows in a group or the entire frame, including rows with nulls. The
result has type Int64.

## GroupBy

### `agg(*columns, **named_columns) → DataFrame`

Evaluate positional expressions, a list or tuple of expressions, or keyword
expressions. Column names can stand in for column expressions. A row
expression collects its values in input order, including nulls. A reduction
produces a scalar per group. Output names must be distinct from the grouping
keys.

The result contains the grouping keys followed by the aggregates. Groups
appear in first-seen order, with equal key tuples in the same group, including
tuples containing nulls. Grouping an empty frame returns an empty result with
the grouping and aggregation schema.

```python
import piko as pk

frame = pk.DataFrame({'team': ['b', 'a', 'b'], 'score': [2, None, 4]})
result = frame.group_by('team').agg(
    total=pk.col('score').sum(),
    average=pk.col('score').mean(),
)
assert result.to_dicts() == [
    {'team': 'b', 'total': 6, 'average': 3.0},
    {'team': 'a', 'total': 0, 'average': None},
]
```

### `mean() → DataFrame`

Return the mean of each non-key column per group using the same rules as
`Expr.mean()`.

### `median() → DataFrame` and `quantile(quantile, interpolation="nearest") → DataFrame`

Reduce each non-key column per group using the same rules as the corresponding
expression. Grouped quantiles take one fraction per group.

### `min() → DataFrame` and `max() → DataFrame`

Return each group's smallest or largest value for every non-key column.

### `first(*, ignore_nulls=False) → DataFrame` and `last(*, ignore_nulls=False) → DataFrame`

Return the first or last value of each non-key column in every group. With
`ignore_nulls=True`, each column skips its own nulls, so values can come
from different rows of the group.

### `n_unique() → DataFrame`

Count the distinct values of each non-key column independently within
each group, using the same rules as `Expr.n_unique()`.

### `len(name=None) → DataFrame`

Return the group keys and row counts. The count column is named `len` unless
you supply a name.
