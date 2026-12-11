# Changelog

## 0.1.0

### DataFrames and Series

- Construct typed DataFrames from columns, Series, or positional rows. Use `schema_overrides` to set individual column types and `orient="row"` to specify the layout.
- Use the public `Series` type for eager arithmetic, comparisons, and Boolean masks. Index DataFrames by row, column, or cell, perform arithmetic with frames, Series, or scalars, and compare results with `equals()`.
- Gather rows and values by expression or stride, rank them with `top_k()` and `bottom_k()`, count frequencies, flag duplicates, and split frames with `partition_by()`.

### Expressions and nested data

- Select columns by name, wildcard, or dtype. Combine selectors, filter on multiple predicates, chain conditional expressions, and compute sums, means, extrema, or Boolean tests across columns.
- Build typed literals, pack and extract struct fields, concatenate lists with `concat_list()`, and flatten nested data with `explode()` and `unnest()`.
- Use `list.eval()` and `list.filter()` with `element()` and columns from the same row. List positions and membership tests also accept expressions.
- Fill nulls by position or statistic, replace values from a mapping, and clean NaNs in eager operations.

### Joins and time series

- Join on computed or nested keys and control how key columns are coalesced. As-of joins accept expression keys and fixed-duration string tolerances. Range predicates can use an index, and row-wise predicate joins use less memory.
- Stack Series and DataFrames, concatenate batches with different schemas, and align frames on shared keys. Use the `join` and `explode` window mappings to attach grouped lists or return results in group order.
- Aggregate by calendar or elapsed-time windows with `group_by_dynamic()` and `rolling()`. Truncate timestamps to calendar boundaries, upsample irregular observations, and interpolate interior gaps.
- Compute fixed-window sums, extrema, and standard deviations. Use `diff()` and `pct_change()` for positional and relative changes.
- Numeric temporal casts use days since the epoch for Date and microseconds for Datetime and Duration. Aware datetime arithmetic measures elapsed time across daylight-saving transitions, including repeated local hours.

### Files and notebook

- Select CSV columns by name or position, declare null markers, and limit records with `n_rows`. Previews support multiline fields and bounded reads. Fields larger than 128 KiB round-trip on CPython and Monty.
- Read and write nested NDJSON records. JSON and NDJSON schemas select columns and struct fields, fill missing fields with null, and restore typed dates, datetimes, and durations. Declare large integer identifiers as String to preserve their digits.
- Write UTF-8 exports to Monty filesystem mounts. In the browser notebook, import and edit data files, restore them across sessions, and preview Series results.

## 0.0.2

- Combine whole-frame reductions with row expressions in `select()`, `with_columns()`, and `filter()`. Use `over()` to calculate group totals, ranks, shifts, and rolling means while keeping the original row order.
- Use computed grouping and sort keys, select columns by dtype, and clean values with `when()`, `coalesce()`, casts, and string, date, and list expressions.
- Use 16 additional reductions in projections and grouped aggregations, including `arg_min()`, `max_by()`, `null_count()`, `product()`, and `implode()`.
- Reshape frames with `pivot()`, `unpivot()`, and `explode()`. Combine tables using right, cross, as-of, and predicate joins.
- Read and write CSV and JSON with the Python standard library. `iter_rows()` now exports one row at a time.
- Fixed NaN comparisons, list equality, and the output height of literal-only projections. Common integer operations now use faster evaluation paths.
