# Changelog

## 0.2.0

### Lazy queries

- Start a query with `DataFrame.lazy()`, `pk.LazyFrame()`, or `pk.scan_csv()`. Chain filters, projections, joins, aggregations, and sorts. Inspect the plan with `explain()`, check output types with `collect_schema()`, and run the query with `collect()`.
- Scan an ordered list of CSV files as one table. With declared column types, Piko can stop after the first matching rows, stream grouped reductions, and retain only the best rows for a ranked preview.
- Use `shift()` across CSV batches and files. For example, `pk.col("amount").shift(1).over("account")` keeps the previous amount for each account in input order. Grouped shifts that look ahead or specify a sort order materialize the input.
- The optimizer skips unused columns through aliases, joins, and windows, moves eligible filters earlier, and combines `sort().head(k)` into a stable top-k selection. A preview can skip invalid records beyond its limit. Use a full read when validating a file.

### Eager operations and compatibility

- A Boolean Series used as a DataFrame index selects columns and treats null entries as false. Use `filter()` to select rows.
- Scalar `predicate=` arguments to `when()` now match the column named `predicate`. Expression arguments still supply the condition directly.
- Grouped quantiles and nonempty window partitions require a single fraction. Use `select()` to request several quantiles at once.
- Rolling floating-point sums and means use compensated summation, which can change rounding. Rolling statistics reuse work across overlapping windows.
- Equality and range predicates in `join_where()` can use indexes to find matches. Cross joins, small top-k selections, and NDJSON reads use less temporary memory.

### Documentation and notebook

- Explore the new query recipes and browser guide. The notebook kernel can open workspace files for reading, including CSV paths passed to `scan_csv()`.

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
