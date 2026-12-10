# Changelog

## Unreleased

- Build typed literals, combine columns with `concat_list()`, and use expressions for list positions and membership.
- Compare DataFrames and Series with `equals()` and clean nulls and NaNs in eager operations.
- Attach grouped list results or return groups in order with the `join` and `explode` window mappings.
- Concatenate batches with changing schemas, align frames on common keys, and stack Series.
- Gather rows and values by expression or stride, and rank them with `top_k()` and `bottom_k()`.
- Chain conditional expressions, coalesce selectors, and compute row-wise Boolean tests, extrema, and text.
- Upsample observations onto regular grids and fill interior gaps with interpolation.
- Count value frequencies, identify duplicate rows, and split tables with `partition_by()`.
- Match as-of joins on expressions and use fixed-duration string tolerances for temporal keys.
- Join on computed or nested keys and control how key columns are coalesced.
- Evaluate and filter elements inside each list with `list.eval()`, `list.filter()`, and `element()`.
- Read and write newline-delimited JSON, including nested records.
- Read nested records with Struct and List types, pack and extract fields, and flatten them with `explode()` and `unnest()`.

- Aggregate by calendar buckets and elapsed time with `group_by_dynamic()` and `rolling()`.

- Bucket dates and datetimes by calendar boundaries with `dt.truncate()`.
- Compute fixed-window sums, minima, maxima, and standard deviations in expressions and Series.
- Calculate positional differences and relative changes with `diff()` and `pct_change()`.
- Fill nulls by position or statistic and replace values by mapping in expressions and Series.
- Sum or average values across rows and append columns with `hstack()` or horizontal `concat()`.

- Select named groups of columns and wildcards with `col()`, and combine multiple predicates and equality constraints in `filter()`.
- Compare Series and use Boolean masks to filter rows and column values.
- Add a public `Series` for eager column operations. DataFrames now support row, cell, and column indexing, and arithmetic with other frames, Series, and scalars.

## 0.0.2

- Combine whole-frame reductions with row expressions in `select()`, `with_columns()`, and `filter()`. Use `over()` to calculate group totals, ranks, shifts, and rolling means while keeping the original row order.
- Use computed grouping and sort keys, select columns by dtype, and clean values with `when()`, `coalesce()`, casts, and string, date, and list expressions.
- Use 16 additional reductions in projections and grouped aggregations, including `arg_min()`, `max_by()`, `null_count()`, `product()`, and `implode()`.
- Reshape frames with `pivot()`, `unpivot()`, and `explode()`. Combine tables using right, cross, as-of, and predicate joins.
- Read and write CSV and JSON with the Python standard library. `iter_rows()` now exports one row at a time.
- Fixed NaN comparisons, list equality, and the output height of literal-only projections. Common integer operations now use faster evaluation paths.
