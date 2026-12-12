# Lazy execution roadmap

The first goal is to make common queries as fast as a carefully written eager
query while keeping large inputs usable in Monty. Typed previews now stop early.
Grouped CSV totals now finish within 1% of tuned eager on the two benchmark files.

## Baseline

The [prototype](api.md#lazy-queries) defers execution, projects CSV columns
and streams some typed grouped reductions. The following measurements
cover CSV scans in Monty 1.7.0 before limit pushdown.

| Query | Memory cap | Eager | Tuned eager | Lazy |
| --- | ---: | ---: | ---: | ---: |
| Group 300,000 rows, 4 columns | 22 MB | Exceeded | Exceeded | 661 ms |
| Group 300,000 rows, 4 columns | 64 MB | 873 ms | 617 ms | 664 ms |
| Group 30,000 rows, 24 columns | 64 MB | 626 ms | 96 ms | 100 ms |
| Preview 10 of 300,000 rows, 4 columns | 64 MB | 788 ms | 13 ms | 508 ms |

Run from the repository root with `uv run --locked --with pydantic-monty==1.7.0 python benchmarks/lazy_csv.py`.
Times are local medians of five runs after one warmup, including imports and
query execution. The benchmark rotates run order and checks returned rows.
Memory caps indicate whether a query completed, not peak usage.

All variants declare types for country, status and amount. Ordinary eager
reads infer the extra numeric columns. Tuned eager passes `columns=` and,
for the preview, `n_rows=10`. Grouping sums paid orders for two countries.
Lazy skips storage and conversion for 21 unused columns in the wide file,
making it 6.2× as fast as ordinary eager. Both tuned eager and lazy still
parse CSV records. Streaming adds per-batch expression evaluation and
per-row updates to group totals. Profile these costs before changing them.

## 1. Early stopping for typed previews (implemented)

The reader stops after the requested number of rows or matches. Tests count
parsed records and check quoted newlines, zero rows, insufficient matches,
trailing errors and source limits. The [API reference](api.md#lazy-queries)
describes the fallback when the query needs the full input.

| Preview of 300,000 rows, 64 MB cap | Eager | Tuned eager | Lazy |
| --- | ---: | ---: | ---: |
| First 10 rows | 787.11 ms | 13.37 ms | 12.79 ms |
| First 10 paid orders | 842.79 ms | 13.14 ms | 12.99 ms |

The plain preview went from 508 ms to about 13 ms and met the goal of
finishing within 20% of tuned eager. For the filtered preview, tuned eager
used prior knowledge that the tenth match occurs at record 14. Lazy found
that position during the scan. Both timings include Monty import and file
opening overhead. Small differences at this scale do not establish a winner.
Sparse matches can require many small batches, especially for `head(1)`.

## Shared execution for in-memory queries (implemented)

Eager methods bind directly to the functions that lazy plans use for
`filter`, `with_columns`, `select`, `sort` and `head`. Eager calls skip plan
construction. Lazy plans resolve methods by name without a separate registry.

The pipeline below runs all five operations in that order. Times are median
microseconds per pipeline over seven measured rounds after one warmup. Each
round alternates which source tree runs first. Timings exclude imports,
input construction and expression setup. The last column includes building
the lazy plan on every call.

| Runtime | Rows | Previous eager | Shared eager | Collect existing plan | Build and collect |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPython | 16 | 19.26 | 19.10 | 19.49 | 20.41 |
| CPython | 10,000 | 566.68 | 566.80 | 567.45 | 569.07 |
| Monty 1.7.0 | 16 | 74.00 | 73.89 | 75.84 | 80.99 |
| Monty 1.7.0 | 10,000 | 2,293.71 | 2,304.26 | 2,304.26 | 2,312.48 |

The shared eager pipeline stayed within 1% of the previous eager version
in these runs. Building a lazy plan still costs time on small inputs.
To repeat the comparison, pass the saved pre-refactor source directory
with lazy support to the benchmark.

```sh
uv run --locked --with pydantic-monty==1.7.0 python benchmarks/shared_execution.py /path/to/previous/src
```

## 2. Shared grouped reductions (implemented)

Streaming and materialized execution now partition groups with the same
key normalization and compile the same readers for direct column sums,
means, non-null counts and row counts. Streaming retains row indices for
one batch and resumes each group's totals in input order. Integer overflow
is checked after the final batch.

The in-memory benchmark compares the registry version with this revision.
The mixed workload computes all four reductions together on integer data
with up to 17 groups. Times are median microseconds per call.

| Runtime | Rows | Sum before | Sum after | Mixed before | Mixed after |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPython | 16 | 8.99 | 8.84 | 22.20 | 18.80 |
| CPython | 10,000 | 394.40 | 387.11 | 915.52 | 657.83 |
| Monty 1.7.0 | 16 | 33.12 | 33.26 | 77.80 | 70.12 |
| Monty 1.7.0 | 10,000 | 1,585.25 | 1,590.13 | 3,994.76 | 2,327.20 |

The 300,000-row Monty CSV query took 628 ms with streaming and 624 ms
with tuned eager at 64 MB. At 22 MB, streaming finished in 628 ms and
both eager reads exceeded the limit. The wide file took 97 ms in both
modes at 64 MB. These CSV workloads have only two groups.

### Further measurements

- Measure parsing, conversion, filtering and aggregation separately. Vary
  filter selectivity, group count and batch size on CPython and Monty.
- Resolve expressions and column positions once per schema. For simple
  filters, update accumulators from matching row indices without copying
  filtered frames. Preserve nulls, first-seen order and overflow checks.

**Acceptance** — Keep the 300,000-row query within 22 MB in Monty.
Target parity with tuned eager at 64 MB on both grouped workloads. Track
high-cardinality cases separately because state grows with group count.

## 3. Optimize across operations

### Stable top-k (implemented)

Adjacent lazy `sort(...).head(k)` uses the same batched ranking as eager
`top_k` with the original sort options. The following in-memory timings
are medians in milliseconds for 100,000 rows, excluding input creation.
The lazy column includes plan construction and collection.

| Runtime | k | Full sort and head | Eager top_k | Lazy sort and head |
| --- | ---: | ---: | ---: | ---: |
| CPython | 10 | 12.75 | 6.70 | 6.59 |
| CPython | 1,000 | 12.47 | 9.00 | 8.88 |
| CPython | 50,000 | 13.06 | 11.63 | 11.70 |
| Monty 1.7.0 | 10 | 18.84 | 10.68 | 10.72 |
| Monty 1.7.0 | 1,000 | 18.85 | 12.28 | 12.26 |
| Monty 1.7.0 | 50,000 | 19.61 | 15.44 | 15.68 |

Run `uv run --locked --with pydantic-monty==1.7.0 python benchmarks/top_k.py`.
The benchmark rotates execution order over nine rounds and checks results
against the full sort. Scores are random integers with ties and no nulls.
For k = 10, peak CPython allocations measured by tracemalloc were 6,395,424
bytes for the full sort, 57,928 for eager top-k and 58,192 for lazy execution.
Computed keys and CSV inputs can require additional memory.

### Projection pushdown through aliases (implemented)

The planner traces the columns required by a final selection through
row-wise projections and simple filters. Compatibility tests compare
column order, dtypes, alias resolution, scalar broadcasting and validation
failures with Polars. Piko keeps its existing exception types.

The wide workload in `benchmarks/shared_execution.py` defines twelve
derived columns and keeps one alongside a source column. The tuned eager
query computes only the requested output. Median times in microseconds
include lazy planning at collection and exclude input construction.

| Runtime | Rows | Lazy at 0df46c7 | Lazy with pruning | Tuned eager |
| --- | ---: | ---: | ---: | ---: |
| CPython | 16 | 126 | 50 | 13 |
| CPython | 10,000 | 5,680 | 539 | 506 |
| Monty 1.7.0 | 16 | 543 | 230 | 48 |
| Monty 1.7.0 | 10,000 | 20,628 | 2,045 | 1,677 |

Planning can cost more than it saves when all outputs are needed.
Track the existing five-operation pipeline alongside the wide workload.

### Further rewrites

Move filters earlier only when their inputs and observable results are
unchanged. Check nulls, overwrites, partial expressions and aggregation
boundaries against Polars on both CPython and Monty.

## 4. Expand coverage based on workloads

Consider more streaming reductions, then lazy joins and windows. For each
addition, document when the plan materializes data, test the fallback and
measure a representative query. Keep timing targets advisory until repeated
runs on a fixed runner establish normal variance.
