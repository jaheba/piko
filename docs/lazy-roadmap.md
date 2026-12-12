# Lazy execution roadmap

The first goal is to make common queries as fast as a carefully written eager
query while keeping large inputs usable in Monty. See the [API reference](api.md#lazy-queries)
for the current rules. Measurements below describe the implementation at
each milestone. Small differences on a developer machine can be noise.

## Baseline

The initial prototype deferred execution, projected CSV columns
and streamed some typed grouped reductions. The following measurements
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
uv run --locked --with pydantic-monty==1.7.0 python benchmarks/shared_execution.py /path/to/previous/piko/src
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
- Resolve expressions and column positions once per schema. The streaming
  path now uses matching row indices directly when a single row-wise filter
  precedes grouping, optionally with plain column selections. Computed
  projections still evaluate on filtered frames.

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

### Predicate pushdown and plan reuse (implemented)

The planner moves row-wise filters through independent computations and
direct aliases. It tracks columns needed by both the filter and the output
so a narrow selection can still avoid copying unused columns. A changed
filter input, materialized mask, shift, aggregation or window can prevent
the rewrite. See `explain(optimized=False)` for the original order.

A reusable query caches the optimized steps and input column selection.
Each collection reads the current data and starts with fresh state. This
matters for small tables where planning can dominate execution.

Run `uv run --locked --with pydantic-monty==1.7.0 python benchmarks/predicate_pushdown.py`.
The eager query multiplies price and quantity before filtering, then
selects the identifier and total. Tuned eager filters first. The benchmark
checks that all four paths agree and rotates their execution order over
nine rounds. Each cell reports the median of three run medians in
microseconds per query after warmup. Input and expression construction
are outside the timed section.

| Runtime | Rows | Retained | Eager | Tuned eager | Collect existing plan | Build and collect |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CPython | 100 | 1% | 20.6 | 15.2 | 14.7 | 26.2 |
| CPython | 100,000 | 1% | 4,814 | 1,370 | 1,351 | 1,395 |
| CPython | 100,000 | 10% | 5,131 | 1,989 | 2,001 | 2,013 |
| CPython | 100,000 | 50% | 6,601 | 4,557 | 4,440 | 4,541 |
| CPython | 100,000 | 100% | 5,346 | 5,103 | 5,228 | 5,266 |
| Monty 1.7.0 | 100 | 1% | 78.9 | 58.5 | 56.2 | 102.6 |
| Monty 1.7.0 | 100,000 | 1% | 18,628 | 6,827 | 6,867 | 7,045 |
| Monty 1.7.0 | 100,000 | 10% | 19,832 | 9,309 | 8,954 | 9,056 |
| Monty 1.7.0 | 100,000 | 50% | 24,887 | 17,845 | 17,919 | 17,960 |
| Monty 1.7.0 | 100,000 | 100% | 18,720 | 18,805 | 18,650 | 18,840 |

At 1% retention on 100,000 rows, building and collecting was 3.4× as fast
as ordinary eager on CPython and 2.6× on Monty. Tuned eager already performs
the operations in this order. A filter keeping every row reuses the input
columns, explaining why 100% retention can cost less than 50%.

For a small one-off query, eager still has an advantage. The five-operation
benchmark above also shows this tradeoff across three runs. Against
commit `1cacdb4`, reusing the 16-row query reduced collection time from 23.7 to 16.8 µs on CPython and
91.8 to 63.9 µs on Monty. Rebuilding each time increased the cost from
25.1 to 29.3 µs and 97.7 to 109.0 µs, respectively. On 10,000 rows the
build-and-collect medians increased by 0.4% on CPython and 2.9% on Monty.

## 4. Streaming rankings and reductions, deferred joins (implemented)

A typed CSV scan can keep the best rows seen so far for `sort(...).head(k)`,
`top_k` and `bottom_k`. Earlier rows win ties across batches. Grouped
`min`, `max`, `first` and `last` carry one value per group and expression.
Endpoint tests cover both null-preserving and null-skipping modes.

A lazy join plans each branch separately and materializes both inputs
at the join. Grouping before the join can shrink the materialized input.
The CSV benchmark checks this by computing four reductions per country
and joining a two-row currency lookup. `collect_schema()` resolves the
output types without performing the join on data rows.

Run `uv run --locked --with pydantic-monty==1.7.0 python benchmarks/lazy_csv.py`.
Times are in milliseconds on Monty 1.7.0. Each cell is the median of
three run medians using the same method as the baseline. For ranking,
tuned eager projects the two output columns at read time and calls
`top_k` directly. Lazy uses a projected
`sort(...).head(10)` with nulls last.

| Query | Rows | Memory cap | Eager | Tuned eager | Lazy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Top ten | 300,000 | 22 MB | Exceeded | Exceeded | 543 |
| Paid totals | 300,000 | 22 MB | Exceeded | Exceeded | 620 |
| Four reductions and a join | 300,000 | 22 MB | Exceeded | Exceeded | 577 |
| Top ten | 300,000 | 64 MB | 837 | 536 | 543 |
| Paid totals | 300,000 | 64 MB | 888 | 628 | 622 |
| Four reductions and a join | 300,000 | 64 MB | 862 | 579 | 580 |
| Paid totals, 24 columns | 30,000 | 64 MB | 641 | 98 | 98 |

Streaming integer minima and maxima use the same direct column reader
as eager aggregation. Switching from generic per-row comparisons to that
reader reduced the group-and-join time from 1,017 ms in an initial run to 580 ms at 64 MB.
The lookup and number of groups are small. A join with two large inputs
still has to hold both sides in memory.

### Memory and partitioned inputs

For a fixed top ten and three groups, increasing the file from 8,193
to 524,289 records kept peak CPython allocations near 0.5 MB for each
query. This local `tracemalloc` check measured collection from disk.
Wider columns, larger values of k, or more groups need more memory.
Run `uv run --locked python benchmarks/check_regressions.py` for a smaller
check using input bytes allocated before tracing. With 16 times as many
records, top-k peaked near 364 KB and grouping near 352 KB at both sizes.

In Monty 1.7.0 a single-byte read from a 20,447,249-byte mounted file
requested a file-sized allocation. Even a one-row preview exceeded the
22 MB cap. Passing an ordered list of 16 smaller paths let the same
2,097,153 rows fit under the cap. The partition check in
`benchmarks/lazy_csv.py` runs a preview, a top-k and a grouped query in
one session. Limits and reduction state span file boundaries.

## 5. Narrowing wide joins and windows (implemented)

Run `uv run --locked --with pydantic-monty==1.7.0 python benchmarks/lazy_workloads.py`.
The tables report milliseconds, taking the median of three runs. Each run
rotates variants over five measured rounds after one warmup. Timings
include reading CSV files and constructing the query. They exclude imports,
fixture creation and comparison of output rows and schemas.

The join uses two fully typed 12,000-row, 24-column CSV files. Each side
needs just a key and one value. The selected right value has a suffix
because the same column name also exists on the left. The window query
computes a shift and a sum over 17 groups in the left file. Tuned eager
specifies two input columns per scan. Lazy infers them from the query.

| Runtime | Query | Eager | Tuned eager | Lazy |
| --- | --- | ---: | ---: | ---: |
| CPython | Join | 56.40 | 20.28 | 20.75 |
| CPython | Windows | 26.16 | 10.72 | 10.73 |
| Monty 22 MB | Join | Exceeded | 71.48 | 71.46 |
| Monty 22 MB | Windows | 110.91 | 38.68 | 38.41 |
| Monty 64 MB | Join | 230.50 | 71.41 | 71.32 |
| Monty 64 MB | Windows | 110.97 | 38.65 | 38.40 |

Projection pushdown avoids converting and storing 22 unused columns per
file. The join materializes both projected inputs. The window query also
materializes its inputs so partitions and ordering span batch boundaries.

### CSV inference and group count

For 30,000 already parsed integer strings, inferring the type took 3.57 ms
on CPython and 16.92 ms on Monty at 64 MB. Converting the same strings with
a known type took 1.28 ms and 5.30 ms respectively. These isolated timings
exclude reading and splitting the CSV.

The next table measures the full lazy scan and grouped sum for 30,000 rows
with two integer columns. Partial typing declares only the group key. Full
typing enables streaming. With 15,000 groups, the cost of retaining and
updating group state takes up more of the total time.

| Runtime | Groups | Inferred | Partial | Fully typed |
| --- | ---: | ---: | ---: | ---: |
| CPython | 17 | 18.64 | 15.81 | 12.09 |
| CPython | 15,000 | 21.45 | 18.67 | 17.11 |
| Monty 22 MB | 17 | 89.31 | 73.39 | 56.53 |
| Monty 22 MB | 15,000 | 97.60 | 81.26 | 76.76 |
| Monty 64 MB | 17 | 89.51 | 73.46 | 56.77 |
| Monty 64 MB | 15,000 | 97.77 | 81.38 | 76.86 |

### Join projection with partial schemas (implemented)

The same wide join now resolves column names from CSV headers at collection
time. This adds a header read per undeclared branch and avoids inferring
the 22 unused columns on each side. The query checks for suffix collisions
on the complete headers and validates key types after inference.

These additional cases in `benchmarks/lazy_workloads.py` report one run
of five measured rounds after warmup, in milliseconds. The key-only case
declares `id` on both inputs. In the inferred case neither input declares
any types.

| Runtime | Declared types | Eager | Tuned eager | Lazy |
| --- | --- | ---: | ---: | ---: |
| CPython | Key only | 121.10 | 23.09 | 23.48 |
| CPython | None | 123.74 | 25.44 | 25.86 |
| Monty 22 MB | Key only | Exceeded | 85.33 | 85.29 |
| Monty 22 MB | None | Exceeded | 97.32 | 98.46 |
| Monty 64 MB | Key only | 540.07 | 84.61 | 85.64 |
| Monty 64 MB | None | 553.35 | 97.77 | 98.91 |

### Reuse parsed CSV values

Inference now keeps the parsed column unless a later field requires a
fallback. A string fallback uses the original fields, including leading
zeros. If a column of integers widens to floats, bulk conversion preserves
the sign of `-0`. Schema-only queries skip the parsed column buffer.
Short integers with at most 15 digits can be represented exactly as either
Int64 or Float64, so they skip the range and precision checks.

The following medians in milliseconds compare the inferred lazy workloads
in `benchmarks/lazy_workloads.py` against commit `3646b98`. Each case ran
five times after a warmup. The grouped scans have 30,000 rows and the
wide join has 12,000 rows on each side.

| Runtime | Workload | Before | After |
| --- | --- | ---: | ---: |
| CPython | 17 groups | 18.39 | 13.70 |
| CPython | 15,000 groups | 21.25 | 16.35 |
| CPython | Wide join | 25.62 | 21.94 |
| Monty 22 MB | 17 groups | 89.02 | 71.07 |
| Monty 22 MB | 15,000 groups | 97.27 | 79.07 |
| Monty 22 MB | Wide join | 97.95 | 83.98 |
| Monty 64 MB | 17 groups | 90.31 | 72.32 |
| Monty 64 MB | 15,000 groups | 98.70 | 79.57 |
| Monty 64 MB | Wide join | 99.73 | 85.87 |

These workloads mostly contain integers. A separate microbenchmark on
30,000 copies of `3.5` showed a Monty slowdown from 11.33 to 12.18 ms
for inference and conversion alone. CPython improved from 3.07 to 2.62 ms.

### Decimal inference and input-order shifts

The parser now recognizes decimal points before testing for signed integer
or Boolean fields. A column that starts with a Boolean only needs to check
for other Booleans or nulls before falling back to text. For 30,000 copies
of `3.5`, median inference and conversion time fell from 2.65 to 2.07 ms on
CPython and from 11.92 to 10.64 ms on Monty at 64 MB. These measurements
compare seven runs after warmup against `36eed7c`.

The shift workload in `benchmarks/lazy_workloads.py` reads 150,000 typed
rows, shifts one column three rows back and two ahead, then sums both
columns over 17 groups. Both paths use the same eager projection code.
The lazy path keeps five rows across batch boundaries and forwards each
completed row to the grouped reduction once.

| Runtime | Materialized eager (ms) | Streaming lazy (ms) |
| --- | ---: | ---: |
| CPython | 74.45 | 73.92 |
| Monty 22 MB | Exceeded | 342.48 |
| Monty 64 MB | 336.74 | 343.10 |

The median of five runs after warmup shows similar runtime. Memory use
is the main benefit. In a separate filtered shift and grouping check,
CPython peak allocations stayed around 430 KB as the input grew from
8,193 to 131,073 rows. This excludes the caller's CSV bytes.

### Previous values within groups

Eager and lazy execution now share an input-order evaluator for
`shift(n).over(...)` with a nonnegative offset and a literal fill. For
`n=1` it stores one value per key. Larger offsets use a queue per group.
The lazy reader keeps this state across batches and discards it after each
collection. A negative offset can require an arbitrarily distant future
row from the same group, so those queries still materialize.

The `grouped-shift` case in `benchmarks/lazy_workloads.py` reads 300,000
typed rows, computes `pk.col("v").shift(3).over("g")` and sums the result
for each of 17 groups. Times are median milliseconds over five runs after
one warmup. The previous lazy implementation at `c3bc68c` materialized
the full input. Both current paths use the same shift evaluator.

| Runtime | Previous lazy | Current eager | Streaming lazy |
| --- | ---: | ---: | ---: |
| CPython | 154.00 | 140.63 | 135.87 |
| Monty 22 MB | Exceeded | Exceeded | 645.11 |
| Monty 64 MB | 673.99 | 643.57 | 647.26 |

A separate filtered regression check with fixed group count and offset
peaked at about 380 KB on CPython for both 8,193 and 131,073 input rows.
The measurement excludes the caller's CSV bytes. Collecting every output
row still requires memory for the result.

## Next steps

- Extend preview pushdown to filtered shifts, accounting for lookahead
  after filtering.
- Measure how many distinct keys fit in the Monty memory budget for
  several shift offsets.
