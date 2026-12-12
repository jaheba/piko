# Monty list storage and Piko

On macOS arm64, [Monty PR #1025](https://github.com/pydantic/monty/pull/1025)
reduced peak memory for small integer columns by about 94%. Piko's declared
width made little difference when the stored values were identical. Grouping
and window timings stayed within 5% of the base build.

## Peak memory

The test vertically concatenated 50 copies of one 20,000-row batch into
a million-row column. Each number is the median peak resident set size
of three fresh processes minus the median import-only peak for that build.
These measurements include input construction, temporary allocations and
the result. Repeating the batch allows large integer objects to be shared.

| Column | Values | Base MiB | PR MiB |
| --- | --- | ---: | ---: |
| UInt8 | 0–127 | 18.14 | 1.16 |
| Int64 | 0–127 | 18.05 | 1.13 |
| Int64 | 1000–1127 | 18.25 | 9.41 |
| Int64 | 0–127 with every fifth value null | 18.27 | 1.63 |
| UInt64 | `2**63` through `2**63 + 127` | 28.25 | 28.36 |
| Float32 | 0–31.75 in quarter steps | 18.16 | 9.42 |
| Float64 | 0–31.75 in quarter steps | 17.80 | 9.44 |
| Boolean | Alternating true and false | 17.91 | 0.67 |

Monty's [packed list implementation](https://github.com/pydantic/monty/blob/bae96940ef11545ce36821a994cb63c71056d72b/crates/monty/src/types/list/packed.rs)
chooses byte slots for integers from 0 to 255, wider slots for other
signed 64-bit values, and 64-bit slots for floats. Integers above the
signed 64-bit limit fall back to generic storage. The UInt64 result applies
to that high range. Small UInt64 values can still use byte slots.

## Timing

Times are median milliseconds per call on 20,000 rows, shown as base → PR.
Each build ran seven timed calls in each of three fresh processes, with a
warm-up per operation. The two builds alternated order between trials.
The grouped and partitioned maxima use 17 groups. Rolling maxima use a
16-row window. The benchmark checks the output of each operation against
CPython on 257 rows before timing it.

| Column | Construct | Group maximum | Maximum over group | Rolling maximum |
| --- | ---: | ---: | ---: | ---: |
| UInt8 | 41.18 → 41.45 | 11.58 → 11.57 | 14.60 → 14.55 | 30.59 → 30.32 |
| Int64 small | 41.01 → 41.28 | 11.35 → 11.86 | 14.39 → 14.53 | 30.58 → 30.24 |
| Int64 wide | 41.27 → 41.17 | 11.61 → 11.32 | 14.49 → 14.26 | 30.61 → 29.91 |
| Int64 nullable | 37.48 → 37.96 | 10.84 → 10.90 | 13.77 → 13.78 | 28.20 → 28.17 |
| UInt64 high | 43.49 → 43.89 | 12.33 → 12.46 | 15.81 → 16.01 | 32.68 → 31.93 |
| Float32 | 62.49 → 62.61 | 46.29 → 45.65 | 49.22 → 48.74 | 30.25 → 29.65 |
| Float64 | 40.40 → 41.01 | 47.86 → 47.75 | 51.55 → 50.55 | 32.35 → 31.65 |
| Boolean | 24.93 → 24.60 | 46.91 → 46.48 | 50.45 → 49.76 | 33.21 → 32.70 |

The invoice workloads also showed little change. Grouped sums took
11.2 → 11.0 ms and rolling charge statistics took 248 → 247 ms. Small
differences in these single-machine runs may reflect timing noise.

## Reproduce

The run used Piko source at local revision `a0dae4c`, CPython 3.14.2,
and release builds of Monty 1.7.0 at the PR's merge base
[`728a0bdf2`](https://github.com/pydantic/monty/commit/728a0bdf2418f8f31d77d59cb3bfb185f12dbe4f)
and head [`bae96940e`](https://github.com/pydantic/monty/commit/bae96940ef11545ce36821a994cb63c71056d72b).
Set `BASE` and `PR` to the corresponding Monty CLI paths.

```sh
uv run --locked python benchmarks/monty_storage.py "$BASE" "$PR"
uv run --locked python benchmarks/compare_polars.py \
  --monty "$BASE" --monty "$PR" --sizes 20000 --repeat 7 \
  --workload group_by --workload rolling_charges --workload projection --workload filter
```
