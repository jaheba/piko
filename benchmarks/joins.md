# Join measurements

The largest improvement came from storing a single row position per
lookup key. A left join against unique keys can reuse the left columns.
If a key repeats, the index switches to lists of row positions and resumes
the same iterator. This keeps the original row order and avoids scanning
the input twice. A first duplicate near the end still costs more because
the index has to convert most of its entries.

## Equality joins

Median milliseconds for seven calls after a warm-up, with 20,000 left
rows. The arrows compare Piko before and after the join changes on the
same runtime. The two Monty columns use release builds of the base
(`728a0bdf2`) and head (`bae96940e`) of
[PR #1025](https://github.com/pydantic/monty/pull/1025).

| Case | Output rows | Piko on CPython | Piko on Monty base | Piko on Monty PR | Polars |
| --- | ---: | ---: | ---: | ---: | ---: |
| Left, unique | 20,000 | 6.57 → 1.63 | 35.88 → 10.26 | 33.79 → 9.89 | 0.94 |
| Inner, half matched | 10,000 | 4.10 → 1.97 | 24.00 → 12.57 | 22.32 → 13.21 | 0.40 |
| Left, UInt32 and Int64 | 20,000 | 6.36 → 1.63 | 36.02 → 9.76 | 33.30 → 9.94 | 0.79 |
| Left, nullable | 20,000 | 5.49 → 1.68 | 30.22 → 9.65 | 29.54 → 10.26 | 0.72 |
| Inner, four rows per key | 80,000 | 8.68 → 8.53 | 55.84 → 52.37 | 46.42 → 46.85 | 1.21 |
| Left, last key repeats | 20,001 | 6.34 → 6.40 | 34.48 → 35.41 | 32.03 → 33.41 | 0.78 |
| Full, half overlap | 30,000 | 7.21 → 7.35 | 43.93 → 41.11 | 41.50 → 41.36 | 1.71 |
| Left, two key columns | 20,000 | 10.62 → 5.89 | 88.46 → 63.51 | 92.25 → 66.01 | 0.95 |
| Semi, half matched | 10,000 | 1.02 → 1.03 | 7.82 → 7.24 | 7.30 → 7.27 | 0.46 |

Packed lists helped most on the duplicate-heavy case, where both row
index lists and the result grow to 80,000 elements. With the updated
Piko code, the PR reduced peak process RSS from 37.83 to 28.00 MiB in
that case. The unique left join went from 23.45 to 22.59 MiB. RSS includes
the interpreter, imports, and input construction. Small timing and RSS
differences can reflect run-to-run noise.

## Predicate joins

Mixed-width comparisons can now use a hash index for equality and a
sorted index for ranges when both columns have a lossless common type.
On the PR build, a UInt32/Int64 equality predicate over two 1,000-row
inputs with one match per key went from 878 ms to 0.91 ms in a spot
check. The scaling check in `check_regressions.py` exercises both equality
and inequalities. Dense joins still have to materialize every output row.

## Reproduce

The run used macOS arm64, CPython 3.14.2, Polars 2.2.0 and a Piko snapshot
at `a0dae4c` with and without the join changes. Set `BASE` and `PR` to the
Monty executable paths. The benchmark checks complete rows and schemas
on 257-row inputs and checks output heights for each timed case.

```sh
uv run --locked python benchmarks/joins.py --monty "$BASE" --monty "$PR"
uv run --locked python benchmarks/check_regressions.py
```
