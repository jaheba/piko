# Upstream Polars eager tests

These cases come from Polars 2.2.0 at [`08b2814ce638`](https://github.com/pola-rs/polars/commit/08b2814ce6386c0efe0fea512912353f42a8b7b6). The [upstream MIT license](LICENSE) applies to the copied code.

- [`DataFrame.to_dicts` doctest](https://github.com/pola-rs/polars/blob/08b2814ce6386c0efe0fea512912353f42a8b7b6/py-polars/src/polars/dataframe/frame.py#L1881-L1897)
- [`test_rows`](https://github.com/pola-rs/polars/blob/08b2814ce6386c0efe0fea512912353f42a8b7b6/py-polars/tests/unit/dataframe/test_rows.py#L54-L72)
- [`test_schema`](https://github.com/pola-rs/polars/blob/08b2814ce6386c0efe0fea512912353f42a8b7b6/py-polars/tests/unit/dataframe/test_df.py#L2129-L2134)
- [`test_empty_projection`](https://github.com/pola-rs/polars/blob/08b2814ce6386c0efe0fea512912353f42a8b7b6/py-polars/tests/unit/dataframe/test_df.py#L2154-L2158)
- [`test_none_comparison_4773`](https://github.com/pola-rs/polars/blob/08b2814ce6386c0efe0fea512912353f42a8b7b6/py-polars/tests/unit/operations/test_queries.py#L344-L352)
- [`test_sort_multicolumn_null`](https://github.com/pola-rs/polars/blob/08b2814ce6386c0efe0fea512912353f42a8b7b6/py-polars/tests/unit/operations/test_sort.py#L1180-L1182)
- [`test_expr_sort_by_multi_nulls_last`](https://github.com/pola-rs/polars/blob/08b2814ce6386c0efe0fea512912353f42a8b7b6/py-polars/tests/unit/operations/test_sort.py#L162-L193)
- [`test_group_by_args`](https://github.com/pola-rs/polars/blob/08b2814ce6386c0efe0fea512912353f42a8b7b6/py-polars/tests/unit/operations/test_group_by.py#L531-L554)
- [`test_maintain_order_after_sampling`](https://github.com/pola-rs/polars/blob/08b2814ce6386c0efe0fea512912353f42a8b7b6/py-polars/tests/unit/operations/test_queries.py#L105-L117)
- [`test_partitioned_group_by_nulls_mean_21838`](https://github.com/pola-rs/polars/blob/08b2814ce6386c0efe0fea512912353f42a8b7b6/py-polars/tests/unit/operations/test_group_by.py#L1183-L1191)
- [`test_group_count_over_null_column_15705`](https://github.com/pola-rs/polars/blob/08b2814ce6386c0efe0fea512912353f42a8b7b6/py-polars/tests/unit/operations/aggregation/test_aggregations.py#L1603-L1608)
- [`DataFrame.join` doctest](https://github.com/pola-rs/polars/blob/08b2814ce6386c0efe0fea512912353f42a8b7b6/py-polars/src/polars/dataframe/frame.py#L8533-L8593) (explicit left join)
- [`test_semi_anti_join`](https://github.com/pola-rs/polars/blob/08b2814ce6386c0efe0fea512912353f42a8b7b6/py-polars/tests/unit/operations/test_join.py#L35-L79) (eager cases)
- [`test_full_outer_join_bool`](https://github.com/pola-rs/polars/blob/08b2814ce6386c0efe0fea512912353f42a8b7b6/py-polars/tests/unit/operations/test_join.py#L950-L960)
- [`test_join_4_columns_with_validity`](https://github.com/pola-rs/polars/blob/08b2814ce6386c0efe0fea512912353f42a8b7b6/py-polars/tests/unit/operations/test_join.py#L1365-L1383)
- [`test_join_on_and_left_right_on`](https://github.com/pola-rs/polars/blob/08b2814ce6386c0efe0fea512912353f42a8b7b6/py-polars/tests/unit/operations/test_join.py#L1592-L1605)
- [`test_concat_vertically_relaxed`](https://github.com/pola-rs/polars/blob/08b2814ce6386c0efe0fea512912353f42a8b7b6/py-polars/tests/unit/functions/test_concat.py#L34-L70) (Int64 and Float64 cases)
- [`test_concat_to_empty`](https://github.com/pola-rs/polars/blob/08b2814ce6386c0efe0fea512912353f42a8b7b6/py-polars/tests/unit/functions/test_concat.py#L156-L159)
- [`test_concat_diagonal`](https://github.com/pola-rs/polars/blob/08b2814ce6386c0efe0fea512912353f42a8b7b6/py-polars/tests/unit/functions/test_concat.py#L233-L246)
- [`test_unique_on_list_df`](https://github.com/pola-rs/polars/blob/08b2814ce6386c0efe0fea512912353f42a8b7b6/py-polars/tests/unit/operations/unique/test_unique.py#L65-L71)
- [`test_unique_with_null`](https://github.com/pola-rs/polars/blob/08b2814ce6386c0efe0fea512912353f42a8b7b6/py-polars/tests/unit/operations/unique/test_unique.py#L183-L194)
- [`test_unique_keep_none_24260`](https://github.com/pola-rs/polars/blob/08b2814ce6386c0efe0fea512912353f42a8b7b6/py-polars/tests/unit/operations/unique/test_unique.py#L344-L347) (runs `unique` eagerly)

- [`Expr.min` doctest](https://github.com/pola-rs/polars/blob/08b2814ce6386c0efe0fea512912353f42a8b7b6/py-polars/src/polars/expr/expr.py#L3698-L3707)
- [`Expr.max` doctest](https://github.com/pola-rs/polars/blob/08b2814ce6386c0efe0fea512912353f42a8b7b6/py-polars/src/polars/expr/expr.py#L3633-L3642)
- [`test_nan_inf_aggregation`](https://github.com/pola-rs/polars/blob/08b2814ce6386c0efe0fea512912353f42a8b7b6/py-polars/tests/unit/operations/aggregation/test_aggregations.py#L1431-L1469) (column dictionaries and Python floats)
- [`Expr.first` doctests](https://github.com/pola-rs/polars/blob/08b2814ce6386c0efe0fea512912353f42a8b7b6/py-polars/src/polars/expr/expr.py#L4238-L4256)
- [`Expr.last` doctest](https://github.com/pola-rs/polars/blob/08b2814ce6386c0efe0fea512912353f42a8b7b6/py-polars/src/polars/expr/expr.py#L4275-L4284)
- [`test_agg_first_last_non_null_25405`](https://github.com/pola-rs/polars/blob/08b2814ce6386c0efe0fea512912353f42a8b7b6/py-polars/tests/unit/operations/test_group_by.py#L3155-L3194) (eager grouped cases)
- [`Expr.n_unique` doctest](https://github.com/pola-rs/polars/blob/08b2814ce6386c0efe0fea512912353f42a8b7b6/py-polars/src/polars/expr/expr.py#L3911-L3923) (checks output names and values; Piko counts use Int64)
- [`test_group_by_agg_n_unique_floats`](https://github.com/pola-rs/polars/blob/08b2814ce6386c0efe0fea512912353f42a8b7b6/py-polars/tests/unit/dataframe/test_df.py#L1947-L1955) (Float64 case)
- [`Expr.median` doctest](https://github.com/pola-rs/polars/blob/08b2814ce6386c0efe0fea512912353f42a8b7b6/py-polars/src/polars/expr/expr.py#L3858-L3867)
- [`Expr.quantile` doctests](https://github.com/pola-rs/polars/blob/08b2814ce6386c0efe0fea512912353f42a8b7b6/py-polars/src/polars/expr/expr.py#L4863-L4908) (scalar cases)
- [`test_quantile`](https://github.com/pola-rs/polars/blob/08b2814ce6386c0efe0fea512912353f42a8b7b6/py-polars/tests/unit/operations/aggregation/test_aggregations.py#L234-L238) (whole-frame list of quantiles)
- [`test_group_by_shorthands` and `test_group_by_shorthand_quantile`](https://github.com/pola-rs/polars/blob/08b2814ce6386c0efe0fea512912353f42a8b7b6/py-polars/tests/unit/operations/test_group_by.py#L301-L341) (eager median and quantile cases)
- [`Expr.std` doctest](https://github.com/pola-rs/polars/blob/08b2814ce6386c0efe0fea512912353f42a8b7b6/py-polars/src/polars/expr/expr.py#L3580-L3589)
- [`Expr.var` doctest](https://github.com/pola-rs/polars/blob/08b2814ce6386c0efe0fea512912353f42a8b7b6/py-polars/src/polars/expr/expr.py#L3608-L3617)
- [`test_group_by_single_value_var_std_30712`](https://github.com/pola-rs/polars/blob/08b2814ce6386c0efe0fea512912353f42a8b7b6/py-polars/tests/unit/operations/aggregation/test_aggregations.py#L190-L224) (Float64 and Int64 cases with inferred schemas)
- [`Expr.any` doctests](https://github.com/pola-rs/polars/blob/08b2814ce6386c0efe0fea512912353f42a8b7b6/py-polars/src/polars/expr/expr.py#L707-L734) (explicit column names)
- [`Expr.all` doctests](https://github.com/pola-rs/polars/blob/08b2814ce6386c0efe0fea512912353f42a8b7b6/py-polars/src/polars/expr/expr.py#L768-L795) (explicit column names)
- [`test_group_by_any_all`](https://github.com/pola-rs/polars/blob/08b2814ce6386c0efe0fea512912353f42a8b7b6/py-polars/tests/unit/operations/test_group_by.py#L2104-L2140) (eager column-key grouping with explicit column names)

The unit tests keep the upstream assertions. A local `assert_frame_equal`
helper compares column order, schema, and rows when running under either library.

Run the upstream cases directly with this command.

```sh
uv run python tests/compat/upstream/run.py
```
