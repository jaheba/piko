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

The unit tests keep the upstream assertions.

Run the upstream cases directly with this command.

```sh
uv run python tests/compat/upstream/run.py
```
