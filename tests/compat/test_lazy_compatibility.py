def test_lazy_query(pk):
    data = b"team,n\nA,1\nB,2\nA,3\n"
    for query in (
        pk.read_csv(data).lazy(),
        pk.scan_csv(data, schema={"team": pk.String, "n": pk.Int64}),
    ):
        selected = query.filter(pk.col("n") > 1).select(
            "team", amount=pk.col("n") * 2
        )
        totals = selected.group_by("team").agg(total=pk.col("amount").sum())
        assert totals.sort("total", descending=True).head(
            1
        ).collect().rows() == [("A", 6)]
        assert selected.with_columns(
            n=pk.col("amount") + 1
        ).collect().rows() == [("B", 4, 5), ("A", 6, 7)]


def test_lazy_preview(pk):
    query = pk.scan_csv(
        b"n,flag\n1,0\n2,1\n3,1\n4,0\n",
        schema={"n": pk.Int64, "flag": pk.Int64},
    )
    assert query.select("n").head(2).collect().rows() == [(1,), (2,)]
    assert query.filter(pk.col("flag") == 1).select("n").head(
        2
    ).collect().rows() == [(2,), (3,)]


def test_lazy_sort_prefix(pk):
    frame = pk.DataFrame(
        {
            "id": [0, 1, 2, 3, 4],
            "x": [2, None, 2, 1, None],
            "y": [3, 1, 3, None, 2],
        }
    )
    options = {
        "descending": [True, False],
        "nulls_last": [False, True],
        "maintain_order": True,
    }
    result = frame.lazy().sort(["x", "y"], **options).head(3).collect()
    assert result.rows() == [(1, None, 1), (4, None, 2), (0, 2, 3)]


def test_projection_through_aliases(pk):
    data = b"n,x,unused\n1,2,100\n3,4,200\n5,6,300\n"
    types = {name: pk.Int64 for name in ("n", "x", "unused")}
    for query in (
        pk.read_csv(data, schema=types).lazy(),
        pk.scan_csv(data, schema=types),
    ):
        # Sibling expressions read the input x. The next step reads its replacement.
        plan = (
            query.with_columns(
                x=pk.col("n") + 10,
                old_x=pk.col("x"),
                extra=pk.col("unused") + 1,
            )
            .filter(pk.col("old_x").ge(4))
            .with_columns(total=pk.col("x") + pk.col("old_x"))
            .select("total", original=pk.col("old_x"))
        )
        result = plan.collect()
        assert result.columns == ["total", "original"]
        assert result.dtypes == [pk.Int64, pk.Int64]
        assert result.rows() == [(17, 4), (21, 6)]
        assert plan.head(1).collect().rows() == [(17, 4)]


def test_lazy_scalar_projection_keeps_height(pk):
    query = pk.DataFrame({"n": [1, 2]}).lazy()
    assert query.with_columns(a=pk.lit(2)).select("a").collect().rows() == [
        (2,),
        (2,),
    ]
    assert query.select(a=pk.lit(2), n=pk.col("n")).select(
        "a"
    ).collect().rows() == [(2,), (2,)]


def test_pruned_projection_errors(piko):
    import polars
    import pytest

    for api, missing, duplicate in (
        (piko, ValueError, ValueError),
        (
            polars,
            polars.exceptions.ColumnNotFoundError,
            polars.exceptions.ComputeError,
        ),
    ):
        plan = api.DataFrame({"n": [1, 2]}).lazy()
        with pytest.raises(missing):
            plan.with_columns(x=api.col("n") + 1, y=api.col("x")).select(
                "n"
            ).collect()
        with pytest.raises(duplicate):
            plan.with_columns(api.col("n").alias("x"), x=api.col("n")).select(
                "n"
            ).collect()
