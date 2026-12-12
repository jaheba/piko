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
