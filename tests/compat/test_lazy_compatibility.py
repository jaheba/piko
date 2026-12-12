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


def test_filter_across_aliases_and_overwrites(pk):
    data = {
        "n": [1, 2, 3, 4],
        "flag": [None, True, False, True],
        "value": [0, 3, 1, 2],
    }
    frame = pk.DataFrame(data).lazy()
    # The predicate must read the old flag through two renames, even
    # though another expression overwrites the original name.
    query = (
        frame.with_columns(original=pk.col("flag"), flag=pk.col("n").gt(2))
        .select("flag", "n", ok=pk.col("original"), amount=pk.col("value") * 2)
        .filter(pk.col("ok") & pk.col("n").gt(1))
        .select("n", "flag", "amount")
    )
    assert query.collect().rows() == [(2, False, 6), (4, True, 4)]
    updated = frame.with_columns(flag=pk.col("n").gt(2)).filter(pk.col("flag"))
    assert updated.select("n").collect().rows() == [(3,), (4,)]
    swap = frame.select(n=pk.col("value"), value=pk.col("n")).filter(
        pk.col("n").gt(pk.col("value"))
    )
    assert swap.collect().rows() == [(3, 2)]
    constrained = frame.select("n", state=pk.col("flag")).filter(state=True)
    assert constrained.collect().rows() == [(2, True), (4, True)]


def test_filter_respects_global_inputs(pk):
    frame = pk.DataFrame({"n": [1, 2, 8, 9], "k": [0, 0, 1, 1]}).lazy()
    assert frame.with_columns(avg=pk.col("n").mean()).filter(k=1).select(
        "avg"
    ).collect().rows() == [(5.0,), (5.0,)]
    assert frame.with_columns(prev=pk.col("n").shift()).filter(k=1).select(
        "prev"
    ).collect().rows() == [(2,), (8,)]
    assert frame.head(2).filter(k=1).collect().rows() == []
    assert frame.group_by("k", maintain_order=True).agg(
        total=pk.col("n").sum()
    ).filter(pk.col("total").gt(10)).collect().rows() == [(1, 17)]
    assert frame.with_columns(double=pk.col("n") * 2).filter(
        pk.col("n").gt(pk.col("n").mean())
    ).select("n").collect().rows() == [(8,), (9,)]


def test_lazy_filter_typed_csv(pk):
    source = b"id,status,cost,qty\n1,ok,3,2\n2,void,5,8\n3,,7,3\n4,ok,10,5\n"
    q = pk.scan_csv(
        source,
        schema={
            "id": pk.Int64,
            "status": pk.String,
            "cost": pk.Int64,
            "qty": pk.Int64,
        },
    )
    selected = (
        q.with_columns(total=pk.col("cost") * pk.col("qty"))
        .filter(status="ok")
        .select("id", "total")
    )
    assert selected.collect().rows() == [(1, 6), (4, 50)]
    assert selected.head(1).collect().rows() == [(1, 6)]
    assert selected.filter(pk.col("total").gt(6)).collect().rows() == [(4, 50)]
    assert isinstance(selected.explain(optimized=False), str)


def test_lazy_csv_endpoints_and_extrema(pk):
    data = b"key,n\na,\nb,3\n" + b"c,8\n" * 2046 + b"a,5\nb,-2\nc,\na,\n"
    x = pk.col("n")
    result = (
        pk.scan_csv(data, schema={"key": pk.String, "n": pk.Int64})
        .group_by("key", maintain_order=True)
        .agg(
            lo=x.min(),
            hi=x.max(),
            start=x.first(),
            end=x.last(),
            first_valid=x.first(ignore_nulls=True),
            last_valid=x.last(ignore_nulls=True),
        )
        .collect()
    )
    assert result.rows() == [
        ("a", 5, 5, None, None, 5, 5),
        ("b", -2, 3, 3, -2, 3, -2),
        ("c", 8, 8, 8, None, 8, 8),
    ]


def test_lazy_csv_sorted_prefix(pk):
    data = b"id,score\n" + b"a,3\nb,3\n" * 1024 + b"c,5\nd,\n"
    result = (
        pk.scan_csv(data, schema={"id": pk.String, "score": pk.Int64})
        .sort("score", descending=True, nulls_last=False, maintain_order=True)
        .head(4)
        .collect()
    )
    assert result.rows() == [("d", None), ("c", 5), ("a", 3), ("b", 3)]


def test_lazy_join_and_schema(pk):
    data = {"id": [1, 1, None], "value": ["a", "b", "c"]}
    lookup = {"id": [1, 2, None], "value": ["x", "y", "z"]}
    left = pk.DataFrame(data)
    right = pk.DataFrame(lookup)
    for how in ("inner", "left", "right", "full", "semi", "anti", "cross"):
        opts = {"how": how, "maintain_order": "left", "suffix": "_lookup"}
        if how != "cross":
            opts.update(on="id", nulls_equal=True)
        query = left.lazy().join(right.lazy(), **opts)
        expected = left.join(right, **opts)
        assert list(query.collect_schema().items()) == list(
            expected.schema.items()
        )
        assert query.collect().rows() == expected.rows()
    query = left.lazy().join(
        right.lazy(),
        how="left",
        on="id",
        maintain_order="left",
        nulls_equal=True,
    )
    assert query.collect().rows() == [
        (1, "a", "x"),
        (1, "b", "x"),
        (None, "c", "z"),
    ]


def test_lazy_join_branches(pk):
    left = (
        pk.DataFrame({"n": [1, 2, 3], "cost": [10, 20, 30]})
        .lazy()
        .filter(pk.col("cost").gt(10))
    )
    lookup = (
        pk.DataFrame({"key": [2, 2, 3], "v": [4, 5, 6]})
        .lazy()
        .group_by("key")
        .agg(total=pk.col("v").sum())
    )
    result = (
        left.join(lookup, left_on="n", right_on="key", validate="m:1")
        .with_columns(weight=pk.col("total") * pk.col("cost"))
        .sort("n")
        .select("n", "weight")
    )
    assert list(result.collect_schema().items()) == [
        ("n", pk.Int64),
        ("weight", pk.Int64),
    ]
    assert result.collect().rows() == [(2, 180), (3, 180)]
    assert result.head(1).collect().rows() == [(2, 180)]


def test_lazy_collect_schema(pk):
    data = b"key,x,skip\na,1,1\nb,2,0\n"
    q = pk.scan_csv(
        data, schema={"key": pk.String, "x": pk.Int64, "skip": pk.Int64}
    )
    q = (
        q.with_columns(n=pk.col("x") + 3)
        .filter(pk.col("skip").eq(0))
        .select("key", "n")
        .group_by("key")
        .agg(avg=pk.col("n").mean())
        .sort("avg")
        .head(3)
    )
    assert list(q.collect_schema().items()) == [
        ("key", pk.String),
        ("avg", pk.Float64),
    ]
    assert q.collect().rows() == [("b", 5.0)]


def test_lazy_construction(pk):
    assert pk.LazyFrame().collect().shape == (0, 0)
    schema = {"group": pk.String, "v": pk.Int64}
    rows = [("a", 1), ("b", None)]
    for q in (
        pk.LazyFrame({"group": ["a", "b"], "v": [1, None]}, schema=schema),
        pk.LazyFrame(rows, schema=schema, orient="row"),
        pk.LazyFrame(pk.DataFrame({"group": ["a", "b"], "v": [1, None]})),
    ):
        assert q.collect().rows() == rows
        assert list(q.collect_schema().items()) == list(schema.items())
    assert pk.LazyFrame(schema=schema).collect().shape == (0, 2)


def test_sibling_aliases_read_the_same_input(pk):
    def operations(frame):
        return frame.with_columns(i=pk.col("b") + 1).with_columns(
            a=pk.col("i"), i=pk.col("b"), b=pk.col("a")
        )

    frame = pk.DataFrame({"a": [10], "b": [1], "i": [100]})
    assert operations(frame).rows() == [(2, 10, 1)]
    plan = operations(frame.lazy())
    # Polars 2.2.0 can fuse the two projections and read the new b for i.
    # Compare against its unoptimized plan and both eager APIs.
    if pk.__name__ == "polars":
        result = plan.collect(optimizations=pk.QueryOptFlags.none())
    else:
        result = plan.collect()
    assert result.rows() == [(2, 10, 1)]


def test_lazy_rank_and_limit(pk):
    data = b"id,score\na,1\nb,2\nc,\nd,2\ne,0\n"
    schema = {"id": pk.String, "score": pk.Int64}
    query = pk.scan_csv(data, schema=schema)
    assert query.limit(2).collect().rows() == [("a", 1), ("b", 2)]
    keys = [pk.col("score") + 1, "id"]
    high = query.top_k(2, by=keys, reverse=[False, True])
    low = query.bottom_k(3, by=keys, reverse=[False, True])
    assert high.sort("id").collect().rows() == [("b", 2), ("d", 2)]
    assert low.sort("id").collect().rows() == [("a", 1), ("d", 2), ("e", 0)]
    assert query.bottom_k(1, by="score", reverse=True).select(
        "score"
    ).collect().rows() == [(2,)]


def test_lazy_csv_parts(pk):
    data = [b"team,n\nA,10\nB,4\n", b"team,n\nB,20\nA,9\n"]
    types = {"team": pk.String, "n": pk.Int64}
    q = pk.scan_csv(data, schema=types)
    assert q.filter(pk.col("n").ge(9)).head(2).collect().rows() == [
        ("A", 10),
        ("B", 20),
    ]
    assert q.group_by("team").agg(pk.col("n").sum()).sort(
        "team"
    ).collect().rows() == [("A", 19), ("B", 24)]
    assert pk.scan_csv(data, schema=types, n_rows=3).collect().rows() == [
        ("A", 10),
        ("B", 4),
        ("B", 20),
    ]


def test_projected_join_keys_order_and_suffixes(pk):
    a = pk.DataFrame(
        {
            "id": [1, None, 3],
            "g": [1, 2, 3],
            "x": [10, 20, 30],
            "skip": [0, 1, 2],
        }
    )
    b = pk.DataFrame(
        {
            "key": [1, None, 4],
            "g": [1, 2, 4],
            "x": [5, 6, 7],
            "extra": [8, 9, 10],
        }
    )
    for how in ("inner", "left", "full", "right", "semi", "anti"):
        for coalesce in (True, False):
            opts = {
                "left_on": ["id", "g"],
                "right_on": ["key", "g"],
                "how": how,
                "coalesce": coalesce,
                "suffix": "_r",
                "nulls_equal": True,
                "maintain_order": "left_right",
            }
            names = (
                ["x"]
                if how in ("semi", "anti")
                else ["x_r", "g" if how != "right" or not coalesce else "key"]
            )
            eager = a.join(b, **opts).select(names)
            q = a.lazy().join(b.lazy(), **opts).select(names)
            assert q.collect().rows() == eager.rows()
            assert list(q.collect_schema().items()) == list(
                eager.schema.items()
            )
    full = a.lazy().join(
        b.lazy(),
        left_on="id",
        right_on="key",
        how="full",
        coalesce=True,
        nulls_equal=True,
        maintain_order="left_right",
    )
    assert full.select("id", "x_right").collect().rows() == [
        (1, 5),
        (None, 6),
        (3, None),
        (4, 7),
    ]


def test_projected_windows_after_join(pk):
    a = pk.scan_csv(
        b"id,g,skip\n1,a,9\n2,b,0\n3,a,0\n",
        schema={"id": pk.Int64, "g": pk.String, "skip": pk.Int64},
    )
    b = pk.scan_csv(
        b"id,v,t,skip\n1,2,2,8\n2,1,3,7\n3,5,1,6\n",
        schema={
            "id": pk.Int64,
            "v": pk.Int64,
            "t": pk.Int64,
            "skip": pk.Int64,
        },
    )
    q = (
        a.join(b, on="id", maintain_order="left")
        .select(
            previous=pk.col("v").shift().over("g", order_by="t"),
            total=pk.col("v").sum().over("g"),
        )
        .head(2)
    )
    assert q.collect().rows() == [(5, 7), (None, 1)]


def test_partially_typed_join_projection(pk):
    left = pk.scan_csv(
        b"id,x,k\n1,2,a\n,5,b\n", schema_overrides={"id": pk.Int64}
    )
    right = pk.scan_csv(b"id,x,k\n1,3,c\n,7,d\n3,9,e\n")
    for mode in ("left", "right", "full", "inner"):
        q = left.join(
            right,
            on="id",
            how=mode,
            coalesce=True,
            nulls_equal=True,
            maintain_order="left_right",
        ).select("x_right", "id")
        expected = [(3, 1), (7, None)]
        if mode in ("right", "full"):
            expected.append((9, 3))
        assert list(q.collect_schema().items()) == [
            ("x_right", pk.Int64),
            ("id", pk.Int64),
        ]
        assert q.collect().rows() == expected


def test_lazy_csv_inferred_numeric_promotion(pk):
    data = b"a,b,c\n1,0.25,true\n,2,\n3.5,,false\n"
    q = pk.scan_csv(data)
    assert dict(q.collect_schema()) == {
        "a": pk.Float64,
        "b": pk.Float64,
        "c": pk.Boolean,
    }
    assert q.collect().rows() == [
        (1.0, 0.25, True),
        (None, 2.0, None),
        (3.5, None, False),
    ]


def test_lazy_csv_shift_across_batches(pk):
    data = b"g,v\na,1\n" + b"b,2\n" * 2047 + b"a,3\na,\n"
    query = (
        pk.scan_csv(data, schema={"g": pk.String, "v": pk.Int64})
        .select(
            "g",
            prev=pk.col("v").shift(fill_value=0),
            after=pk.col("v").shift(-1),
        )
        .filter(pk.col("g") == "a")
    )
    assert query.collect().rows() == [
        ("a", 0, 2),
        ("a", 2, None),
        ("a", 3, None),
    ]


def test_grouped_shift_composite_and_null_keys(pk):
    data = (
        b"g,k,v\na,1,7\n,1,8\na,2,9\n"
        + b"b,1,4\n" * 2048
        + b"a,1,10\n,1,11\na,2,12\n"
    )
    q = (
        pk.scan_csv(
            data, schema={"g": pk.String, "k": pk.Int64, "v": pk.Int64}
        )
        .select(
            "v",
            by_pair=pk.col("v").shift().over("g", "k"),
            by_group=pk.col("v").shift(2, fill_value=-1).over("g"),
        )
        .filter(pk.col("v") >= 10)
    )
    assert q.collect().rows() == [(10, 7, 7), (11, 8, -1), (12, 9, 9)]
