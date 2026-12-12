import piko as pk


def test_streaming_totals():
    source = (
        b"team,status,n,unused\n"
        + b"B,paid,2,ignored\nA,void,5,x\n" * 1024
        + b"A,paid,,x\nB,paid,4,x\n"
    )
    query = (
        pk.scan_csv(
            source,
            schema_overrides={
                "team": pk.String,
                "status": pk.String,
                "n": pk.Int64,
            },
        )
        .filter(pk.col("status") == "paid")
        .select("team", amount=pk.col("n") * 2)
        .group_by("team", maintain_order=True)
        .agg(
            pk.col("amount").sum().alias("total"),
            avg=pk.col("amount").mean(),
            valid=pk.col("amount").count(),
            rows=pk.len(),
        )
    )
    assert "STREAM THROUGH AGG" in query.explain()
    assert "unused" not in query.explain()
    assert query.collect().rows() == [
        ("B", 4104, 4104 / 1025, 1025, 1025),
        ("A", 0, None, 0, 1),
    ]
    assert query.sort("total").head(1).collect().rows() == [
        ("A", 0, None, 0, 1)
    ]


def test_deferred_reusable_path(tmp_path):
    path = tmp_path / "input.csv"
    query = pk.scan_csv(path, schema_overrides={"ignored": pk.Int64}).select(
        "n"
    )
    assert query.explain().splitlines()[0] == "CSV SCAN n"
    path.write_text("ignored,n\nbad,1\n")
    assert query.collect().rows() == [(1,)]
    path.write_text("ignored,n\nbad,2\n")
    assert query.collect().rows() == [(2,)]


def test_stream_empty_and_exact_batch():
    schema = {"k": pk.String, "n": pk.Int64}
    for size in (0, 2048, 2049):
        source = b"k,n\n" + b",2\n" * size
        for threshold in (0, 3):

            def query(frame, threshold=threshold):
                return (
                    frame.filter(pk.col("n").gt(threshold))
                    .group_by("k")
                    .agg(total=pk.col("n").sum())
                )

            expected = query(pk.read_csv(source, schema=schema))
            result = query(pk.scan_csv(source, schema=schema)).collect()
            assert result.rows() == expected.rows()
            assert result.schema == expected.schema


def test_inference_and_global_operations():
    data = b"k,n\na,1\n" + b"b,2\n" * 2048 + b"a,4.5\n"
    for options in (
        {},
        {"schema_overrides": {"k": pk.String, "n": pk.Float64}},
    ):
        query = (
            pk.scan_csv(data, **options)
            .sort("n", descending=True)
            .head(2)
            .group_by("k")
            .agg(total=pk.col("n").sum())
        )
        assert ("STREAM THROUGH TOP_K" in query.explain()) == bool(options)
        assert query.collect().rows() == [("a", 4.5), ("b", 2.0)]
    query = pk.scan_csv(data).group_by("k").agg(total=pk.col("n").sum())
    assert "STREAM" not in query.explain()
    assert query.collect().rows() == [("a", 5.5), ("b", 4096.0)]


def test_streaming_checks_final_sum_only():
    import pytest

    data = b"k,n\na,9223372036854775807\n" + b"a,0\n" * 2046 + b"a,1\n"

    def query(source):
        return (
            pk.scan_csv(source, schema={"k": pk.String, "n": pk.Int64})
            .group_by("k")
            .agg(pk.col("n").sum())
            .collect()
        )

    with pytest.raises(OverflowError):
        query(data)
    assert query(data + b"a,-1\n").rows() == [("a", 2**63 - 1)]


def test_non_streaming_expressions():
    source = b"k,n\na,1\na,3\nb,2\n"
    query = pk.scan_csv(source, schema={"k": pk.String, "n": pk.Int64})
    by_key = query.group_by("k").agg(pk.all().sum())
    assert "STREAM" not in by_key.explain()
    assert by_key.collect().rows() == [("a", 4), ("b", 2)]
    above = (
        query.filter(pk.col("n").gt(pk.col("n").mean()))
        .group_by("k")
        .agg(pk.len())
    )
    assert "STREAM" not in above.explain()
    assert above.collect().rows() == [("a", 1)]


def test_typed_preview():
    source = b'id,n\n"a\nb",0\nx,1\ny,0\nz,2\n"unterminated'
    schema = {"id": pk.String, "n": pk.Int64}
    scan = pk.scan_csv(source, schema=schema)
    assert scan.head(1).collect().rows() == [("a\nb", 0)]
    assert scan.head(0).collect().schema == schema
    matches = (
        scan.filter(pk.col("n").gt(0))
        .select("id", double=pk.col("n") * 2)
        .head(2)
    )
    assert "MATCH LIMIT 2" in matches.explain()
    assert matches.collect().rows() == [("x", 2), ("z", 4)]
    assert matches.sort("double", descending=True).collect().rows() == [
        ("z", 4),
        ("x", 2),
    ]
    short = pk.scan_csv(source, schema=schema, n_rows=3)
    assert "ROW LIMIT 3" in short.head(10).explain()
    assert short.filter(pk.col("n").gt(0)).head(2).collect().rows() == [
        ("x", 1)
    ]
    assert short.filter(pk.col("n").gt(0)).head(0).collect().schema == schema


def test_preview_record_count(monkeypatch):
    from piko import _io

    records = []
    original = _io._csv_record

    def counted(*args, **kwargs):
        record = original(*args, **kwargs)
        records.append(record)
        return record

    monkeypatch.setattr(_io, "_csv_record", counted)
    source = b"n,x\n" + b"1,a\n2,b\n" * 5000
    scan = pk.scan_csv(source, schema_overrides={"n": pk.Int64}).select("n")
    assert scan.head(10).collect().height == 10
    assert len(records) == 11  # header and ten data rows
    records.clear()
    assert scan.filter(pk.col("n") == 2).head(2050).collect().height == 2050
    assert len(records) == 4101
    records.clear()
    assert scan.head(0).collect().height == 0
    assert len(records) == 1


def test_preview_boundaries():
    import csv

    import pytest

    source = b"n,x\n2,1\n1,2.5\n"
    partial = pk.scan_csv(source, schema_overrides={"n": pk.Int64})
    assert partial.head(1).collect().schema["x"] == pk.Float64
    assert (
        partial.filter(pk.col("n").gt(0)).head(1).collect().schema["x"]
        == pk.Float64
    )
    assert (
        pk.scan_csv(source).select("x").head(1).collect().schema["x"]
        == pk.Float64
    )
    typed = pk.scan_csv(source, schema={"n": pk.Int64, "x": pk.Float64})
    assert typed.sort("n").head(1).collect().rows() == [(1, 2.5)]
    assert typed.select(pk.col("n").sum()).head(1).collect().rows() == [(3,)]
    assert typed.filter(pk.col("n") > 10).head(1).collect().rows() == []
    for n in (-1, True):
        with pytest.raises(ValueError):
            typed.head(n).collect()
    with pytest.raises(csv.Error):
        pk.scan_csv(b'n\n1\n"bad', schema={"n": pk.Int64}).head(2).collect()


def test_shared_frame_operations():
    from piko import _execution

    frame = pk.DataFrame(
        {"n": [2, None, 1, 3], "keep": [True, True, False, True]}
    )

    def pipeline(source):
        return (
            source.filter("keep")
            .with_columns(double=pk.col("n") * 2)
            .select("n", "double")
            .sort("double", descending=True, nulls_last=True)
            .head(2)
        )

    expected = pipeline(frame)
    assert expected.rows() == [(3, 6), (2, 4)]

    for name in ("filter", "with_columns", "select", "sort", "head"):
        assert getattr(pk.DataFrame, name) is getattr(_execution, name)
    result = pipeline(frame.lazy()).collect()
    assert result.schema == expected.schema
    assert result.rows() == expected.rows()


def test_shared_reductions_across_batches():
    # Combining independently summed batches would lose the final 1.0.
    source = (
        b"team,k,x,flag\na,1,1e16,true\n"
        + b"b,2,,\n" * 2047
        + b"a,1,-1e16,false\na,1,1,\nb,3,4,true\n"
    )
    schema = {
        "team": pk.String,
        "k": pk.Int64,
        "x": pk.Float64,
        "flag": pk.Boolean,
    }

    def aggregate(frame):
        return frame.group_by("team", "k").agg(
            total=pk.col("x").sum(),
            avg=pk.col("x").mean(),
            valid=pk.col("x").count(),
            yes=pk.col("flag").sum(),
            fraction=pk.col("flag").mean(),
            n=pk.len(),
        )

    eager = aggregate(pk.read_csv(source, schema=schema))
    query = aggregate(pk.scan_csv(source, schema=schema))
    assert "STREAM THROUGH AGG" in query.explain()
    streamed = query.collect()
    assert streamed.schema == eager.schema
    assert (
        streamed.rows()
        == eager.rows()
        == [
            ("a", 1, 1.0, 1.0 / 3, 3, 1, 0.5, 3),
            ("b", 2, 0.0, None, 0, 0, None, 2047),
            ("b", 3, 4.0, 4.0, 1, 1, 1.0, 1),
        ]
    )


def test_lazy_sort_prefix():
    rows = range(4100)
    frame = pk.DataFrame(
        {
            "id": rows,
            "score": [None if i % 7 == 0 else i % 13 for i in rows],
            "tie": [None if i % 11 == 0 else i % 3 for i in rows],
        }
    )
    for directions, placements in (
        (False, False),
        (True, True),
        ([True, False], [False, True]),
        ([False, True], [True, False]),
    ):
        options = {
            "descending": directions,
            "nulls_last": placements,
            "maintain_order": True,
        }
        sorted_frame = frame.sort("score", pk.col("tie") * 2, **options)
        plan = frame.lazy().sort("score", pk.col("tie") * 2, **options)
        for k in (0, 1, 37, 4100, 5000):
            query = plan.head(k)
            assert f"TOP_K {k}" in query.explain()
            assert query.collect().equals(sorted_frame.head(k))
        assert plan.collect().equals(sorted_frame)
    # Sorting must consider the entire source, including the last record.
    source = pk.scan_csv(b"n\n1\n3\n2\n9\n", schema={"n": pk.Int64})
    assert source.sort("n", descending=True).head(1).collect().rows() == [(9,)]
    separated = source.sort("n").filter(pk.col("n").gt(1)).head(1)
    assert "TOP_K" not in separated.explain()
    assert separated.collect().rows() == [(2,)]


def test_lazy_sort_prefix_validation():
    import pytest

    frame = pk.DataFrame({"n": [1, 2]})
    for k in (-1, True):
        with pytest.raises(ValueError, match="head"):
            frame.lazy().sort("n").head(k).collect()
    for options, error in [
        ({"descending": [True, False]}, ValueError),
        ({"nulls_last": 1}, TypeError),
        ({"maintain_order": None}, TypeError),
    ]:
        with pytest.raises(error):
            frame.lazy().sort("n", **options).head(0).collect()
    with pytest.raises(ValueError, match="unknown column"):
        frame.lazy().sort("missing").head(0).collect()
    empty = frame.head(0)
    assert empty.lazy().sort("n").head(5).collect().equals(empty)


def test_lazy_sort_prefix_nan_and_ties(monkeypatch):
    values = [float("nan"), None, 0.0, 1.0, -1.0] * 650
    frame = pk.DataFrame({"x": values, "id": range(len(values))})
    expected = frame.sort("x", descending=True, nulls_last=True).head(12)
    taken = []
    take = pk.DataFrame._take

    def track(self, rows):
        taken.append(len(rows))
        return take(self, rows)

    monkeypatch.setattr(pk.DataFrame, "_take", track)
    result = (
        frame.lazy()
        .sort("x", descending=True, nulls_last=True)
        .head(12)
        .collect()
    )
    assert result["id"].to_list() == expected["id"].to_list()
    assert taken == [12]


def test_projection_prunes_unused_inputs():
    schema = {"n": pk.Int64, "x": pk.Int64, "unused": pk.Int64}
    plan = (
        pk.scan_csv(b"n,x,unused\n1,2,bad\n3,4,bad\n", schema=schema)
        .with_columns(
            x=pk.col("n") + 10, old=pk.col("x"), drop=pk.col("unused") + 1
        )
        .filter(pk.col("old").ge(2))
        .with_columns(total=pk.col("x") + pk.col("old"))
        .select("total")
    )
    assert plan.explain().splitlines()[0] == "CSV SCAN n, x"
    assert plan.collect().rows() == [(13,), (17,)]
    assert plan.head(1).collect().rows() == [(13,)]
    frame = pk.DataFrame({"n": [1, 2], "unused": [2**63 - 1, 2]})
    assert frame.lazy().with_columns(drop=pk.col("unused") + 1).select(
        "n"
    ).collect().rows() == [(1,), (2,)]


def test_predicate_pushdown():
    frame = pk.DataFrame({"n": [1, 2, 3], "keep": [False, None, True]})
    query = (
        frame.lazy().with_columns(twice=pk.col("n") * 2).filter(pk.col("keep"))
    )
    assert query.explain(optimized=False).splitlines() == [
        "DATAFRAME",
        "WITH_COLUMNS",
        "FILTER",
    ]
    assert query.explain().splitlines() == [
        "DATAFRAME",
        "FILTER",
        "WITH_COLUMNS",
    ]
    assert query.collect().rows() == [(3, True, 6)]
    assert (
        query.sort("n").head(1).explain(optimized=False).endswith("SORT\nHEAD")
    )
    swapped = (
        frame.lazy()
        .select(ok=pk.col("keep"), next_n=pk.col("n") + 1)
        .filter(ok=True)
    )
    assert swapped.explain().endswith("FILTER\nSELECT")
    assert swapped.collect().rows() == [(True, 4)]
    for expr in (pk.col("n").mean(), pk.col("n").shift(), pk.col("n").sum()):
        q = frame.lazy().with_columns(x=expr).filter(pk.col("keep"))
        assert q.explain().endswith("WITH_COLUMNS\nFILTER")
    updated = (
        frame.lazy()
        .with_columns(keep=pk.col("n").lt(2))
        .filter(pk.col("keep"))
    )
    assert updated.explain().endswith("WITH_COLUMNS\nFILTER")
    assert updated.collect().rows() == [(1, True)]
    masked = frame.lazy().select("n").filter([False, True, False])
    assert masked.collect().rows() == [(2,)]


def test_pushdown_errors_and_empty_inputs():
    import pytest

    frame = pk.DataFrame({"n": [2**63 - 1, 2], "keep": [False, True]})
    query = frame.lazy().with_columns(next_n=pk.col("n") + 1)
    # Row-wise arithmetic only runs for rows that survive the filter.
    assert query.filter(pk.col("keep")).collect().rows() == [(2, True, 3)]
    with pytest.raises(OverflowError):
        query.filter(~pk.col("keep")).collect()
    with pytest.raises(ValueError, match="unknown column"):
        frame.lazy().select("n").filter(pk.col("keep")).collect()
    with pytest.raises(ValueError, match="unknown column"):
        frame.lazy().with_columns(x=pk.col("missing")).filter(
            pk.col("n").lt(0)
        ).collect()
    with pytest.raises(TypeError):
        frame.lazy().with_columns(x=pk.col("n") + "s").filter(
            pk.col("n").lt(0)
        ).collect()
    empty = query.filter(pk.col("n").lt(0)).collect()
    assert empty.schema == {
        "n": pk.Int64,
        "keep": pk.Boolean,
        "next_n": pk.Int64,
    }
    assert empty.height == 0


def test_reuse_plan_without_caching_source_or_results(tmp_path, monkeypatch):
    from piko import _lazy

    path = tmp_path / "sales.csv"
    columns = ["id", "amount"]
    plan = (
        pk.scan_csv(path, schema={"id": pk.Int64, "n": pk.Int64})
        .with_columns(amount=pk.col("n") * 2)
        .filter(pk.col("id").ge(1))
        .select(columns)
        .group_by("id")
        .agg(total=pk.col("amount").sum())
    )
    columns.clear()
    assert "STREAM THROUGH AGG" in plan.explain()

    def no_replanning(*args):
        raise AssertionError("query was planned more than once")

    monkeypatch.setattr(_lazy, "_plan", no_replanning)
    path.write_text("id,n\n0,3\n1,4\n")
    assert plan.collect().rows() == [(1, 8)]
    path.write_text("id,n\n2,11\n")
    assert plan.collect().rows() == [(2, 22)]
    assert plan.explain(optimized=False).startswith("CSV SCAN *")


def test_streaming_top_k():
    # Earlier ties win, but the last record can still change the result.
    source = b"id,score\n" + b"a,4\nb,4\nc,\n" * 1370 + b"z,5\n"
    schema = {"id": pk.String, "score": pk.Int64}
    scan = pk.scan_csv(source, schema=schema)
    ranked = scan.sort("score", descending=True, nulls_last=True).head(4)
    assert "STREAM THROUGH TOP_K" in ranked.explain()
    assert ranked.collect().rows() == [("z", 5), ("a", 4), ("b", 4), ("a", 4)]
    assert ranked.select("id").collect().rows() == [
        ("z",),
        ("a",),
        ("b",),
        ("a",),
    ]
    assert scan.sort("score").head(1).collect().rows() == [("c", None)]
    assert scan.sort("score").head(0).collect().schema == schema
    assert (
        scan.filter(pk.col("score").gt(10)).sort("id").head(2).collect().schema
        == schema
    )
    filtered = scan.filter(pk.col("score").is_not_null()).select("id", "score")
    assert filtered.sort(
        ["id", pk.col("score") * 2], descending=[True, False]
    ).head(2).collect().rows() == [("z", 5), ("b", 4)]
    global_key = scan.sort(pk.col("score").shift()).head(5)
    assert "STREAM" not in global_key.explain()
    assert global_key.collect().equals(
        pk.read_csv(source, schema=schema)
        .sort(pk.col("score").shift())
        .head(5)
    )


def test_streaming_top_k_schema_and_bounds():
    source = b"k,v\n" + b"1,1\n" * 4096 + b"0,1.5\n"
    inferred = (
        pk.scan_csv(source, schema_overrides={"k": pk.Int64}).sort("k").head(1)
    )
    assert inferred.collect().schema["v"] == pk.Float64
    assert inferred.collect().rows() == [(0, 1.5)]
    schema = {"k": pk.Int64, "v": pk.Float64}
    for size in (0, 1, 2048, 4096, 4097):
        scan = pk.scan_csv(source, schema=schema, n_rows=size)
        result = scan.sort("k").head(2048).collect()
        assert result.equals(
            pk.read_csv(source, schema=schema, n_rows=size)
            .sort("k")
            .head(2048)
        )


def test_streaming_endpoints_and_extrema():
    schema = {"g": pk.String, "x": pk.Float64, "s": pk.String}
    source = (
        b"g,x,s\na,,z\nb,NaN,x\nc,,\n"
        + b"d,1,b\n" * 2045
        + b"a,4,a\nb,7,a\nc,,\n"
        + b"d,1,c\n" * 2045
        + b"a,,p\nb,NaN,\nc,,\nd,-3,d\n"
    )

    def query(frame):
        x = pk.col("x")
        return frame.group_by("g", maintain_order=True).agg(
            lo=x.min(),
            hi=x.max(),
            start=x.first(),
            end=x.last(),
            present_start=x.first(ignore_nulls=True),
            present_end=x.last(ignore_nulls=True),
            min_s=pk.col("s").min(),
            max_s=pk.col("s").max(),
            first_s=pk.col("s").first(),
            last_s=pk.col("s").last(ignore_nulls=True),
        )

    plan = query(pk.scan_csv(source, schema=schema))
    assert "STREAM THROUGH AGG" in plan.explain()
    eager = query(pk.read_csv(source, schema=schema))
    result = plan.collect()
    assert result.equals(eager)
    assert result.rows()[0] == (
        "a",
        4.0,
        4.0,
        None,
        None,
        4.0,
        4.0,
        "a",
        "z",
        "z",
        "p",
    )
    assert result.rows()[1][1:3] == (7.0, 7.0)
    assert result.rows()[2] == (
        "c",
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )
    assert result.rows()[3][1:3] == (-3.0, 1.0)
    assert (
        query(pk.scan_csv(source, schema=schema, n_rows=0)).collect().schema
        == eager.schema
    )


def test_lazy_join_schema():
    source = pk.scan_csv(
        b"id,n\n1,2\n2,3\n", schema={"id": pk.Int64, "n": pk.Int64}
    )
    lookup = pk.DataFrame({"id": [1, 3], "note": ["a", "b"]}).lazy()
    query = source.join(
        lookup, on="id", how="left", maintain_order="left"
    ).select("id", "note")
    assert "LEFT JOIN" in query.explain()
    assert query.collect_schema() == {"id": pk.Int64, "note": pk.String}
    assert query.collect().rows() == [(1, "a"), (2, None)]
    assert source.join(lookup, on="id", how="semi").collect().rows() == [
        (1, 2)
    ]
    assert source.join(lookup, on="id", how="anti").collect().rows() == [
        (2, 3)
    ]
    partial = pk.scan_csv(
        b"i,n\n1,2\n3,4.5\n", schema_overrides={"i": pk.Int64}
    )
    assert partial.collect_schema() == {"i": pk.Int64, "n": pk.Float64}
    assert partial.select("n").head(1).collect_schema() == {"n": pk.Float64}


def test_join_reads_both_inputs_at_collection(tmp_path):
    import pytest

    left, right = tmp_path / "a.csv", tmp_path / "b.csv"
    a = pk.scan_csv(left, schema={"id": pk.Int64})
    b = pk.scan_csv(right, schema={"id": pk.Int64, "value": pk.Int64})
    plan = a.join(b, on="id", validate="1:1")
    assert plan.explain().count("CSV SCAN") == 2
    left.write_text("id\n1\n")
    right.write_text("id,value\n1,2\n")
    assert plan.collect().rows() == [(1, 2)]
    right.write_text("id,value\n1,3\n")
    assert plan.collect().rows() == [(1, 3)]
    right.write_text("id,value\n1,4\n1,5\n")
    assert plan.collect_schema() == {"id": pk.Int64, "value": pk.Int64}
    with pytest.raises(ValueError, match="duplicate right"):
        plan.collect()
    with pytest.raises(TypeError, match="LazyFrame"):
        a.join(b.collect(), on="id")
    with pytest.raises(ValueError, match="unknown column"):
        a.join(b, on="missing").collect_schema()


def test_collect_schema_avoids_data_evaluation(monkeypatch):
    from piko import _io

    frame = pk.DataFrame({"n": [2**63 - 1, 4]})
    assert frame.lazy().with_columns(x=pk.col("n") + 1).collect_schema() == {
        "n": pk.Int64,
        "x": pk.Int64,
    }
    for mask in ([True, False], pk.Series("b", [True, False])):
        assert frame.lazy().filter(mask).collect_schema() == frame.schema
    assert frame.lazy().select(
        pk.Series("b", [1, 2]), "n"
    ).collect_schema() == {"b": pk.Int64, "n": pk.Int64}
    assert (
        frame.lazy().select(pk.col("n").sum()).collect_schema() == frame.schema
    )
    original = _io._csv_record
    calls = []

    def record(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(_io, "_csv_record", record)
    plan = pk.scan_csv(
        b"n,unused\nnot_an_int,1\n", schema_overrides={"n": pk.Int64}
    ).select("n")
    schema = plan.collect_schema()
    assert len(calls) == 1
    assert schema == {"n": pk.Int64}
    schema.clear()
    assert plan.collect_schema() == {"n": pk.Int64}


def test_in_memory_lazy_construction():
    q = pk.LazyFrame({"id": [1, 2], "x": [2, None]})
    assert q.filter(pk.col("x").is_not_null()).collect().rows() == [(1, 2)]
    assert q.collect().height == 2


def test_narrow_selection_before_filter(monkeypatch):
    frame = pk.DataFrame({"n": [1, 2], "ok": [True, False], "unused": [1, 2]})
    original = pk.DataFrame._take
    seen = []

    def take(frame, rows):
        seen.append(frame.columns)
        return original(frame, rows)

    monkeypatch.setattr(pk.DataFrame, "_take", take)
    plan = (
        frame.lazy()
        .select(x=pk.col("n") + 1, keep=pk.col("ok"))
        .filter("keep")
    )
    assert plan.collect_schema() == {"x": pk.Int64, "keep": pk.Boolean}
    assert plan.collect().rows() == [(2, True)]
    assert seen[-1] == ["n", "ok"]
    assert frame.lazy().filter("ok").select("n").collect().rows() == [(1,)]
    assert seen[-1] == ["n", "ok"]


def test_lazy_list_options_are_snapshotted():
    keys = ["id"]
    descending = [True]
    left = pk.LazyFrame({"id": [1, 2]})
    plan = left.join(left, on=keys).sort(keys, descending=descending)
    keys.clear()
    descending.clear()
    assert plan.collect().rows() == [(2,), (1,)]


def test_streaming_with_columns():
    schema = {"k": pk.String, "n": pk.Int64}
    data = b"k,n\na,1\nb,2\n" + b"a,0\n" * 2047 + b"b,4\n"
    q = pk.scan_csv(data, schema=schema).with_columns(x=pk.col("n") + 1)
    assert q.head(1).collect().rows() == [("a", 1, 2)]
    grouped = q.group_by("k", maintain_order=True).agg(total=pk.col("x").sum())
    assert "STREAM THROUGH AGG" in grouped.explain()
    assert grouped.collect().rows() == [("a", 2049), ("b", 8)]
    ranked = q.sort("x", descending=True).head(2)
    assert "STREAM THROUGH TOP_K" in ranked.explain()
    assert ranked.collect().rows() == [("b", 4, 5), ("b", 2, 3)]
    global_value = q.with_columns(total=pk.col("x").sum()).head(1)
    assert "ROW LIMIT" not in global_value.explain()
    assert global_value.collect().rows() == [("a", 1, 2, 2057)]


def test_group_filtered_indices(monkeypatch):
    schema = {"k": pk.Float64, "s": pk.String, "n": pk.Int64, "ok": pk.Boolean}
    data = (
        b"k,s,n,ok\n"
        + b"1,A,100,false\n1,B,7,true\n,XX,,true\nNaN,Y,4,true\n" * 512
        + b"NaN,Y,-5,true\n1,B,11,true\n"
    )

    def grouped(source):
        return (
            source.filter(ok=True)
            .select("k", "s", "n")
            .group_by(["k", "s"], maintain_order=True)
            .agg(
                total=pk.col("n").sum(),
                first=pk.col("n").first(),
                last=pk.col("n").last(),
                count=pk.len(),
            )
        )

    expected = grouped(pk.read_csv(data, schema=schema))
    query = grouped(pk.scan_csv(data, schema=schema))
    assert "STREAM THROUGH AGG" in query.explain()

    def no_gather(*args):
        raise AssertionError("gathered a full filtered batch")

    monkeypatch.setattr(pk.DataFrame, "_take", no_gather)
    assert query.collect().equals(expected)


def test_schema_materialized_arguments():
    q = pk.LazyFrame({"a": [1, 2], "b": [1, 1]})
    mask = pk.Series("mask", [True, False])
    values = pk.Series("values", [1, 2])
    key = pk.col("a") + values
    for plan in (
        q.filter([mask, pk.col("a").gt(0)]),
        q.filter(pk.lit(mask)),
        q.filter(pk.col("a").eq(values)),
        q.sort(pk.lit(mask)),
        q.sort(pk.lit(mask)).head(1),
        q.group_by(pk.lit(mask)).agg(pk.len()),
        q.join(q, on=key),
    ):
        assert plan.collect_schema() == plan.collect().schema


def test_lazy_rank_and_limit():
    source = b"id,score\n" + b"a,4\nb,4\nc,\n" * 1400 + b"x,1\nz,10\n"
    schema = {"id": pk.String, "score": pk.Int64}
    scan = pk.scan_csv(source, schema=schema)
    assert "ROW LIMIT 5" in scan.limit().explain()
    assert scan.limit().collect().equals(scan.head().collect())
    for method in ("top_k", "bottom_k"):
        query = getattr(scan, method)(3, by="score")
        assert "STREAM THROUGH " + method.upper() in query.explain()
        assert query.collect_schema() == schema
        winner = ("z", 10) if method == "top_k" else ("x", 1)
        assert query.collect().rows() == [winner, ("a", 4), ("b", 4)]
        assert getattr(scan, method)(0, by="score").collect().height == 0
        nonlocal_key = getattr(scan, method)(2, by=pk.col("score").shift())
        assert "STREAM" not in nonlocal_key.explain()
        assert nonlocal_key.collect().equals(
            getattr(pk.read_csv(source, schema=schema), method)(
                2, by=pk.col("score").shift()
            )
        )


def test_full_matches_share_columns():
    frame = pk.DataFrame({"n": [1, 2, 3]})
    for result in (
        frame.lazy().collect(),
        frame.filter(pk.col("n").gt(0)),
        frame.filter([True, True, True]),
        frame.lazy().filter(True).head(3).collect(),
        frame.head(10),
    ):
        assert result is not frame
        assert result._columns["n"] is frame._columns["n"]
        result.schema.clear()
        result.columns.clear()
    assert frame.schema == {"n": pk.Int64}
    assert frame.columns == ["n"]
    assert frame.filter([False]).height == 0


def test_ordered_csv_parts():
    types = {"g": pk.String, "n": pk.Int64}
    sources = [b"g,n\na,1\nb,2", b"g,n\n", b"g,n\na,3\nb,2\nc,4\n"]
    scan = pk.scan_csv(sources, schema=types)
    prefix = pk.scan_csv(sources, schema=types, n_rows=3)
    sources.clear()
    assert scan.collect_schema() == types
    assert prefix.collect().rows() == [("a", 1), ("b", 2), ("a", 3)]
    assert scan.filter(pk.col("n").ge(2)).limit(2).collect().rows() == [
        ("b", 2),
        ("a", 3),
    ]
    assert scan.top_k(3, by="n").collect().rows() == [
        ("c", 4),
        ("a", 3),
        ("b", 2),
    ]
    grouped = scan.group_by("g").agg(
        first=pk.col("n").first(),
        last=pk.col("n").last(),
        total=pk.col("n").sum(),
    )
    assert grouped.collect().rows() == [
        ("a", 1, 3, 4),
        ("b", 2, 2, 4),
        ("c", 4, 4, 4),
    ]
    raw = pk.scan_csv([b"a,1", b"b,2.5"], has_header=False)
    assert raw.collect().rows() == [("a", 1.0), ("b", 2.5)]
    assert raw.collect_schema() == {
        "column_1": pk.String,
        "column_2": pk.Float64,
    }


def test_csv_partition_boundaries(tmp_path):
    import csv
    from io import BytesIO

    import pytest

    first, last = tmp_path / "a.csv", tmp_path / "b.csv"
    first.write_bytes(b'k,n\r\n"one\ntwo",2')
    q = pk.scan_csv([first, last], schema={"k": pk.String, "n": pk.Int64})
    assert q.head(1).collect().rows() == [("one\ntwo", 2)]
    with pytest.raises(FileNotFoundError):
        q.collect()
    last.write_bytes(b"\xef\xbb\xbfk,n\nz,4")
    assert q.collect().rows() == [("one\ntwo", 2), ("z", 4)]
    last.write_bytes(b"n,k\n3,z")
    with pytest.raises(ValueError, match="headers"):
        q.collect()
    with pytest.raises(csv.Error):
        pk.scan_csv([b'k\n"abc', b'k\ndef"\n']).collect()
    with pytest.raises(ValueError):
        pk.scan_csv([]).collect()
    with pytest.raises(TypeError):
        pk.scan_csv([BytesIO(b"n\n1")])


def test_partition_handles_close_at_limits_and_errors(tmp_path, monkeypatch):
    from pathlib import Path

    import pytest

    paths = [tmp_path / "a.csv", tmp_path / "b.csv"]
    paths[0].write_bytes(b"n\n1\nNA\n")
    paths[1].write_bytes(b"n\n2\nbad\n")
    handles = []
    original = Path.open

    def track(path, *args, **kwargs):
        assert all(handle.closed for handle in handles)
        handle = original(path, *args, **kwargs)
        handles.append(handle)
        return handle

    monkeypatch.setattr(Path, "open", track)
    markers = ["NA"]
    scan = pk.scan_csv(paths, schema={"n": pk.Int64}, null_values=markers)
    markers.clear()
    assert scan.limit(2).collect().rows() == [(1,), (None,)]
    assert len(handles) == 1 and handles[0].closed
    assert scan.filter(pk.col("n").gt(1)).limit(1).collect().rows() == [(2,)]
    assert len(handles) == 3 and handles[-1].closed
    with pytest.raises(ValueError):
        scan.collect()
    assert len(handles) == 5 and handles[-1].closed


def test_filter_only_columns_leave_the_projection():
    frame = pk.DataFrame({"n": [2, 4], "ok": [False, True], "unused": [0, 0]})
    query = (
        frame.lazy()
        .with_columns(double=pk.col("n") * 2)
        .filter(pk.col("ok"))
        .select("n", "double")
    )
    assert query.explain().splitlines() == [
        "DATAFRAME n, ok",
        "FILTER",
        "SELECT",
    ]
    assert query.collect().rows() == [(4, 8)]


def test_integer_extrema_resume_after_null_batches():
    schema = {"key": pk.String, "n": pk.Int64}
    data = (
        b"key,n\n"
        + b"a,0\nb,\nc,\n" * 683
        + b"a,\nb,-2\nc,\n" * 1400
        + b"a,8\nb,-4\nc,\n"
    )
    q = (
        pk.scan_csv(data, schema=schema)
        .group_by("key", maintain_order=True)
        .agg(lo=pk.col("n").min(), hi=pk.col("n").max())
    )
    assert q.collect().rows() == [
        ("a", 0, 8),
        ("b", -4, -2),
        ("c", None, None),
    ]


def test_join_projection():
    left = pk.scan_csv(
        b"id,n,x,unused\n1,2,bad,bad\n2,3,bad,bad\n",
        schema={name: pk.Int64 for name in ("id", "n", "x", "unused")},
    )
    right = pk.scan_csv(
        b"key,x,flag,extra\n1,7,1,bad\n2,9,0,bad\n",
        schema={name: pk.Int64 for name in ("key", "x", "flag", "extra")},
    )
    joined = left.join(
        right,
        left_on="id",
        right_on="key",
        how="left",
        suffix="_r",
        validate="m:1",
    )
    q = joined.filter(pk.col("flag").eq(1)).select(
        total=pk.col("n") + pk.col("x_r")
    )
    plan = q.explain()
    assert "CSV SCAN id, n\n" in plan and "CSV SCAN key, x, flag\n" in plan
    assert q.explain(optimized=False).count("CSV SCAN *") == 2
    assert q.collect_schema() == {"total": pk.Int64}
    assert q.collect().rows() == [(9,)]
    assert joined.select("x_r").collect().rows() == [(7,), (9,)]
    assert left.explain() == right.explain() == "CSV SCAN *"
    for how in ("semi", "anti"):
        q = left.join(right, left_on="id", right_on="key", how=how).select("n")
        assert "CSV SCAN key\n" in q.explain()
        assert q.collect().rows() == ([(2,), (3,)] if how == "semi" else [])


def test_join_pushdown_preserves_validation():
    import pytest

    left = pk.LazyFrame({"id": [1], "x": [2], "x_right": [3]})
    right = pk.LazyFrame({"id": [1, 1], "x": [1, 2]})
    with pytest.raises(ValueError, match="duplicate join output"):
        left.join(right, on="id").select("id").collect()
    q = left.join(right, on="id", suffix="_new", validate="m:1").select("id")
    assert q.collect_schema() == {"id": pk.Int64}
    with pytest.raises(ValueError, match="duplicate right"):
        q.collect()
    with pytest.raises(TypeError, match="types"):
        left.join(pk.LazyFrame({"id": ["1"]}), on="id").select("x").collect()
    with pytest.raises(ValueError, match="unknown column"):
        left.join(right, on="id", suffix="_new").select("missing").collect()


def test_join_projection_fallbacks():
    a = pk.scan_csv(b"id,x\n1,2\n")
    b = pk.scan_csv(b"id,x\n1,3\n", schema_overrides={"id": pk.Int64})
    q = a.join(b, on="id").select("x_right")
    assert q.explain().count("CSV SCAN *") == 2
    assert q.collect().rows() == [(3,)]
    left = pk.LazyFrame({"id": [1], "v": [2]})
    right = pk.LazyFrame({"id": [2], "v": [4]})
    assert left.join(right, left_on=pk.col("id") + 1, right_on="id").select(
        "v_right"
    ).collect().rows() == [(4,)]
    assert left.join(right, how="cross").select("v").collect().rows() == [(2,)]


def test_window_projected_inputs():
    schema = {"g": pk.String, "v": pk.Int64, "t": pk.Int64, "skip": pk.Int64}
    data = b"g,v,t,skip\na,1,2,bad\n" + b"b,0,3,bad\n" * 2048 + b"a,5,1,bad\n"
    q = (
        pk.scan_csv(data, schema=schema)
        .select(
            previous=pk.col("v").shift().over("g", order_by="t"),
            total=pk.col("v").sum().over("g"),
        )
        .head(1)
    )
    assert "skip" not in q.explain()
    assert "LIMIT" not in q.explain()
    assert q.collect_schema() == {"previous": pk.Int64, "total": pk.Int64}
    assert q.collect().rows() == [(5, 6)]


def test_membership_join_reads_only_right_keys():
    left = pk.LazyFrame({"id": [1, 2], "x": ["a", "b"]})
    right = pk.scan_csv(
        b"id,v\n2,bad\n", schema={"id": pk.Int64, "v": pk.Int64}
    )
    assert left.join(right, on="id", how="semi").collect().rows() == [(2, "b")]
    assert left.join(right, on="id", how="anti").collect().rows() == [(1, "a")]


def test_join_projection_from_headers():
    left = pk.scan_csv(
        [
            b"id,x,keep,skip\n1,2,true,bad\n",
            b"id,x,keep,skip\n2,4,false,bad\n",
        ],
        schema_overrides={"id": pk.Int64, "skip": pk.Int64},
    ).filter("keep")
    right = pk.scan_csv(
        b"key,x,skip\n1,7,bad\n2,9,bad\n", schema_overrides={"skip": pk.Int64}
    )
    q = left.join(right, left_on="id", right_on="key", validate="1:1").select(
        "x_right"
    )
    assert "PROJECT AT COLLECTION USING CSV HEADERS" in q.explain()
    assert "PROJECT AT COLLECTION" not in q.explain(optimized=False)
    assert q.collect_schema() == {"x_right": pk.Int64}
    assert q.collect().rows() == [(7,)]
    lookup = pk.LazyFrame({"id": [1, 2]})
    assert lookup.join(
        right, left_on="id", right_on="key", how="semi"
    ).collect().rows() == [(1,), (2,)]
    assert left.join(lookup, on="id", how="left").select(
        "x"
    ).collect().rows() == [(2,)]


def test_join_headers_rechecked_at_collection(tmp_path):
    import pytest

    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    left = pk.scan_csv(a, schema_overrides={"id": pk.Int64})
    right = pk.scan_csv(b)
    q = left.join(right, on="id", suffix="_r", validate="m:1").select("x_r")
    assert "CSV HEADERS" in q.explain()
    a.write_text("id,x\n1,2\n")
    b.write_text("id,x\n1,9\n")
    assert q.collect().rows() == [(9,)]
    a.write_text("id,x_r\n1,text\n")
    assert q.collect_schema() == {"x_r": pk.String}
    assert q.collect().rows() == [("text",)]
    b.write_text("id,x\n1,9\n1,8\n")
    with pytest.raises(ValueError, match="duplicate right"):
        q.collect()
    b.write_text("id,x\nwrong,9\n")
    with pytest.raises(TypeError, match="types"):
        q.collect_schema()
    a.write_text("id,x,x_r\n1,2,3\n")
    b.write_text("id,x\n1,9\n")
    with pytest.raises(ValueError, match="duplicate join output"):
        left.join(right, on="id", suffix="_r").select("id").collect()


def test_join_header_projection_skips_inference(monkeypatch):
    from piko import _io

    original = _io._infer_csv_column

    def infer(values, schema_only):
        assert "unused" not in values
        return original(values, schema_only)

    monkeypatch.setattr(_io, "_infer_csv_column", infer)
    a = pk.scan_csv(b"id,v,skip\n1,3,unused\n")
    b = pk.scan_csv(b"id,n,skip\n1,2,unused\n")
    q = a.join(b, on="id").select(total=pk.col("v") + pk.col("n"))
    assert q.collect_schema() == {"total": pk.Int64}
    assert q.collect().rows() == [(5,)]
    headerless = pk.scan_csv(b"1,2\n", has_header=False)
    q = headerless.join(headerless, on="column_1").select("column_2_right")
    assert "CSV HEADERS" not in q.explain()
    assert q.collect().rows() == [(2,)]


def test_streaming_shift_boundaries():
    schema = {"g": pk.String, "v": pk.Int64}
    data = b"g,v\n" + b"a,1\nb,2\na,\n" * 1400 + b"c,8\n"
    scan = pk.scan_csv(data, schema=schema)
    eager = pk.read_csv(data, schema=schema)
    for lag, lead in ((1, 2), (0, 0), (2050, 3), (2, 5000)):
        exprs = {
            "before": pk.col("v").shift(lag, fill_value=-1),
            "after": pk.col("v").shift(-lead, fill_value=0),
        }
        q = scan.select("g", **exprs)
        expected = eager.select("g", **exprs)
        assert "STREAM THROUGH SELECT" in q.explain()
        assert q.collect_schema() == expected.schema
        assert q.collect().rows() == expected.rows()
        assert (
            q.sort("after").head(3).collect().rows()
            == expected.sort("after").head(3).rows()
        )
    q = (
        scan.filter(pk.col("g").ne("b"))
        .with_columns(prev=pk.col("v").shift(), after=pk.col("v").shift(-1))
        .filter(pk.col("after").is_not_null())
        .group_by("g", maintain_order=True)
        .agg(pk.col("prev").sum(), pk.col("after").sum())
    )
    assert "STREAM THROUGH AGG" in q.explain()
    assert q.collect().rows() == q.collect().rows() == [("a", 1400, 1407)]
    empty = scan.filter(pk.col("g") == "z").select(prev=pk.col("v").shift(-2))
    assert empty.collect().schema == {"prev": pk.Int64}
    assert empty.collect().rows() == []


def test_streaming_shift_preview():
    schema = {"v": pk.Int64}
    scan = pk.scan_csv(b"v\n1\n2\n3\nbad\n", schema=schema)
    q = scan.select(prev=pk.col("v").shift(), after=pk.col("v").shift(-1))
    assert "ROW LIMIT 3" in q.head(2).explain()
    assert q.head(2).collect().rows() == [(None, 2), (1, 3)]
    assert q.head(0).collect().rows() == []
    limited = pk.scan_csv(b"v\n1\n2\n3\n", schema=schema, n_rows=2)
    assert limited.select(pk.col("v").shift(-1)).head(2).collect().rows() == [
        (2,),
        (None,),
    ]
    inferred = pk.scan_csv(b"v\n1\n2\n3\n").select(pk.col("v").shift())
    assert "STREAM" not in inferred.explain()
    assert inferred.collect().rows() == [(None,), (1,), (2,)]
    nested = limited.select(pk.col("v").shift().shift())
    assert "STREAM" not in nested.explain()
    assert nested.collect().rows() == [(None,), (None,)]


def test_streaming_grouped_shift():
    schema = {"g": pk.String, "v": pk.Int64, "skip": pk.Int64}
    data = [
        b"g,v,skip\na,1,bad\n,4,bad\n" + b"b,3,bad\n" * 4096,
        b"g,v,skip\na,2,bad\n,5,bad\na,,bad\na,8,bad\n",
    ]
    q = pk.scan_csv(data, schema=schema).select(
        "g",
        "v",
        prev=pk.col("v").shift().over("g"),
        two=pk.col("v").shift(2, fill_value=-0.5).over("g"),
        same=pk.col("v").shift(0).over("g"),
    )
    assert "STREAM THROUGH SELECT" in q.explain()
    assert "skip" not in q.explain()
    assert q.collect_schema()["two"] == pk.Float64
    expected = [
        ("a", 2, 1, -0.5, 2),
        (None, 5, 4, -0.5, 5),
        ("a", None, 2, 1.0, None),
        ("a", 8, None, 2.0, 8),
    ]
    assert q.collect().tail(4).rows() == expected
    assert q.collect().head(2).rows() == [
        ("a", 1, None, -0.5, 1),
        (None, 4, None, -0.5, 4),
    ]
    totals = q.group_by("g", maintain_order=True).agg(pk.col("prev").sum())
    assert "STREAM THROUGH AGG" in totals.explain()
    assert totals.collect().rows() == [("a", 3), (None, 4), ("b", 4095 * 3)]
    ranked = q.sort("v", descending=True, nulls_last=True).head(2)
    assert "STREAM THROUGH TOP_K" in ranked.explain()
    assert ranked.collect().rows() == [expected[3], expected[1]]


def test_grouped_shift_order_and_fallbacks():
    schema = {"g": pk.String, "n": pk.Int64}
    data = b"g,n\na,1\nb,2\na,3\na,4\n"
    scan = pk.scan_csv(data, schema=schema)
    lag = pk.col("n").shift().over("g")
    q = scan.filter(pk.col("n").gt(1)).with_columns(prev=lag)
    assert "STREAM THROUGH WITH_COLUMNS" in q.explain()
    assert q.collect().rows() == [("b", 2, None), ("a", 3, None), ("a", 4, 3)]
    empty = scan.filter(pk.col("n").gt(10)).select(prev=lag)
    assert empty.collect().schema == {"prev": pk.Int64}
    assert empty.collect().rows() == []
    preview = (
        pk.scan_csv(data + b"b,bad\n", schema=schema).select(prev=lag).head(3)
    )
    assert "ROW LIMIT 3" in preview.explain()
    assert preview.collect().rows() == [(None,), (None,), (1,)]
    for expr in (
        pk.col("n").shift(-1).over("g"),
        pk.col("n").shift().over("g", order_by="n", descending=True),
        pk.col("n").shift().over("g", mapping_strategy="join"),
        pk.col("n").shift().over("g", mapping_strategy="explode"),
        pk.col("n").shift().over(pk.col("n").gt(2)),
    ):
        q = scan.select(v=expr).head(2)
        assert "STREAM" not in q.explain() and "LIMIT" not in q.explain()
        assert (
            q.collect().rows()
            == pk.read_csv(data, schema=schema).select(v=expr).head(2).rows()
        )


def test_grouped_shift_nan_and_independent_partitions():
    data = (
        b"g,k,v\nNaN,a,1\n-0.0,b,2\n"
        + b"5.5,c,3\n" * 2048
        + b"NaN,b,4\n0.0,a,5\n"
    )
    q = pk.scan_csv(
        data, schema={"g": pk.Float64, "k": pk.String, "v": pk.Int64}
    ).select(
        "v",
        numeric=pk.col("v").shift().over("g"),
        string=pk.col("v").shift().over("k"),
    )
    assert "STREAM THROUGH SELECT" in q.explain()
    assert q.collect().tail(2).rows() == [(4, 1, 2), (5, 2, 1)]
