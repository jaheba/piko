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
                    frame.filter(pk.col("n") > threshold)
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
        assert "STREAM" not in query.explain()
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
        query.filter(pk.col("n") > pk.col("n").mean())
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
