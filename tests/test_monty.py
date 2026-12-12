from pathlib import Path

import pytest

from tests import test_aggregations, test_batch_operations, test_record_joins

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def monty():
    runtime = pytest.importorskip("pydantic_monty")
    with (
        runtime.MountDir(
            host_path=ROOT / "piko/src", virtual_path="/data", mode="read-only"
        ) as source,
        runtime.MountDir(
            host_path=ROOT / "tests",
            virtual_path="/data/tests",
            mode="read-only",
        ) as tests,
        runtime.MountDir(
            host_path=ROOT / "examples",
            virtual_path="/data/examples",
            mode="read-only",
        ) as examples,
        runtime.Monty() as pool,
    ):
        yield pool, [source, tests, examples]


@pytest.fixture(scope="module")
def parquet_mount():
    runtime = pytest.importorskip("pydantic_monty")
    with runtime.MountDir(
        host_path=ROOT / "piko-parquet/src/piko/parquet",
        virtual_path="/data/piko/parquet",
        mode="read-only",
    ) as parquet:
        yield parquet


def test_core_without_np(monty):
    pool, mounts = monty
    with pool.checkout() as session:
        session.feed_run(
            "import piko as pk\n"
            "from tests._assertions import error_message\n"
            "frame = pk.DataFrame({'n': [1, 2]})\n"
            "assert 'piko-np' in error_message(ImportError, frame.to_numpy)",
            mount=mounts,
        )


def test_optional_parquet_mount(monty, parquet_mount, tmp_path):
    runtime = pytest.importorskip("pydantic_monty")
    pool, mounts = monty
    with pool.checkout() as session:
        session.feed_run(
            "import piko as pk\n"
            "from tests._assertions import error_message\n"
            "assert 'piko-parquet' in error_message(ImportError, lambda: pk.read_parquet(b''))",
            mount=mounts,
        )

    with (
        runtime.MountDir(
            host_path=tmp_path, virtual_path="/exports", mode="overlay"
        ) as exports,
        pool.checkout() as session,
    ):
        session.feed_run(
            "import piko as pk\n"
            "frame = pk.DataFrame({'a': ['東京', None, 'Île']})\n"
            "import piko.parquet as pq\n"
            "assert pq.scan_parquet(pq.write_parquet(frame)).collect().rows() == frame.rows()\n"
            "frame.write_parquet('/exports/a.parquet', compression='snappy')\n"
            "assert pk.read_parquet('/exports/a.parquet').rows() == frame.rows()\n"
            "arrow = pk.read_parquet('/data/tests/compat/pyarrow_v2.parquet')\n"
            "types = pk.read_parquet('/data/tests/compat/pyarrow_types.parquet',int96_as_ns=True)\n"
            "assert types['ts'].to_list()==[-1,None,1] and len(types['m'].to_list()[0])==2\n"
            "encoded = pk.read_parquet('/data/tests/compat/pyarrow_encodings.parquet')\n"
            "assert encoded['a'].to_list()[1]==1-2**63 and encoded['c'].to_list()[2]=='哈哈2'\n"
            "assert arrow.rows()[1:3] == [(2, None, None), (3, True, 'A')]",
            mount=[*mounts, parquet_mount, exports],
        )


def test_mounted_writers_round_trip_unicode(monty, tmp_path):
    runtime = pytest.importorskip("pydantic_monty")
    pool, mounts = monty
    with (
        runtime.MountDir(
            host_path=tmp_path, virtual_path="/exports", mode="overlay"
        ) as exports,
        pool.checkout() as session,
    ):
        session.feed_run(
            "import piko as pk\n"
            "from pathlib import Path\n"
            'frame = pk.DataFrame({"team": ["Île", "東京"], "n": [2, None]})\n'
            'for fmt in ("csv", "json", "ndjson"):\n'
            '    path = Path("/exports/teams." + fmt)\n'
            '    assert getattr(frame, "write_" + fmt)(path) is None\n'
            '    assert getattr(pk, "read_" + fmt)(path).rows() == frame.rows()',
            mount=[*mounts, exports],
        )


def test_compound_distinct_count_fits_memory_limit(monty):
    pool, mounts = monty
    # The input is large but the hash set only needs seventeen keys.
    with pool.checkout(limits={"max_memory": 22_000_000}) as session:
        session.feed_run(
            "import piko as pk\n"
            "values = [i % 17 for i in range(120_000)]\n"
            'frame = pk.DataFrame({"a": values, "b": values})\n'
            'assert frame.n_unique(["a", "b"]) == 17\n'
            'assert frame.unique(["a", "b"], keep="last").height == 17',
            mount=mounts,
        )


def test_column_arithmetic_fits_notebook_memory_limit(monty):
    pool, mounts = monty
    with pool.checkout(limits={"max_memory": 32_000_000}) as session:
        session.feed_run(
            "import piko as pk\n"
            "n = 200_000\n"
            'f = pk.DataFrame({"a": range(n), "b": range(n)})\n'
            'assert f.select(pk.col("a") + pk.col("b")).tail(1).rows() == [(399998,)]\n'
            "assert (f + 1).tail(1).rows() == [(n, n)]",
            mount=mounts,
        )


def test_sparse_comparison_filters_fit_memory_limit(monty):
    pool, mounts = monty
    with pool.checkout(limits={"max_memory": 22_000_000}) as session:
        session.feed_run(
            "import piko as pk\n"
            "n = 120_000\n"
            'f = pk.DataFrame({"a": range(n), "b": range(n)})\n'
            'assert f.filter(pk.col("a").gt(pk.col("b"))).height == 0\n'
            'assert f.filter(pk.col("a").gt(n)).height == 0',
            mount=mounts,
        )


def test_sorted_group_window_fits_notebook_memory_limit(monty):
    pool, mounts = monty
    with pool.checkout(limits={"max_memory": 32_000_000}) as session:
        session.feed_run(
            "import piko as pk\n"
            "n = 100_000\n"
            'f = pk.DataFrame({"g": [i % 19 for i in range(n)], "id": range(n), '
            '"a": range(n), "b": range(n)})\n'
            'result = f.sort("g").select("id", prev=pk.col("a").shift().over("g"))\n'
            "assert result.height == n and result.head(2).rows() == [(0, None), (19, 0)]",
            mount=mounts,
        )


@pytest.mark.parametrize("indexed", [True, False])
def test_predicate_join_fits_memory_limit(monty, indexed):
    pool, mounts = monty
    n = 800 if indexed else 400
    predicate = (
        'pk.col("x").is_between("lo", "hi", closed="left")'
        if indexed
        else 'pk.col("x").eq(pk.col("hi") - 1)'
    )
    with pool.checkout(
        limits={"max_memory": 16_000_000, "max_feed_duration_secs": 10}
    ) as session:
        session.feed_run(
            "import piko as pk\n"
            f"n = {n}\n"
            'points = pk.DataFrame({"x": list(range(n))})\n'
            'bands = pk.DataFrame({"lo": list(range(n)), "hi": list(range(1, n + 1))})\n'
            f"assert points.join_where(bands, {predicate}).height == n",
            mount=mounts,
        )


@pytest.mark.parametrize(
    ("module", "name"),
    [
        pytest.param(module.__name__, name, id=name)
        for module in (
            test_aggregations,
            test_batch_operations,
            test_record_joins,
        )
        for name, check in vars(module).items()
        if name.startswith("test_") and callable(check)
    ],
)
def test_piko_in_monty(monty, parquet_mount, module, name):
    pool, mounts = monty
    if name.startswith("test_parquet_"):
        mounts = [*mounts, parquet_mount]
    with pool.checkout() as session:
        # Monty imports the same test function that pytest collects on CPython.
        session.feed_run(
            f"import piko as pk\nfrom {module} import {name}\n{name}(pk)",
            mount=mounts,
        )


@pytest.mark.parametrize(
    "name",
    [
        "test_streaming_totals",
        "test_stream_empty_and_exact_batch",
        "test_inference_and_global_operations",
        "test_non_streaming_expressions",
        "test_typed_preview",
        "test_shared_frame_operations",
        "test_shared_reductions_across_batches",
        "test_lazy_sort_prefix",
        "test_projection_prunes_unused_inputs",
        "test_predicate_pushdown",
        "test_streaming_top_k",
        "test_streaming_top_k_schema_and_bounds",
        "test_streaming_endpoints_and_extrema",
        "test_lazy_join_schema",
        "test_join_projection",
        "test_join_projection_from_headers",
        "test_membership_join_reads_only_right_keys",
        "test_window_projected_inputs",
        "test_streaming_shift_boundaries",
        "test_streaming_grouped_shift",
        "test_grouped_shift_nan_and_independent_partitions",
        "test_grouped_shift_order_and_fallbacks",
        "test_streaming_shift_preview",
        "test_join_projection_fallbacks",
        "test_in_memory_lazy_construction",
        "test_lazy_list_options_are_snapshotted",
        "test_streaming_with_columns",
        "test_schema_materialized_arguments",
        "test_lazy_rank_and_limit",
        "test_full_matches_share_columns",
        "test_ordered_csv_parts",
        "test_integer_extrema_resume_after_null_batches",
        "test_filter_only_columns_leave_the_projection",
    ],
)
def test_lazy_csv(monty, name):
    pool, mounts = monty
    with pool.checkout(limits={"max_memory": 22_000_000}) as session:
        session.feed_run(
            f"from tests.test_lazy import {name}\n{name}()", mount=mounts
        )


@pytest.mark.parametrize("compression", ["zstd", "gzip"])
def test_parquet_polars_compression_on_monty(
    monty, parquet_mount, tmp_path, compression
):
    from random import Random

    import polars as pl

    runtime = pytest.importorskip("pydantic_monty")
    pool, mounts = monty
    random = Random(31)
    names = ["".join(random.choices("abcdefg", k=32)) for _ in range(160)]
    pl.DataFrame({"id": range(160), "name": names}).write_parquet(
        tmp_path / "input.parquet", compression=compression
    )

    with (
        runtime.MountDir(
            host_path=tmp_path, virtual_path="/input", mode="read-only"
        ) as files,
        pool.checkout() as session,
    ):
        result = session.feed_run(
            "import piko as pk\n"
            "query = pk.scan_parquet('/input/input.parquet')\n"
            "query.filter(pk.col('id').ge(156)).select('name').collect()['name'].to_list()",
            mount=[*mounts, parquet_mount, files],
        )
        assert result == names[-4:]
