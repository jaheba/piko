import runpy
import tomllib
from math import isnan
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_RESULTS = {
    "invoice_reconciliation": {
        "invoice": ["B", "C", "D"],
        "expected_cents": [1000, 900, 400],
        "charged_cents": [1250, 800, None],
        "delta_cents": [250, -100, None],
    },
    "ticket_triage": {
        "ticket": ["T5", "T2", "T1"],
        "severity": [4, 4, 2],
        "age_hours": [36, 30, 48],
    },
    "tool_costs": {
        "tool": ["search", "extract"],
        "cost_cents": [15, 4],
        "calls": [5, 1],
        "cents_per_call": [3.0, 4.0],
    },
    "model_evals": {"model": ["large", "small"], "mean_score": [1.0, 0.75]},
    "latency_regressions": {"endpoint": ["/search"], "latency_ratio": [1.6]},
    "stock_reorders": {"sku": ["cable"], "reorder_units": [7]},
    "missing_evidence": {
        "claim": ["B", "C"],
        "source_url": [None, "https://example.test/c"],
        "quote": ["Excerpt B", None],
    },
    "failed_runs": {
        "workflow": ["extract", "sync"],
        "failed_seconds": [60, 35],
    },
    "normalized_expenses": {
        "category": ["compute", "storage"],
        "total_usd": [110.0, 10.0],
    },
    "search_evidence": {
        "document": ["doc-a", "doc-b"],
        "score": [0.875, 0.8125],
    },
    "order_sales": {
        "region": ["South", "North", "North", "South"],
        "category": ["Technology", "Technology", "Office", "Office"],
        "units_sold": [4, 3, 9, 6],
        "revenue_cents": [29500, 20500, 6750, 4400],
        "gross_profit_cents": [5800, 5100, 2650, 1600],
    },
    "stock_market": {
        "ticker": ["INTC", "INTC", "BAC", "HPQ", "MRK"],
        "week_ending": [
            "2011-04-21",
            "2011-04-29",
            "2011-01-14",
            "2011-01-07",
            "2011-04-29",
        ],
        "open_cents": [1953, 2137, 1417, 4222, 3370],
        "close_cents": [2146, 2315, 1525, 4509, 3595],
        "gain_pct": [
            19300 / 1953,
            17800 / 2137,
            10800 / 1417,
            28700 / 4222,
            22500 / 3370,
        ],
        "volume": [302470339, 466579710, 760935694, 100020724, 83960030],
    },
}


def test_workspace_package_versions():
    root = tomllib.loads((ROOT / "pyproject.toml").read_text())
    packages = {}
    for member in root["tool"]["uv"]["workspace"]["members"]:
        manifest = ROOT / member / "pyproject.toml"
        packages[member] = tomllib.loads(manifest.read_text())["project"]

    core = packages.pop("piko")
    assert core["dependencies"] == []
    version = core["version"]
    core_pin = f"{core['name']}=={version}"

    # Extensions use private core APIs, so wheels must resolve as a matched set.
    for member, package in packages.items():
        assert package["version"] == version, member
        assert core_pin in package["dependencies"], member

    assert f"piko-np=={version}" in packages["piko-science"]["dependencies"]


@pytest.mark.parametrize("name", EXAMPLE_RESULTS)
def test_agent_workflow(name, piko):
    result = runpy.run_path(str(ROOT / "examples" / f"{name}.py"))["result"]
    assert isinstance(result, piko.DataFrame)
    expected = EXAMPLE_RESULTS[name]
    assert list(result.schema) == list(expected)
    assert result.rows() == list(zip(*expected.values()))


def test_agent_workflow_table(capsys):
    runpy.run_path(
        str(ROOT / "examples" / "failed_runs.py"), run_name="__main__"
    )
    assert capsys.readouterr().out == (
        "shape: (2, 2)\n"
        "┌──────────┬────────────────┐\n"
        "│ workflow ┆ failed_seconds │\n"
        "│ ---      ┆ ---            │\n"
        "│ str      ┆ i64            │\n"
        "╞══════════╪════════════════╡\n"
        "│ extract  ┆ 60             │\n"
        "│ sync     ┆ 35             │\n"
        "└──────────┴────────────────┘\n"
    )


def test_select_and_filter(piko):
    scores = [10, None, 5]
    frame = piko.DataFrame({"name": ["Ada", "Lin", "Sam"], "score": scores})
    scores[0] = 0

    result = frame.filter(
        piko.col("score").ge(5) & ~piko.col("score").is_null()
    ).select(["name", (piko.col("score") / 10).alias("normalized")])

    assert result.shape == (2, 2)
    assert result.to_dicts() == [
        {"name": "Ada", "normalized": 1.0},
        {"name": "Sam", "normalized": 0.5},
    ]
    assert result.schema == {"name": "String", "normalized": "Float64"}
    assert frame.head(1).to_dicts() == [{"name": "Ada", "score": 10}]


def test_with_columns_and_empty_schema(piko):
    frame = piko.DataFrame({"a": (1, 2), "b": [2, 4]})
    result = frame.with_columns(
        (piko.col("a") + 1).alias("a"),
        c=piko.col("a") * piko.col("b"),
    )
    empty = result.head(0).select("a", "c")

    assert result.to_dicts() == [
        {"a": 2, "b": 2, "c": 2},
        {"a": 3, "b": 4, "c": 8},
    ]
    assert empty.to_dicts() == []
    assert empty.schema == {"a": "Int64", "c": "Int64"}


def test_comparisons_and_null_logic(piko):
    frame = piko.DataFrame({"n": [1, 2, None], "b": [False, True, None]})
    n = piko.col("n")
    less_than = 2 > n
    assert isinstance(less_than, piko.Expr)

    result = frame.select(
        less_than.alias("lt"),
        (n <= 2).alias("le"),
        (n > 1).alias("gt"),
        (n >= 2).alias("ge"),
        (n != 1).alias("ne"),
        (n == 1).alias("eq"),
        (piko.col("b") & None).alias("and"),
        (piko.col("b") | None).alias("or"),
        piko.col("b").is_null().alias("null"),
    )

    assert result.to_dicts() == [
        {
            "lt": True,
            "le": True,
            "gt": False,
            "ge": False,
            "ne": False,
            "eq": True,
            "and": False,
            "or": None,
            "null": False,
        },
        {
            "lt": False,
            "le": True,
            "gt": True,
            "ge": True,
            "ne": True,
            "eq": False,
            "and": None,
            "or": True,
            "null": False,
        },
        {
            "lt": None,
            "le": None,
            "gt": None,
            "ge": None,
            "ne": None,
            "eq": None,
            "and": None,
            "or": None,
            "null": True,
        },
    ]


def test_group_by(piko):
    frame = piko.DataFrame(
        {"country": ["GB", "DE", "GB", None], "amount": [4, 9, 6, None]}
    )
    grouped = frame.group_by("country").agg(
        revenue=piko.col("amount").sum(),
        average=piko.col("amount").mean(),
        adjusted=piko.col("amount").sum() - 1,
    )
    empty = (
        frame.head(0).group_by("country").agg(revenue=piko.col("amount").sum())
    )

    assert grouped.to_dicts() == [
        {"country": "GB", "revenue": 10, "average": 5.0, "adjusted": 9},
        {"country": "DE", "revenue": 9, "average": 9.0, "adjusted": 8},
        {"country": None, "revenue": 0, "average": None, "adjusted": -1},
    ]
    assert empty.to_dicts() == []
    assert empty.schema == {"country": "String", "revenue": "Int64"}


def test_group_by_collects_value_lists(piko):
    frame = piko.DataFrame(
        {"team": ["b", "a", "b"], "batch": [1, 2, 1], "score": [2, None, 4]}
    )
    grouped = frame.group_by(["team", "batch"], maintain_order=True)
    result = grouped.agg("score", present=piko.col("score").count())

    assert result.columns == ["team", "batch", "score", "present"]
    assert result.rows() == [("b", 1, [2, 4], 2), ("a", 2, [None], 0)]
    assert result.schema["score"] == "List(Int64)"
    exported = result["score"].to_list()
    assert exported == [[2, 4], [None]]
    assert isinstance(exported[0], list)
    exported[0].append(9)
    assert result["score"].to_list() == [[2, 4], [None]]
    assert grouped.len("rows").rows() == [("b", 1, 2), ("a", 2, 1)]


def test_text_writers_preserve_fractional_offset_instants(piko):
    from datetime import UTC, datetime, timedelta, timezone

    moment = datetime(
        2026, 1, 1, tzinfo=timezone(timedelta(seconds=-1, microseconds=500000))
    )
    frame = piko.DataFrame({"t": [moment]})
    for read, write in (
        (piko.read_csv, frame.write_csv),
        (piko.read_json, frame.write_json),
        (piko.read_ndjson, frame.write_ndjson),
    ):
        restored = read(write().encode(), schema=frame.schema).item()
        assert restored == moment.astimezone(UTC)
        assert restored.utcoffset() == timedelta(0)


def test_repeated_local_hour_keys_preserve_instants(piko):
    from datetime import UTC, datetime
    from zoneinfo import ZoneInfo

    zone = ZoneInfo("Europe/Berlin")
    early = datetime(2025, 10, 26, 2, 30, tzinfo=zone)
    late = early.replace(fold=1)
    frame = piko.DataFrame(
        {"t": [late, early, late.astimezone(UTC)], "v": [1, 2, 4]}
    )

    groups = frame.group_by("t").agg(piko.col("v").sum())
    assert groups["v"].to_list() == [5, 2]
    assert groups["t"][0].tzinfo is zone
    assert groups["t"][0].fold == 1
    assert frame.join(frame, on="t").height == 5
    assert frame.n_unique("t") == 2
    parts = frame.partition_by("t", as_dict=True)
    assert parts[(early.astimezone(UTC),)]["v"].to_list() == [2]
    assert parts[(late.astimezone(UTC),)]["v"].to_list() == [1, 4]
    assert frame.filter(piko.col("t").eq(late))["v"].to_list() == [1, 4]
    assert frame.sort("t")["v"].to_list() == [2, 1, 4]

    left = piko.DataFrame({"t": [early, late]})
    lookup = piko.DataFrame({"t": [early, late], "v": [2, 1]})
    assert left.join_asof(lookup, on="t")["v"].to_list() == [2, 1]


def test_repeated_local_hour_arithmetic_and_extrema(piko):
    from datetime import datetime, timedelta
    from zoneinfo import ZoneInfo

    early = datetime(2025, 10, 26, 2, 30, tzinfo=ZoneInfo("Europe/Berlin"))
    late = early.replace(fold=1)
    frame = piko.DataFrame({"a": [late, early], "b": [early, late]})
    a, b = piko.col("a"), piko.col("b")
    hour = timedelta(hours=1)
    assert frame.select(a - b)["a"].to_list() == [hour, -hour]
    assert (frame["a"] - frame["b"]).to_list() == [hour, -hour]
    assert frame["a"].diff().to_list() == [None, -hour]

    assert frame["a"].min() is early
    assert frame["b"].max() is late
    assert frame.select(a.rolling_min(2)).item(1, 0) is early
    assert frame.select(piko.max_horizontal(a, b)).item(1, 0) is late
    assert frame.select(piko.concat_list(a, b).list.min()).item(0, 0) is early
    midpoint = piko.Series([early, None, late]).interpolate()[1]
    assert (midpoint.hour, midpoint.minute, midpoint.fold) == (2, 0, 1)


def test_reverse_named_column_slices_include_the_stop(piko):
    frame = piko.DataFrame({"a": [1], "b": [2], "c": [3]})

    assert frame[:, "c":"a":-1].columns == ["c", "b", "a"]
    assert frame[:, :"b":-1].columns == ["c", "b"]
    assert frame[:, "c":"a":-2].columns == ["c", "a"]
    assert frame[:, "b":"b":-1].columns == ["b"]
    assert frame[:, "a":"c":-1].columns == []
    assert frame[:, "c":0:-1].columns == ["c", "b"]


def test_group_by_nan_and_null_keys(piko):
    frame = piko.DataFrame(
        {
            "key": [float("nan"), 1.0, float("nan"), None, 1.0],
            "flag": [True, False, False, None, True],
        }
    )
    grouped = frame.group_by("key", maintain_order=True)
    result = grouped.mean()

    assert result.schema == {"key": piko.Float64, "flag": piko.Float64}
    nan_row, one_row, null_row = result.rows()
    assert isinstance(nan_row[0], float) and isnan(nan_row[0])
    assert nan_row[1] == 0.5
    assert one_row == (1.0, 0.5)
    assert null_row == (None, None)
    assert grouped.len()["len"].to_list() == [2, 2, 1]


def test_select_whole_frame_reductions(piko):
    frame = piko.DataFrame({"value": [2, None, 4]})
    value = piko.col("value")
    expressions = [
        value.sum().alias("total"),
        value.mean().alias("average"),
        value.count().alias("present"),
        piko.len(),
    ]

    assert frame.select(expressions).rows() == [(6, 3.0, 2, 3)]
    assert frame.head(0).select(expressions).rows() == [(0, None, 0, 0)]


def test_sort_stability_and_exact_names(piko):
    frame = piko.DataFrame(
        {
            "*": [None, 1, 1, 2, 2],
            "^x$": ["a", "b", "c", "d", "e"],
            "second": [0, 1, 1, 0, 1],
        }
    )
    result = frame.sort(
        "*", "second", descending=True, nulls_last=True
    ).select("^x$", "*")

    assert result.to_dicts() == [
        {"^x$": "e", "*": 2},
        {"^x$": "d", "*": 2},
        {"^x$": "b", "*": 1},
        {"^x$": "c", "*": 1},
        {"^x$": "a", "*": None},
    ]
    assert frame.sort("*", "second", descending=True).rows()[0] == (
        None,
        "a",
        0,
    )


def test_exports_all_rows(piko):
    frame = piko.DataFrame({"a": list(range(150))})
    rows = [{"a": i} for i in range(150)]

    assert frame.rows() == [(i,) for i in range(150)]
    assert frame.rows(named=True) == rows
    assert frame.to_dicts() == rows
    columns = frame.to_dict(as_series=False)
    assert columns == {"a": list(range(150))}
    columns["a"].clear()
    assert frame.rows()[0] == (0,)


def test_validation(piko):
    frame = piko.DataFrame({"a": [1]})

    with pytest.raises(ValueError, match="same length"):
        piko.DataFrame({"a": [1], "b": []})
    with pytest.raises(ValueError, match="mixed types"):
        piko.DataFrame({"a": [1, "x"]})
    with pytest.raises(ValueError, match="unknown column"):
        frame.select("missing")
    with pytest.raises(TypeError, match="filter expects a Piko expression"):
        frame.filter(42)
    with pytest.raises(
        TypeError, match="truth value of an expression is ambiguous"
    ):
        bool(piko.col("a") == 1)
    with pytest.raises(TypeError, match="Boolean expression"):
        frame.filter(piko.col("a"))
    assert frame.group_by("a").agg(
        values=piko.col("a") + piko.col("a").sum()
    ).rows() == [(1, [2])]
    with pytest.raises(ValueError, match="duplicate output"):
        frame.select("a", piko.col("a"))
    with pytest.raises(TypeError, match="cannot apply add"):
        frame.select(piko.col("a") + "x")
    with pytest.raises(OverflowError, match="signed 64 bits"):
        frame.select(piko.col("a") + (2**63 - 1))
    with pytest.raises(TypeError, match="ordered iterable"):
        piko.DataFrame({"a": "not a column"})
    with pytest.raises(
        ValueError, match="descending must have one value per sort key"
    ):
        frame.sort("a", descending=[True, False])
    with pytest.raises(TypeError, match="nulls_last must be a bool"):
        frame.sort("a", nulls_last=[1])


def test_public_frame_annotations_resolve(piko):
    from typing import get_type_hints

    assert get_type_hints(piko.from_dicts)["return"] is piko.DataFrame
    assert (
        get_type_hints(piko.concat)["return"] == piko.DataFrame | piko.Series
    )
    assert get_type_hints(piko.DataFrame.group_by)["return"] is piko.GroupBy
    frame = piko.DataFrame({"n": [1]})
    assert get_type_hints(frame.rolling)["return"] is type(
        frame.rolling("n", period="1i")
    )
