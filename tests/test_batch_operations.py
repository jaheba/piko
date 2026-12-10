from pathlib import Path

import pytest

TICKET_EXAMPLE = (
    Path(__file__).resolve().parents[1] / "examples" / "ticket_triage.py"
).read_text()


def test_concat_preserves_batch_order_and_typed_empty_frames(run_piko):
    result = run_piko(
        """
first = pk.DataFrame({"id": [3, 1], "label": ["c", None]})
empty = first.head(0)
last = pk.DataFrame({"id": [2], "label": ["b"]})
stacked = pk.concat(frame for frame in [empty, first, empty, last])
empty_stack = pk.concat([empty, empty])
zero_columns = pk.concat([pk.from_dicts([{}]), pk.from_dicts([{}, {}])])
result = (
    stacked.schema, stacked.rows(), empty_stack.schema, empty_stack.shape,
    zero_columns.shape, zero_columns.rows(), first.rows(),
)
"""
    )
    schema = {"id": "Int64", "label": "String"}
    assert result == (
        schema,
        [(3, "c"), (1, None), (2, "b")],
        schema,
        (0, 2),
        (3, 0),
        [(), (), ()],
        [(3, "c"), (1, None)],
    )


def test_concat_accepts_leading_schema_less_empty_frames(run_piko):
    result = run_piko(
        """
empty = pk.DataFrame([])
data = pk.DataFrame({"a": [1]})
stacked = pk.concat(items=(frame for frame in [empty, pk.DataFrame({}), data]))
empty_stack = pk.concat(frames=[empty, pk.DataFrame(())])
result = (stacked.schema, stacked.rows(), empty_stack.shape)
"""
    )
    assert result == ({"a": "Int64"}, [(1,)], (0, 0))


def test_concat_vertical_relaxed_promotes_numeric_and_null_columns(run_piko):
    result = run_piko(
        """
first = pk.DataFrame({"a": [True], "b": [None], "c": [[None]]})
second = pk.DataFrame({"a": [7], "b": ["x"], "c": [[3]]})
third = pk.DataFrame({"a": [4.5], "b": ["y"], "c": [[2.5]]})
stacked = pk.concat([first, second, third], how="vertical_relaxed")
result = (
    stacked.schema, stacked.rows(),
    type(stacked.rows()[0][0]) is float,
    type(stacked.rows()[1][2][0]) is float,
    first.rows(), second.rows(),
)
"""
    )
    assert result == (
        {"a": "Float64", "b": "String", "c": "List(Float64)"},
        [(1.0, None, [None]), (7.0, "x", [3.0]), (4.5, "y", [2.5])],
        True,
        True,
        [(True, None, [None])],
        [(7, "x", [3])],
    )


def test_concat_diagonal_uses_first_seen_order_and_preserves_types(run_piko):
    result = run_piko(
        """
first = pk.from_dicts([], schema={"a": pk.String})
second = pk.DataFrame({"b": [1], "c": [2]})
third = pk.DataFrame({"c": [3], "a": ["x"], "b": [4]})
stacked = pk.concat([first, second, third], how="diagonal")
result = (stacked.columns, stacked.schema, stacked.rows())
"""
    )
    assert result == (
        ["a", "b", "c"],
        {"a": "String", "b": "Int64", "c": "Int64"},
        [(None, 1, 2), ("x", 4, 3)],
    )


@pytest.mark.parametrize(
    ("arguments", "error", "message"),
    [
        ("[]", "ValueError", "at least one DataFrame"),
        ("[first, None]", "TypeError", "expects DataFrames"),
        (
            '[first, pk.DataFrame({"label": ["b"], "id": [2]})]',
            "ValueError",
            "identical ordered schemas",
        ),
        (
            '[first, pk.DataFrame({"id": ["2"], "label": ["b"]})]',
            "ValueError",
            "identical ordered schemas",
        ),
        (
            '[first, pk.DataFrame({"label": ["b"], "id": [2]})], how="vertical_relaxed"',
            "ValueError",
            "identical column order",
        ),
        (
            '[first, pk.DataFrame({"id": ["2"]})], how="diagonal"',
            "ValueError",
            "incompatible types",
        ),
        (
            '[first], how="other"',
            "ValueError",
            "DataFrame `how` must be one of",
        ),
        (
            "[first], frames=[first]",
            "TypeError",
            "only one of items and frames",
        ),
    ],
)
def test_concat_rejects_invalid_batches(run_piko, arguments, error, message):
    result = run_piko(
        f"""
first = pk.DataFrame({{"id": [1], "label": ["a"]}})
result = ""
try:
    pk.concat({arguments})
except {error} as exc:
    result = str(exc)
"""
    )
    assert message in result


def test_unique_keeps_first_or_last_in_input_order(run_piko):
    result = run_piko(
        """
frame = pk.DataFrame({
    "id": ["a", None, "b", None, "a", "a"],
    "region": ["us", "us", "us", "us", "us", "eu"],
    "version": [0, 1, 2, 3, 4, 5],
})
all_columns = pk.DataFrame({"id": [2, 1, 2, 2], "tag": ["x", "x", "y", "x"]})
result = (
    frame.unique(["id", "region"]).select("version").rows(),
    frame.unique(("id", "region"), keep="last").select("version").rows(),
    frame.unique("id", keep="last").select("version").rows(),
    all_columns.unique().rows(),
)
"""
    )
    assert result == (
        [(0,), (1,), (2,), (5,)],
        [(2,), (3,), (4,), (5,)],
        [(2,), (3,), (5,)],
        [(2, "x"), (1, "x"), (2, "y")],
    )


def test_unique_handles_nan_nulls_and_empty_frames(run_piko):
    result = run_piko(
        """
frame = pk.DataFrame({
    "id": [float("nan"), None, -0.0, float("nan"), 0.0, None],
    "version": [0, 1, 2, 3, 4, 5],
})
empty = frame.head(0).unique()
zero_columns = pk.from_dicts([{}, {}]).unique()
result = (
    frame.unique("id").select("version").rows(),
    frame.unique("id", keep="last").select("version").rows(),
    empty.schema, empty.shape, zero_columns.shape,
)
"""
    )
    assert result == (
        [(0,), (1,), (2,)],
        [(3,), (4,), (5,)],
        {"id": "Float64", "version": "Int64"},
        (0, 2),
        (1, 0),
    )


def test_unique_can_keep_any_or_only_singleton_keys(run_piko):
    result = run_piko(
        """
frame = pk.DataFrame({
    "id": [None, "y", "x", None, "x", "z", "x"],
    "version": [0, 1, 2, 3, 4, 5, 6],
})
only_duplicates = pk.DataFrame({"id": [1, 1]}).unique(keep="none")
result = (
    frame.unique("id", keep="any").rows(),
    frame.unique("id", keep="none", maintain_order=True).rows(),
    only_duplicates.shape, only_duplicates.schema,
)
"""
    )
    assert result == (
        [(None, 0), ("y", 1), ("x", 2), ("z", 5)],
        [("y", 1), ("z", 5)],
        (0, 1),
        {"id": "Int64"},
    )


def test_unique_constructed_list_keys_are_copied_and_deduplicated(run_piko):
    result = run_piko(
        """
original = [1, None]
frame = pk.DataFrame({
    "key": [None, [], original, [1, None], [None], [], None],
    "value": [0, 1, 2, 3, 4, 5, 6],
})
original[0] = 9
selected = frame.unique("key", maintain_order=True)
selected.rows()[2][0][0] = 99
result = (selected.schema, selected.rows(), frame.unique("key", keep="none").rows())
"""
    )
    assert result == (
        {"key": "List(Int64)", "value": "Int64"},
        [(None, 0), ([], 1), ([1, None], 2), ([None], 4)],
        [([None], 4)],
    )


def test_concat_and_unique_preserve_collected_list_values(run_piko):
    result = run_piko(
        """
frame = pk.DataFrame({"id": [1, 1, 2, 2, 3], "value": [1, None, 1, None, 2]})
groups = frame.group_by("id").agg("value")
stacked = pk.concat([groups.head(0), groups, groups])
result = (stacked.schema, stacked.unique().rows(), stacked.unique("value", keep="last").rows())
"""
    )
    assert result == (
        {"id": "Int64", "value": "List(Int64)"},
        [(1, [1, None]), (2, [1, None]), (3, [2])],
        [(2, [1, None]), (3, [2])],
    )


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ('"missing"', "unknown column 'missing'"),
        ("[]", "expected at least one column name"),
        ('keep="other"', "unique expects keep="),
    ],
)
def test_unique_rejects_invalid_options(run_piko, arguments, message):
    result = run_piko(
        f"""
frame = pk.DataFrame({{"id": [1]}})
result = ""
try:
    frame.unique({arguments})
except ValueError as exc:
    result = str(exc)
"""
    )
    assert message in result


def test_ticket_triage_uses_latest_state_and_breaks_ties_by_batch(run_piko):
    # T3 closed, the later batch's T2 update is stale, and T1 ties on time.
    result = run_piko(TICKET_EXAMPLE + "\nresult = result.rows()\n")
    assert result == [("T5", 4, 36), ("T2", 4, 30), ("T1", 2, 48)]
