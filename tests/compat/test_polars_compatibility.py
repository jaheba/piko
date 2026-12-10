import runpy
import sys
from importlib import import_module
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


@pytest.fixture
def polars():
    return import_module("polars")


@pytest.mark.parametrize(
    "path", sorted(EXAMPLES.glob("*.py")), ids=lambda path: path.stem
)
def test_agent_workflow_matches_polars(path, piko, polars, monkeypatch):
    actual = runpy.run_path(str(path), run_name="__main__")["result"]

    # Run the same script with its Piko import resolving to Polars.
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, "piko", polars)
        expected = runpy.run_path(str(path), run_name="__main__")["result"]

    assert isinstance(actual, piko.DataFrame)
    assert isinstance(expected, polars.DataFrame)

    # Read the stored columns directly so both results remain DataFrames.
    assert list(actual._columns) == expected.columns
    for column in expected.get_columns():
        assert actual._columns[column.name] == column.to_list(), column.name


def test_polars_top_scores(piko, polars):
    def top_scores(api):
        frame = api.DataFrame(
            {
                "name": ["Ada", "Lin", "Sam", "Pat", "Kai"],
                "score": [5, None, 10, 8, 3],
            }
        )
        return (
            frame.with_columns((api.col("score") * 2 + 1).alias("points"))
            .filter(api.col("points").lt(21) & ~api.col("score").is_null())
            .select("name", "points")
            .sort("points", descending=True)
            .head(2)
            .to_dicts()
        )

    assert top_scores(piko) == top_scores(polars)


def test_polars_grouped_scores(piko, polars):
    def grouped_scores(api):
        frame = api.DataFrame(
            {"team": ["b", "a", "b", "b", "c"], "score": [2, 4, 8, None, None]}
        )
        # Polars can return groups in any order by default.
        return (
            frame.group_by("team")
            .agg(total=api.col("score").sum(), average=api.col("score").mean())
            .sort("team")
            .to_dicts()
        )

    assert grouped_scores(piko) == grouped_scores(polars)


def test_polars_full_and_empty_exports(piko, polars):
    columns = {"a": list(range(150))}
    actual = piko.DataFrame(columns)
    expected = polars.DataFrame(columns)

    assert actual.to_dicts() == expected.to_dicts()
    assert actual.head(0).to_dicts() == expected.head(0).to_dicts()
