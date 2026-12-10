from math import isnan


def test_existing_reductions_handle_nulls_and_empty_inputs(pk):
    frame = pk.DataFrame({"team": ["a", "a", "b"], "score": [2, None, None]})
    score = pk.col("score")
    reductions = [
        score.sum().alias("total"),
        score.mean().alias("mean"),
        score.count().alias("present"),
        pk.len().alias("rows"),
    ]

    assert frame.select(reductions).rows() == [(2, 2.0, 1, 3)]
    assert frame.head(0).select(reductions).rows() == [(0, None, 0, 0)]
    grouped = frame.group_by("team", maintain_order=True).agg(reductions)
    assert grouped.rows() == [("a", 2, 2.0, 1, 2), ("b", 0, None, 0, 1)]
    empty = frame.head(0).group_by("team", maintain_order=True).agg(reductions)
    assert empty.schema == grouped.schema
    assert empty.rows() == []


def test_min_and_max_preserve_scalar_types(pk):
    frame = pk.DataFrame(
        {
            "rank": [None, 3, -2],
            "label": ["z", None, "a"],
            "flag": [True, None, False],
            "missing": [None, None, None],
        }
    )

    minimum = frame.min()
    maximum = frame.max()

    assert minimum.rows() == [(-2, "a", False, None)]
    assert maximum.rows() == [(3, "z", True, None)]
    assert minimum.schema == maximum.schema == frame.schema
    for result in (frame.head(0).min(), frame.head(0).max()):
        assert result.schema == frame.schema
        assert result.rows() == [(None, None, None, None)]
    assert pk.DataFrame({}).min().shape == (1, 0)
    assert pk.DataFrame({}).max().shape == (1, 0)


def test_group_min_and_max_keep_schema_and_handle_null_groups(pk):
    frame = pk.DataFrame(
        {
            "team": ["b", "a", "b"],
            "score": [4.5, None, -1.0],
            "label": ["z", None, "a"],
        }
    )
    grouped = frame.group_by("team", maintain_order=True)
    empty = frame.head(0).group_by("team", maintain_order=True)

    assert grouped.min().rows() == [("b", -1.0, "a"), ("a", None, None)]
    assert grouped.max().rows() == [("b", 4.5, "z"), ("a", None, None)]
    for result in (grouped.min(), grouped.max(), empty.min(), empty.max()):
        assert result.schema == frame.schema
    assert empty.min().rows() == empty.max().rows() == []


def test_float_min_and_max_ignore_nan_when_a_number_exists(pk):
    nan = float("nan")
    frame = pk.DataFrame({"score": [None, nan, 7.5, -2.0, nan]})
    score = pk.col("score")
    reductions = [score.min().alias("low"), score.max().alias("high")]

    assert frame.select(reductions).rows() == [(-2.0, 7.5)]
    low, high = frame.head(2).select(reductions).rows()[0]
    assert isnan(low)
    assert isnan(high)


def test_list_min_and_max_compare_elements_in_order(pk):
    nan = float("nan")
    frame = pk.DataFrame({"score": [[1.0], [1.0, None], [nan], [None], None]})
    score = pk.col("score")
    minimum, maximum = frame.select(
        score.min().alias("low"), score.max().alias("high")
    ).rows()[0]

    assert minimum == [None]
    assert len(maximum) == 1 and isnan(maximum[0])
    assert frame.head(2).select(score.max()).rows() == [([1.0, None],)]
