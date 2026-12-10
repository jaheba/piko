from math import sqrt

import pytest


@pytest.mark.parametrize(
    ("method", "column", "arguments", "whole_frame", "grouped"),
    [
        ("all", "flag", (), False, [False, True]),
        ("any", "flag", (), True, [True, True]),
        ("approx_n_unique", "v", (), 4, [3, 3]),
        ("arg_max", "v", (), 5, [2, 2]),
        ("arg_min", "v", (), 0, [0, 0]),
        ("bitwise_and", "v", (), 1, [1, 1]),
        ("bitwise_or", "v", (), 7, [3, 7]),
        ("bitwise_xor", "v", (), 4, [2, 6]),
        ("count", "v", (), 4, [2, 2]),
        ("first", "v", (), 1, [1, 3]),
        ("has_nulls", "v", (), True, [True, True]),
        (
            "implode",
            "v",
            (),
            [1, None, 3, 3, None, 5],
            [[1, None, 3], [3, None, 5]],
        ),
        ("is_empty", "v", (), False, [False, False]),
        ("last", "v", (), 5, [3, 5]),
        ("len", "v", (), 6, [3, 3]),
        ("max", "v", (), 5, [3, 5]),
        ("max_by", "v", ("rank",), 3, [3, 3]),
        ("mean", "v", (), 3.0, [2.0, 4.0]),
        ("median", "v", (), 3.0, [2.0, 4.0]),
        ("min", "v", (), 1, [1, 3]),
        ("min_by", "v", ("rank",), None, [None, None]),
        ("n_unique", "v", (), 4, [3, 3]),
        ("nan_max", "v", (), 5, [3, 5]),
        ("nan_min", "v", (), 1, [1, 3]),
        ("null_count", "v", (), 2, [1, 1]),
        ("product", "v", (), 45, [3, 15]),
        ("quantile", "v", (0.5,), 3.0, [3.0, 5.0]),
        (
            "std",
            "v",
            (),
            pytest.approx(sqrt(8 / 3)),
            pytest.approx([sqrt(2)] * 2),
        ),
        ("sum", "v", (), 12, [4, 8]),
        ("var", "v", (), pytest.approx(8 / 3), [2.0, 2.0]),
    ],
)
def test_expression_aggregation(
    pk, request, method, column, arguments, whole_frame, grouped
):
    frame = pk.DataFrame(
        {
            "g": ["a", "a", "a", "b", "b", "b"],
            "v": [1, None, 3, 3, None, 5],
            "flag": [True, None, False, True, None, True],
            "rank": [1, 0, 2, 2, 0, 1],
        }
    )
    if pk.__name__ == "piko" and method not in {
        "all",
        "any",
        "count",
        "first",
        "last",
        "max",
        "mean",
        "median",
        "min",
        "n_unique",
        "quantile",
        "std",
        "sum",
        "var",
    }:
        request.node.add_marker(
            pytest.mark.xfail(
                strict=True,
                raises=AttributeError,
                reason=f"Piko does not implement Expr.{method} yet",
            )
        )

    expr = getattr(pk.col(column), method)(*arguments).alias("value")
    assert frame.select(expr)["value"].to_list() == [whole_frame]
    result = frame.group_by("g", maintain_order=True).agg(expr)
    assert result["value"].to_list() == grouped
