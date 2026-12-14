from typing import Literal, NamedTuple

from piko.np import _Like, ndarray

__all__ = ["association", "chi2_contingency", "expected_freq", "margins"]

class _Result(NamedTuple):
    statistic: float
    pvalue: float
    dof: int
    expected_freq: ndarray

def margins(a: _Like) -> list[ndarray]: ...
def expected_freq(observed: _Like) -> ndarray: ...
def chi2_contingency(
    observed: _Like,
    correction: bool = ...,
    lambda_: float | str | None = ...,
    *,
    method: None = ...,
) -> _Result: ...
def association(
    observed: _Like,
    method: Literal["cramer", "tschuprow", "pearson"] = ...,
    correction: bool = ...,
    lambda_: float | str | None = ...,
) -> float: ...
