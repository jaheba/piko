"""Column expressions and their output names."""

from typing import Literal, cast

from piko._schema import Scalar, _name

_REDUCTIONS = (
    "sum",
    "mean",
    "count",
    "len",
    "min",
    "max",
    "first",
    "last",
    "n_unique",
    "median",
    "quantile",
    "std",
    "var",
    "all",
    "any",
)

_QuantileMethod = Literal[
    "nearest", "higher", "lower", "midpoint", "linear", "equiprobable"
]
_Quantiles = list[float | None] | tuple[float | None, ...]


def _ignore_nulls_flag(value: bool) -> bool:
    if not isinstance(value, bool):
        raise TypeError("ignore_nulls must be a bool")
    return value


def _ddof_arg(ddof: int) -> int:
    if not isinstance(ddof, int):
        raise TypeError("ddof must be an integer")
    if not 0 <= ddof <= 255:
        raise OverflowError("ddof must be between 0 and 255")
    return ddof


class Expr:
    """A column expression evaluated by a dataframe operation.

    Start with `col()` and combine expressions with other expressions or
    compatible scalars. Arithmetic accepts numeric or null operands.
    Comparisons accept matching types, mixed numeric types, or nulls and
    return null if either operand is null.
    """

    def __init__(self, op: str, *args: Expr | Scalar) -> None:
        """Create a node from an operation and its operands."""
        self._op = op
        self._args = args

    def _binary(self, op: str, other: Expr | Scalar) -> Expr:
        """Build a binary node, wrapping scalar operands as literals."""
        if not isinstance(other, Expr):
            other = lit(other)
        return Expr(op, self, other)

    def __add__(self, other: Expr | Scalar) -> Expr:
        """Build a numeric addition expression."""
        return self._binary("add", other)

    def __sub__(self, other: Expr | Scalar) -> Expr:
        """Build an expression that subtracts the right operand."""
        return self._binary("sub", other)

    def __mul__(self, other: Expr | Scalar) -> Expr:
        """Build a numeric multiplication expression."""
        return self._binary("mul", other)

    def __truediv__(self, other: Expr | Scalar) -> Expr:
        """Build a division expression with a Float64 result type."""
        return self._binary("div", other)

    # These operators build predicates for use in dataframe expressions.
    def __eq__(self, other: object) -> Expr:  # ty: ignore[invalid-method-override]
        return self.eq(cast("Expr | Scalar", other))

    def __ne__(self, other: object) -> Expr:  # ty: ignore[invalid-method-override]
        return self.ne(cast("Expr | Scalar", other))

    def __lt__(self, other: Expr | Scalar) -> Expr:
        return self.lt(other)

    def __le__(self, other: Expr | Scalar) -> Expr:
        return self.le(other)

    def __gt__(self, other: Expr | Scalar) -> Expr:
        return self.gt(other)

    def __ge__(self, other: Expr | Scalar) -> Expr:
        return self.ge(other)

    def __bool__(self) -> bool:
        """Require explicit expression operators for combining predicates."""
        raise TypeError("the truth value of an expression is ambiguous")

    def eq(self, other: Expr | Scalar) -> Expr:
        """Compare for equality, returning null if either operand is null."""
        return self._binary("eq", other)

    def ne(self, other: Expr | Scalar) -> Expr:
        """Compare for inequality, returning null if either operand is null."""
        return self._binary("ne", other)

    def lt(self, other: Expr | Scalar) -> Expr:
        """Build a less-than comparison."""
        return self._binary("lt", other)

    def le(self, other: Expr | Scalar) -> Expr:
        """Build a less-than-or-equal comparison."""
        return self._binary("le", other)

    def gt(self, other: Expr | Scalar) -> Expr:
        """Build a greater-than comparison."""
        return self._binary("gt", other)

    def ge(self, other: Expr | Scalar) -> Expr:
        """Build a greater-than-or-equal comparison."""
        return self._binary("ge", other)

    def __and__(self, other: Expr | bool | None) -> Expr:
        """Combine Boolean or null values with AND. False AND null is false."""
        return self._binary("and", other)

    def __or__(self, other: Expr | bool | None) -> Expr:
        """Combine Boolean or null values with OR. True OR null is true."""
        return self._binary("or", other)

    def __invert__(self) -> Expr:
        """Negate a Boolean expression and preserve nulls."""
        return Expr("not", self)

    def alias(self, name: str) -> Expr:
        """Set the output column name when selecting or adding this expression."""
        return Expr("alias", self, _name(name))

    def is_null(self) -> Expr:
        """Build a Boolean expression that is true for null values."""
        return Expr("is_null", self)

    def all(self, *, ignore_nulls: bool = True) -> Expr:
        """Return whether all values are true."""
        return Expr("all", self, _ignore_nulls_flag(ignore_nulls))

    def any(self, *, ignore_nulls: bool = True) -> Expr:
        """Return whether any value is true."""
        return Expr("any", self, _ignore_nulls_flag(ignore_nulls))

    def sum(self) -> Expr:
        """Build a grouped sum that skips nulls and returns zero for all-null groups."""
        return Expr("sum", self)

    def mean(self) -> Expr:
        """Build a grouped mean that skips nulls and returns null for all-null groups."""
        return Expr("mean", self)

    def median(self) -> Expr:
        """Return the median, skipping nulls."""
        return Expr("median", self)

    def quantile(
        self,
        quantile: float | _Quantiles | Expr | None,
        interpolation: _QuantileMethod = "nearest",
    ) -> Expr:
        """Return quantiles using the selected interpolation method."""
        return Expr("quantile", self, *_quantile_args(quantile, interpolation))

    def std(self, ddof: int = 1) -> Expr:
        """Return the standard deviation, dividing by the non-null count minus ddof."""
        return Expr("std", self, _ddof_arg(ddof))

    def var(self, ddof: int = 1) -> Expr:
        """Return the variance, dividing by the non-null count minus ddof."""
        return Expr("var", self, _ddof_arg(ddof))

    def min(self) -> Expr:
        """Return the smallest value, skipping nulls."""
        return Expr("min", self)

    def max(self) -> Expr:
        """Return the largest value, skipping nulls."""
        return Expr("max", self)

    def first(self, *, ignore_nulls: bool = False) -> Expr:
        """Return the first value, optionally skipping nulls."""
        return Expr("first", self, _ignore_nulls_flag(ignore_nulls))

    def last(self, *, ignore_nulls: bool = False) -> Expr:
        """Return the last value, optionally skipping nulls."""
        return Expr("last", self, _ignore_nulls_flag(ignore_nulls))

    def count(self) -> Expr:
        """Count the non-null values in this expression."""
        return Expr("count", self)

    def n_unique(self) -> Expr:
        """Count distinct values, including null as a value."""
        return Expr("n_unique", self)


def col(name: str) -> Expr:
    """Build a reference to a column by its exact, non-empty name."""
    return Expr("col", _name(name))


def lit(value: Scalar) -> Expr:
    """Build a scalar expression, including `None` for a null literal."""
    return Expr("lit", value)


def _quantile_fraction(value: object) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("quantile requires numeric fractions or None")
    if not 0 <= value <= 1:
        raise ValueError(
            f"quantile fraction must be between 0 and 1, got {value}"
        )
    return float(value)


def _quantile_args(
    quantile: float | _Quantiles | Expr | None, interpolation: _QuantileMethod
) -> tuple[Expr, _QuantileMethod]:
    if interpolation not in (
        "nearest",
        "higher",
        "lower",
        "midpoint",
        "linear",
        "equiprobable",
    ):
        raise ValueError(f"unknown quantile interpolation {interpolation!r}")
    if isinstance(quantile, Expr):
        return quantile, interpolation
    if isinstance(quantile, (list, tuple)):
        fractions = (_quantile_fraction(value) for value in quantile)
        return Expr("quantile_list", *fractions), interpolation
    return lit(_quantile_fraction(quantile)), interpolation


def len() -> Expr:
    """Count all rows, including those with null values."""
    return Expr("len")


def _contains_op(expr: Expr, ops: tuple[str, ...]) -> bool:
    return expr._op in ops or any(
        isinstance(arg, Expr) and _contains_op(arg, ops) for arg in expr._args
    )


def _output_name(expr: Expr) -> str:
    """Resolve the leftmost operand's name, unless an alias supplies one."""
    if expr._op == "col":
        return cast(str, expr._args[0])
    if expr._op == "alias":
        return cast(str, expr._args[1])
    if expr._op == "lit":
        return "literal"
    if expr._op == "len":
        return "len"
    return _output_name(cast(Expr, expr._args[0]))
