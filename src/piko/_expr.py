"""Column expressions and their output names."""

from typing import cast

from piko._schema import Scalar, _name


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
            other = Expr("lit", other)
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

    def sum(self) -> Expr:
        """Build a grouped sum that skips nulls and returns zero for all-null groups."""
        return Expr("sum", self)

    def mean(self) -> Expr:
        """Build a grouped mean that skips nulls and returns null for all-null groups."""
        return Expr("mean", self)


def col(name: str) -> Expr:
    """Build a reference to a column by its exact, non-empty name."""
    return Expr("col", _name(name))


def _output_name(expr: Expr) -> str:
    """Follow the first operand until a column reference or alias supplies a name."""
    if expr._op == "col":
        return cast(str, expr._args[0])
    if expr._op == "alias":
        return cast(str, expr._args[1])
    return _output_name(cast(Expr, expr._args[0]))
