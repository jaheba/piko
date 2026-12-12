"""Column expressions and their output names."""

from typing import Literal, cast

from piko._positions import _stride
from piko._schema import Scalar, Value, _input_column, _name, _valid_dtype

_EXTRA_REDUCTIONS = (
    "approx_n_unique",
    "arg_max",
    "arg_min",
    "bitwise_and",
    "bitwise_or",
    "bitwise_xor",
    "has_nulls",
    "implode",
    "is_empty",
    "expr_len",
    "max_by",
    "min_by",
    "nan_max",
    "nan_min",
    "null_count",
    "product",
)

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
    *_EXTRA_REDUCTIONS,
)

_ROLLING = (
    "rolling_mean",
    "rolling_sum",
    "rolling_min",
    "rolling_max",
    "rolling_std",
)

_DISTINCT_MASKS = (
    "is_duplicated",
    "is_unique",
    "is_first_distinct",
    "is_last_distinct",
)

_ELEMENT_COLUMN = "$element"

_HORIZONTAL = (
    "sum_horizontal",
    "mean_horizontal",
    "min_horizontal",
    "max_horizontal",
    "all_horizontal",
    "any_horizontal",
    "concat_str",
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


class _Unset:
    """Distinguish omitted replacement arguments from a null value."""


_UNSET = _Unset()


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
        # Plain attributes also expose namespaces in Monty, which lacks properties.
        self.str = _Strings(op, args)
        self.dt = _Temporal(op, args)
        self.list = _Lists(op, args)
        self.struct = _Structs(op, args)

    def _binary(self, op: str, other: Expr | Scalar) -> Expr:
        """Build a binary node, wrapping scalar operands as literals."""
        return Expr(op, self, _into_expr(other, strings_as_columns=False))

    def __add__(self, other: Expr | Scalar) -> Expr:
        """Add numeric values or concatenate strings."""
        return self._binary("add", other)

    def __sub__(self, other: Expr | Scalar) -> Expr:
        """Build an expression that subtracts the right operand."""
        return self._binary("sub", other)

    def __mul__(self, other: Expr | Scalar) -> Expr:
        """Build a numeric multiplication expression."""
        return self._binary("mul", other)

    def __truediv__(self, other: Expr | Scalar) -> Expr:
        """Build a division expression with a floating-point result type."""
        return self._binary("div", other)

    def __floordiv__(self, other: Expr | Scalar) -> Expr:
        """Divide and round the quotient down."""
        return self._binary("floordiv", other)

    def __mod__(self, other: Expr | Scalar) -> Expr:
        """Calculate the remainder after floor division."""
        return self._binary("mod", other)

    # These operators build predicates for use in dataframe expressions.
    def __eq__(self, other: object) -> Expr:  # ty: ignore[invalid-method-override]
        """Build a row-wise == predicate, preserving nulls."""
        return self.eq(cast("Expr | Scalar", other))

    def __ne__(self, other: object) -> Expr:  # ty: ignore[invalid-method-override]
        """Build a row-wise != predicate, preserving nulls."""
        return self.ne(cast("Expr | Scalar", other))

    def __lt__(self, other: Expr | Scalar) -> Expr:
        """Build a row-wise < predicate, preserving nulls."""
        return self.lt(other)

    def __le__(self, other: Expr | Scalar) -> Expr:
        """Build a row-wise <= predicate, preserving nulls."""
        return self.le(other)

    def __gt__(self, other: Expr | Scalar) -> Expr:
        """Build a row-wise > predicate, preserving nulls."""
        return self.gt(other)

    def __ge__(self, other: Expr | Scalar) -> Expr:
        """Build a row-wise >= predicate, preserving nulls."""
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

    def eq_missing(self, other: Expr | Scalar) -> Expr:
        """Compare for equality, treating two nulls as equal."""
        return self._binary("eq_missing", other)

    def ne_missing(self, other: Expr | Scalar) -> Expr:
        """Compare for inequality, treating two nulls as equal."""
        return self._binary("ne_missing", other)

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

    def is_duplicated(self) -> Expr:
        """Mark every occurrence of each value that appears more than once."""
        return Expr("is_duplicated", self)

    def is_unique(self) -> Expr:
        """Mark values that occur exactly once, counting null as a value."""
        return Expr("is_unique", self)

    def is_first_distinct(self) -> Expr:
        """Mark the first occurrence of each distinct value."""
        return Expr("is_first_distinct", self)

    def is_last_distinct(self) -> Expr:
        """Mark the last occurrence of each distinct value."""
        return Expr("is_last_distinct", self)

    def value_counts(
        self,
        *,
        sort: bool = False,
        name: str | None = None,
        normalize: bool = False,
    ) -> Expr:
        """Return each distinct value and its count as a Struct."""
        return Expr(
            "value_counts",
            self,
            sort,
            None if name is None else _name(name),
            normalize,
        )

    def n_unique(self) -> Expr:
        """Count distinct values, including null as a value."""
        return Expr("n_unique", self)

    def __radd__(self, other: Scalar) -> Expr:
        """Add a literal on the left, preserving string order."""
        return lit(other).__add__(self)

    def __rsub__(self, other: Scalar) -> Expr:
        """Subtract each expression value from a literal."""
        return lit(other).__sub__(self)

    def __rmul__(self, other: Scalar) -> Expr:
        """Multiply a literal by each expression value."""
        return lit(other).__mul__(self)

    def __rtruediv__(self, other: Scalar) -> Expr:
        """Divide a literal by each expression value."""
        return lit(other).__truediv__(self)

    def __rfloordiv__(self, other: Scalar) -> Expr:
        """Divide a literal by each expression value and round down."""
        return lit(other).__floordiv__(self)

    def __rmod__(self, other: Scalar) -> Expr:
        """Take the remainder of a literal divided by each value."""
        return lit(other).__mod__(self)

    def approx_n_unique(self) -> Expr:
        """Count distinct values, including null.

        Piko computes the exact count.
        """
        return Expr("approx_n_unique", self)

    def arg_max(self) -> Expr:
        """Return the maximum's position within the group or input."""
        return Expr("arg_max", self)

    def arg_min(self) -> Expr:
        """Return the minimum's position within the group or input."""
        return Expr("arg_min", self)

    def bitwise_and(self) -> Expr:
        """Combine non-null values with bitwise AND."""
        return Expr("bitwise_and", self)

    def bitwise_or(self) -> Expr:
        """Combine non-null values with bitwise OR."""
        return Expr("bitwise_or", self)

    def bitwise_xor(self) -> Expr:
        """Combine non-null values with bitwise XOR."""
        return Expr("bitwise_xor", self)

    def has_nulls(self) -> Expr:
        """Return whether the input contains at least one null."""
        return Expr("has_nulls", self)

    def implode(self) -> Expr:
        """Collect the input values, including nulls, into a single list."""
        return Expr("implode", self)

    def is_empty(self) -> Expr:
        """Return whether the input contains zero values."""
        return Expr("is_empty", self)

    def len(self) -> Expr:
        """Count all input values, including nulls."""
        return Expr("expr_len", self)

    def max_by(self, by: str | Expr) -> Expr:
        """Return the value at the position of the largest key."""
        return Expr("max_by", self, _into_expr(by))

    def min_by(self, by: str | Expr) -> Expr:
        """Return the value at the position of the smallest key."""
        return Expr("min_by", self, _into_expr(by))

    def nan_max(self) -> Expr:
        """Return the maximum, propagating NaN if present."""
        return Expr("nan_max", self)

    def nan_min(self) -> Expr:
        """Return the minimum, propagating NaN if present."""
        return Expr("nan_min", self)

    def null_count(self) -> Expr:
        """Count null values in the current group or input."""
        return Expr("null_count", self)

    def product(self) -> Expr:
        """Multiply the non-null values together."""
        return Expr("product", self)

    def over(
        self,
        partition_by=None,
        *more,
        order_by=None,
        descending=False,
        nulls_last=False,
        mapping_strategy: Literal[
            "group_to_rows", "join", "explode"
        ] = "group_to_rows",
    ) -> Expr:
        """Evaluate per partition, optionally ordering rows within each.

        By default, map results back to the original rows. Use
        mapping_strategy="join" to attach lists of row results or "explode" to
        emit results in partition order.
        """
        keys = () if partition_by is None else _unpack((partition_by, *more))
        order = () if order_by is None else _unpack((order_by,))
        if not keys and not order:
            raise ValueError("over requires partition_by or order_by")
        if mapping_strategy not in ("group_to_rows", "join", "explode"):
            raise ValueError(
                f"unknown window mapping strategy {mapping_strategy!r}"
            )
        return Expr(
            "over",
            self,
            Expr("window_keys", *(_into_expr(key) for key in keys)),
            Expr("window_keys", *(_into_expr(key) for key in order)),
            descending,
            nulls_last,
            mapping_strategy,
        )

    def sort_by(self, by, *more, descending=False, nulls_last=False) -> Expr:
        """Reorder values by one or more keys.

        Set sort direction and null placement separately for each key.
        """
        keys = _unpack((by, *more))
        return Expr(
            "sort_values",
            self,
            *(_into_expr(key) for key in keys),
            descending,
            nulls_last,
        )

    def sort(
        self, *, descending: bool = False, nulls_last: bool = False
    ) -> Expr:
        """Sort this expression's values."""
        return Expr("sort", self, descending, nulls_last)

    def arg_sort(
        self, *, descending: bool = False, nulls_last: bool = False
    ) -> Expr:
        """Return the positions that would sort this expression."""
        return Expr("arg_sort", self, descending, nulls_last)

    def top_k(self, k: int | str | Expr = 5) -> Expr:
        """Select up to k largest values."""
        return Expr("extreme_values", self, _into_expr(k), True)

    def bottom_k(self, k: int | str | Expr = 5) -> Expr:
        """Select up to k smallest values."""
        return Expr("extreme_values", self, _into_expr(k), False)

    def _k_by(self, by, k, top, reverse) -> Expr:
        keys = _unpack((by,))
        return Expr(
            "extreme_by",
            self,
            _into_expr(k),
            Expr("sort_keys", *(_into_expr(key) for key in keys)),
            top,
            reverse,
        )

    def top_k_by(self, by, k: int | str | Expr = 5, *, reverse=False) -> Expr:
        """Select values by the k largest sort keys."""
        return self._k_by(by, k, True, reverse)

    def bottom_k_by(
        self, by, k: int | str | Expr = 5, *, reverse=False
    ) -> Expr:
        """Select values by the k smallest sort keys."""
        return self._k_by(by, k, False, reverse)

    def filter(self, *predicates, **constraints) -> Expr:
        """Keep values for which all predicates and constraints are true."""
        if not predicates and isinstance(constraints.get("predicate"), Expr):
            # Preserve the old keyword spelling for the expression argument.
            predicates = (constraints.pop("predicate"),)
        return Expr(
            "filter_values",
            self,
            _predicate_expr(predicates, constraints, "filter"),
        )

    def drop_nulls(self) -> Expr:
        """Remove null values, including within grouped aggregations."""
        return Expr("drop_nulls", self)

    def drop_nans(self) -> Expr:
        """Remove floating-point NaNs while retaining nulls."""
        return Expr("drop_nans", self)

    def gather(self, indices, *, null_on_oob: bool = False) -> Expr:
        """Gather values by a sequence of positions or an index expression."""
        from piko._series import Series

        if isinstance(indices, Series):
            source = tuple(indices._gather_indices())
        elif isinstance(indices, (list, tuple, range)):
            source = tuple(indices)
        else:
            source = _into_expr(indices)
        return Expr("gather", self, source, null_on_oob)

    def get(self, index: int | Expr, *, null_on_oob: bool = False) -> Expr:
        """Take one position as a scalar in each partition."""
        return Expr("get", self, _into_expr(index), null_on_oob)

    def gather_every(self, n: int, offset: int = 0) -> Expr:
        """Take every nth value starting at offset."""
        return Expr("gather_every", self, _stride(n, offset))

    def is_in(self, other, *, nulls_equal: bool = False) -> Expr:
        """Test membership in a collection, Series, or list supplied per row.

        Set nulls_equal=True to treat null as a searchable value.
        """
        from piko._series import Series

        if not isinstance(other, (str, Expr, Series)):
            other = list(other)
        return Expr("is_in", self, _into_expr(other), nulls_equal)

    def is_between(self, lower_bound, upper_bound, closed="both") -> Expr:
        """Test for membership in a range, including both ends by default.

        Use closed="left", "right", or "none" to change endpoint inclusion.
        Wrap literal text bounds in lit().
        """
        if closed not in ("both", "left", "right", "none"):
            raise ValueError("invalid closed interval")
        return Expr(
            "is_between",
            self,
            _into_expr(lower_bound),
            _into_expr(upper_bound),
            closed,
        )

    def fill_null(
        self,
        value: Scalar | Expr | _Unset = _UNSET,
        strategy: str | None = None,
        limit: int | None = None,
    ) -> Expr:
        """Replace nulls with a value or use a fill strategy.

        For forward and backward fills, limit applies to each consecutive run
        of nulls.
        """
        if strategy is None:
            if value is _UNSET:
                raise ValueError("fill_null requires a value or a strategy")
            if limit is not None:
                raise ValueError(
                    "fill_null limit requires a forward or backward strategy"
                )
            return Expr(
                "fill_null", self, _into_expr(value, strings_as_columns=False)
            )
        if value is not _UNSET and value is not None:
            raise ValueError("fill_null takes either a value or a strategy")
        if strategy not in (
            "forward",
            "backward",
            "min",
            "max",
            "mean",
            "zero",
            "one",
        ):
            raise ValueError(f"unknown fill_null strategy {strategy!r}")
        if limit is not None:
            if strategy not in ("forward", "backward"):
                raise ValueError(
                    "fill_null limit requires a forward or backward strategy"
                )
            if type(limit) is not int or limit < 0:
                raise ValueError(
                    "fill_null limit must be a non-negative integer"
                )
        return Expr("fill_strategy", self, strategy, limit)

    def forward_fill(self, limit: int | None = None) -> Expr:
        """Fill each null run from the preceding value, up to limit rows."""
        return self.fill_null(strategy="forward", limit=limit)

    def backward_fill(self, limit: int | None = None) -> Expr:
        """Fill each null run from the following value, up to limit rows."""
        return self.fill_null(strategy="backward", limit=limit)

    def replace(self, old, new=_UNSET) -> Expr:
        """Replace values using a mapping or paired keys and replacements.

        Preserve the original dtype and leave unmatched values unchanged.
        """
        return _replace_expr(self, old, new, False, _UNSET, None)

    def replace_strict(
        self,
        old,
        new=_UNSET,
        *,
        default=_UNSET,
        return_dtype: str | None = None,
    ) -> Expr:
        """Replace values, optionally changing the result dtype.

        Unmatched non-null values raise an error unless a default is supplied.
        Include a None key to replace nulls.
        """
        return _replace_expr(self, old, new, True, default, return_dtype)

    def interpolate(self, method: str = "linear") -> Expr:
        """Fill gaps between observations using linear or nearest interpolation."""
        if method not in ("linear", "nearest"):
            raise ValueError(
                "interpolate method must be 'linear' or 'nearest'"
            )
        return Expr("interpolate", self, method)

    def interpolate_by(self, by: str | Expr) -> Expr:
        """Interpolate numeric values on nonuniform coordinates."""
        return Expr("interpolate_by", self, _into_expr(by))

    def fill_nan(self, value: Scalar | Expr) -> Expr:
        """Replace floating-point NaNs without filling nulls."""
        return Expr(
            "fill_nan", self, _into_expr(value, strings_as_columns=False)
        )

    def is_nan(self) -> Expr:
        """Test each value for NaN, preserving nulls."""
        return Expr("is_nan", self)

    def is_not_null(self) -> Expr:
        """Mark non-null values, including floating-point NaNs."""
        return ~self.is_null()

    def cast(self, dtype: str, *, strict: bool = True) -> Expr:
        """Convert values to the given dtype, preserving nulls.

        Set strict=False to turn failed conversions into nulls.
        """
        return Expr("cast", self, dtype, strict)

    def abs(self) -> Expr:
        """Return the absolute value of each non-null number."""
        return Expr("abs", self)

    def round(self, decimals: int = 0) -> Expr:
        """Round to the given decimal places.

        Negative places round to tens, hundreds, and so on.
        """
        return Expr("round", self, decimals)

    def clip(self, lower_bound=None, upper_bound=None) -> Expr:
        """Clamp values to the supplied lower and upper bounds."""
        return Expr(
            "clip", self, _into_expr(lower_bound), _into_expr(upper_bound)
        )

    def shift(self, n: int = 1, *, fill_value=None) -> Expr:
        """Move values by n rows and fill vacated positions with fill_value.

        Positive offsets move values down and negative offsets move them up.
        """
        return Expr(
            "shift", self, n, _into_expr(fill_value, strings_as_columns=False)
        )

    def diff(self, n: int | Expr = 1, null_behavior: str = "ignore") -> Expr:
        """Subtract the value at a signed row offset."""
        if null_behavior not in ("ignore", "drop"):
            raise ValueError("diff null_behavior must be 'ignore' or 'drop'")
        return Expr("diff", self, _into_expr(n), null_behavior)

    def pct_change(self, n: int | Expr = 1) -> Expr:
        """Return the relative change from the value at a signed row offset."""
        return Expr("pct_change", self, _into_expr(n))

    def cum_sum(self, *, reverse: bool = False) -> Expr:
        """Accumulate sums across non-null values, leaving nulls in place.

        Use reverse=True to accumulate from the end.
        """
        return Expr("cum_sum", self, reverse)

    def rank(
        self, method: str = "average", *, descending: bool = False
    ) -> Expr:
        """Assign ranks to non-null values, averaging tied ranks by default."""
        return Expr("rank", self, method, descending)

    def _rolling(
        self,
        op: str,
        window_size: int,
        min_samples: int | None,
        center: bool,
        ddof: int = 1,
    ) -> Expr:
        if type(window_size) is not int or window_size < 1:
            raise ValueError("rolling window_size must be a positive integer")
        minimum = window_size if min_samples is None else min_samples
        if type(minimum) is not int or not 0 <= minimum <= window_size:
            raise ValueError(
                "rolling min_samples must be between zero and window_size"
            )
        if not isinstance(center, bool):
            raise TypeError("rolling center must be a bool")
        return Expr(op, self, window_size, minimum, center, ddof)

    def rolling_mean(
        self,
        window_size: int,
        *,
        min_samples: int | None = None,
        center: bool = False,
    ) -> Expr:
        """Compute the mean over a fixed row window, trailing by default.

        Set min_samples to allow fewer non-null observations than the window
        size. Use center=True to center the window on the current row.
        """
        return self._rolling("rolling_mean", window_size, min_samples, center)

    def rolling_sum(
        self,
        window_size: int,
        *,
        min_samples: int | None = None,
        center: bool = False,
    ) -> Expr:
        """Sum non-null values over a fixed row window, trailing by default.

        Set min_samples to allow fewer non-null observations than the window
        size. Use center=True to center the window on the current row.
        """
        return self._rolling("rolling_sum", window_size, min_samples, center)

    def rolling_min(
        self,
        window_size: int,
        *,
        min_samples: int | None = None,
        center: bool = False,
    ) -> Expr:
        """Find the minimum over a fixed row window, propagating NaNs.

        The window ends at the current row unless centered. Nulls do not count
        toward min_samples, which defaults to the window size.
        """
        return self._rolling("rolling_min", window_size, min_samples, center)

    def rolling_max(
        self,
        window_size: int,
        *,
        min_samples: int | None = None,
        center: bool = False,
    ) -> Expr:
        """Find the maximum over a fixed row window, propagating NaNs.

        The window ends at the current row unless centered. Nulls do not count
        toward min_samples, which defaults to the window size.
        """
        return self._rolling("rolling_max", window_size, min_samples, center)

    def rolling_std(
        self,
        window_size: int,
        *,
        min_samples: int | None = None,
        center: bool = False,
        ddof: int = 1,
    ) -> Expr:
        """Compute the rolling standard deviation with divisor N - ddof.

        N counts non-null values. Return null if N is at most ddof or below
        min_samples, which defaults to the window size.
        """
        return self._rolling(
            "rolling_std", window_size, min_samples, center, _ddof_arg(ddof)
        )

    def exclude(self, *names) -> Expr:
        """Exclude names or anchored patterns during column expansion."""
        return Expr("exclude", self, *_unpack(names))


def _unpack(items):
    if items and isinstance(items[0], (list, tuple)) and not items[1:]:
        return tuple(items[0])
    return items


def _into_expr(value, *, strings_as_columns=True) -> Expr:
    if isinstance(value, Expr):
        return value
    if isinstance(value, str) and strings_as_columns:
        return _column(value)
    return lit(value)


def _replacement_operand(value) -> Expr:
    if isinstance(value, (list, tuple)):
        return Expr("replace_sequence", tuple(value))
    return _into_expr(value, strings_as_columns=False)


def _replace_expr(source, old, new, strict, default, return_dtype) -> Expr:
    if isinstance(old, dict):
        if new is not _UNSET:
            raise TypeError(
                "replace takes either a mapping or old and new values"
            )
        old, new = tuple(old), tuple(old.values())
    elif new is _UNSET:
        raise TypeError(
            "replace requires new values when old is not a mapping"
        )
    return Expr(
        "replace",
        source,
        _replacement_operand(old),
        _replacement_operand(new),
        _into_expr(
            None if default is _UNSET else default, strings_as_columns=False
        ),
        strict,
        default is not _UNSET,
        return_dtype,
    )


def coalesce(*exprs) -> Expr:
    """Take the first non-null value in each row, from left to right.

    Strings refer to columns. Wrap literal text in lit().
    """
    args = _unpack(exprs)
    if not args:
        raise ValueError("coalesce requires at least one expression")
    return Expr("coalesce", *(_into_expr(arg) for arg in args))


def concat_list(*exprs) -> Expr:
    """Concatenate lists and scalar values into a list per row."""
    args = _unpack(exprs)
    if not args:
        raise ValueError("concat_list requires at least one expression")
    return Expr("concat_list", *(_into_expr(arg) for arg in args))


def _horizontal(op: str, exprs, options=None) -> Expr:
    args = _unpack(exprs)
    if not args:
        raise ValueError(f"{op} requires at least one expression")
    return Expr(
        op,
        *(_into_expr(arg) for arg in args),
        options,
    )


def sum_horizontal(*exprs, ignore_nulls: bool = True) -> Expr:
    """Add the selected values in each row."""
    return _horizontal(
        "sum_horizontal", exprs, _ignore_nulls_flag(ignore_nulls)
    )


def mean_horizontal(*exprs, ignore_nulls: bool = True) -> Expr:
    """Average the selected numeric values in each row."""
    return _horizontal(
        "mean_horizontal", exprs, _ignore_nulls_flag(ignore_nulls)
    )


def min_horizontal(*exprs) -> Expr:
    """Take the smallest non-null value in each row."""
    return _horizontal("min_horizontal", exprs)


def max_horizontal(*exprs) -> Expr:
    """Take the largest non-null value in each row."""
    return _horizontal("max_horizontal", exprs)


def all_horizontal(*exprs) -> Expr:
    """Test whether all selected values in a row are true."""
    return _horizontal("all_horizontal", exprs)


def any_horizontal(*exprs) -> Expr:
    """Test whether any selected value in a row is true."""
    return _horizontal("any_horizontal", exprs)


def concat_str(
    *exprs, separator: str = "", ignore_nulls: bool = False
) -> Expr:
    """Cast selected values to strings and join them in each row."""
    if not isinstance(separator, str):
        raise TypeError("separator must be a string")
    return _horizontal(
        "concat_str", exprs, (separator, _ignore_nulls_flag(ignore_nulls))
    )


def struct(*exprs, **named_exprs) -> Expr:
    """Combine the selected expressions as fields of a single Struct."""
    args = [_into_expr(value) for value in _unpack(exprs)]
    args.extend(
        _into_expr(value).alias(name) for name, value in named_exprs.items()
    )
    if not args:
        raise ValueError("struct requires at least one field")
    return Expr("struct_pack", *args)


def _predicate_expr(predicates, constraints, operation) -> Expr:
    tests = [_into_expr(value) for value in _unpack(predicates)]
    tests.extend(
        _column(name).eq(_into_expr(value, strings_as_columns=False))
        for name, value in constraints.items()
    )
    if not tests:
        raise ValueError(f"{operation} requires at least one predicate")

    combined = tests[0]
    for test in tests[1:]:
        combined = Expr("and", combined, test)
    return combined


def _conditional(branches, fallback: Expr) -> Expr:
    # Nest the branches so that the first matching predicate supplies the value.
    for predicate, value in reversed(branches):
        fallback = Expr("when", predicate, value, fallback)
    return fallback


class _When:
    """A condition awaiting the value to use for matching rows."""

    def __init__(self, branches, predicate):
        """Record the earlier branches and the new condition."""
        self._branches = branches
        self._predicate = predicate

    def then(self, value):
        """Supply the result for matching rows. Use lit() for literal text."""
        return _Then((*self._branches, (self._predicate, _into_expr(value))))


class _Then(Expr):
    """A conditional expression that defaults to null for unmatched rows."""

    def __init__(self, branches):
        """Build a conditional expression with a null fallback."""
        self._branches = branches
        expr = _conditional(branches, lit(None))
        Expr.__init__(self, expr._op, *expr._args)

    def when(self, *predicates, **constraints):
        """Add a condition for rows that matched no earlier branch."""
        return _When(
            self._branches, _predicate_expr(predicates, constraints, "when")
        )

    def otherwise(self, value):
        """Supply the fallback for unmatched rows.

        Bare strings refer to columns.
        """
        return _conditional(self._branches, _into_expr(value))


def when(*predicates, **constraints) -> _When:
    """Start a conditional expression with predicates combined by AND."""
    if (
        not predicates
        and tuple(constraints) == ("predicate",)
        and isinstance(constraints["predicate"], Expr)
    ):
        # Preserve the legacy expression argument. Scalars constrain the column.
        predicates = (constraints.pop("predicate"),)
    return _When((), _predicate_expr(predicates, constraints, "when"))


class _Namespace:
    def __init__(self, op, args):
        self._op = op
        self._args = args

    def _operand(self):
        return Expr(self._op, *self._args)


class _Strings(_Namespace):
    """String operations available through Expr.str."""

    def to_lowercase(self) -> Expr:
        """Convert each string to lowercase."""
        return Expr("str_to_lowercase", self._operand())

    def to_uppercase(self) -> Expr:
        """Convert each string to uppercase."""
        return Expr("str_to_uppercase", self._operand())

    def strip_chars(self, characters=None) -> Expr:
        """Strip the given characters or whitespace from both ends."""
        return Expr("str_strip_chars", self._operand(), characters)

    def contains(self, pattern, *, literal=False) -> Expr:
        """Search for a regex or, with literal=True, a substring."""
        return Expr("str_contains", self._operand(), pattern, literal)

    def starts_with(self, prefix) -> Expr:
        """Test whether each string starts with the given prefix."""
        return Expr("str_starts_with", self._operand(), prefix)

    def ends_with(self, suffix) -> Expr:
        """Test whether each string ends with the given suffix."""
        return Expr("str_ends_with", self._operand(), suffix)

    def len_chars(self) -> Expr:
        """Count Unicode characters in each string."""
        return Expr("str_len_chars", self._operand())

    def replace_all(self, pattern, value, *, literal=False) -> Expr:
        """Replace all regex matches or use literal=True for plain text."""
        return Expr(
            "str_replace_all", self._operand(), pattern, value, literal
        )

    def split(self, by) -> Expr:
        """Split each string into a list.

        An empty separator splits it into characters.
        """
        return Expr("str_split", self._operand(), by)

    def to_date(self, format=None, *, strict=True) -> Expr:
        """Parse dates using ISO syntax or a format string.

        Use strict=False to return null on failure.
        """
        return Expr("str_to_date", self._operand(), format, strict)

    def to_datetime(self, format=None, *, strict=True) -> Expr:
        """Parse timestamps using ISO syntax or a format string.

        Use strict=False to return null on failure.
        """
        return Expr("str_to_datetime", self._operand(), format, strict)


class _Temporal(_Namespace):
    """Date and time operations available through Expr.dt."""

    def year(self) -> Expr:
        """Extract the calendar year."""
        return Expr("dt_year", self._operand())

    def month(self) -> Expr:
        """Extract the month number from 1 through 12."""
        return Expr("dt_month", self._operand())

    def day(self) -> Expr:
        """Extract the day of the month, starting at 1."""
        return Expr("dt_day", self._operand())

    def hour(self) -> Expr:
        """Extract the hour of the day from 0 through 23."""
        return Expr("dt_hour", self._operand())

    def minute(self) -> Expr:
        """Extract the minute component of each timestamp."""
        return Expr("dt_minute", self._operand())

    def second(self) -> Expr:
        """Extract the whole-second component of each timestamp."""
        return Expr("dt_second", self._operand())

    def date(self) -> Expr:
        """Extract the calendar date, discarding the time of day."""
        return Expr("dt_date", self._operand())

    def truncate(self, every) -> Expr:
        """Round dates and datetimes down to the start of a calendar bucket."""
        return Expr("dt_truncate", self._operand(), every)

    def weekday(self) -> Expr:
        """Return the ISO weekday, from 1 for Monday to 7 for Sunday."""
        return Expr("dt_weekday", self._operand())


class _Structs(_Namespace):
    """Field selection for struct expressions through Expr.struct."""

    def field(self, name: str) -> Expr:
        """Read a named field, preserving the field type and the parent nulls."""
        return Expr("struct_field", self._operand(), _name(name))


class _Lists(_Namespace):
    """Operations on each list in a column through Expr.list."""

    def eval(self, expr: Expr) -> Expr:
        """Evaluate an expression inside each list with values from its row."""
        if not isinstance(expr, Expr):
            raise TypeError("list.eval expects an expression")
        # Expand the body in the list's schema. Nested lists inherit row bindings.
        return Expr("list_eval", self._operand(), (expr, {}))

    def filter(self, predicate: Expr) -> Expr:
        """Keep items that match a predicate on the element and its row."""
        return self.eval(element().filter(predicate))

    def len(self) -> Expr:
        """Count elements in each list, including null elements."""
        return Expr("list_len", self._operand())

    def contains(self, item, *, nulls_equal=True) -> Expr:
        """Test whether each list contains the item.

        Strings are literal values.

        Use an expression to search for a different value in each row.
        """
        return Expr(
            "list_contains",
            self._operand(),
            _into_expr(item, strings_as_columns=False),
            nulls_equal,
        )

    def get(self, index, *, null_on_oob=False) -> Expr:
        """Select an element by position in each list.

        Negative indices count from the end.

        With null_on_oob=True, out-of-bounds positions return null.
        """
        return Expr(
            "list_get", self._operand(), _into_expr(index), null_on_oob
        )

    def concat(self, other) -> Expr:
        """Append lists or scalars to each list, propagating null lists."""
        if isinstance(other, (list, tuple)) and all(
            isinstance(value, (str, Expr)) for value in other
        ):
            return concat_list(self._operand(), *other)
        return concat_list(self._operand(), other)

    def slice(self, offset, length=None) -> Expr:
        """Take a slice of each list. Offset and length may vary by row."""
        return Expr(
            "list_slice",
            self._operand(),
            _into_expr(offset),
            _into_expr(length),
        )

    def head(self, n=5) -> Expr:
        """Take the first n elements of each list."""
        return self.slice(0, n)

    def tail(self, n=5) -> Expr:
        """Take the last n elements of each list."""
        length = _into_expr(n)
        return self.slice(lit(0) - length, length)

    def first(self) -> Expr:
        """Return the first element of each list, or null for an empty list."""
        return Expr("list_first", self._operand())

    def last(self) -> Expr:
        """Return the last element of each list, or null for an empty list."""
        return Expr("list_last", self._operand())

    def sum(self) -> Expr:
        """Sum the non-null elements of each list."""
        return Expr("list_sum", self._operand())

    def min(self) -> Expr:
        """Return the smallest non-null value in each list.

        Prefer numbers over NaNs. An empty or all-null list yields null.
        """
        return Expr("list_min", self._operand())

    def max(self) -> Expr:
        """Return the largest non-null value in each list.

        Prefer numbers over NaNs. An empty or all-null list yields null.
        """
        return Expr("list_max", self._operand())


def _column(name: str) -> Expr:
    """Reference an exact name, including a column literally named "*"."""
    return Expr("col", _name(name))


def col(name: str | list[str] | tuple[str, ...], *more_names: str) -> Expr:
    """Select one or more columns by name, or all columns with "*"."""
    names = tuple(
        dict.fromkeys(_name(value) for value in _unpack((name, *more_names)))
    )
    if "*" in names:
        return Expr("selector", "all")
    if names and not names[1:]:
        return _column(names[0])
    return Expr("selector", "names", *names)


def element() -> Expr:
    """Reference the current element inside a list expression."""
    return _column(_ELEMENT_COLUMN)


def lit(value: Value, dtype: str | None = None) -> Expr:
    """Build a typed literal expression or embed the values of a Series."""
    from piko._series import Series

    if isinstance(value, Series):
        if dtype is not None:
            value = value.cast(dtype)
        return Expr(
            "materialized", value.name or "literal", value.dtype, value._values
        )
    if dtype is None:
        if not isinstance(value, (list, tuple, dict)):
            return Expr("lit", value)
        dtype, values = _input_column("literal", [value])
        return Expr("lit", values[0], dtype)

    if not _valid_dtype(dtype):
        raise ValueError(f"unknown dtype {dtype!r}")
    from piko._values import _cast

    return Expr("lit", _cast(value, dtype), dtype)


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


def _validate_group_quantiles(expr: Expr) -> None:
    if _contains_op(expr, ("quantile_list",)):
        raise TypeError("grouped quantile requires a scalar fraction")


def _output_name(expr: Expr) -> str:
    """Resolve the leftmost operand's name, unless an alias supplies one."""
    if expr._op in ("col", "materialized"):
        return cast(str, expr._args[0])
    if expr._op in ("alias", "struct_field"):
        return cast(str, expr._args[1])
    if expr._op == "lit":
        return "literal"
    if expr._op == "len":
        return "len"
    if expr._op == "when":
        return _output_name(cast(Expr, expr._args[1]))
    return _output_name(cast(Expr, expr._args[0]))
