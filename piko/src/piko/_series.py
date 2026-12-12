"""Eager, typed columns with Python value access."""

from itertools import compress, repeat
from typing import Iterator  # noqa: UP035

import piko
from piko._equality import _equal_columns
from piko._eval import _eager_column
from piko._expr import _UNSET, Expr, _column
from piko._positions import (
    _gather_positions,
    _gather_values,
    _position,
    _stride,
)
from piko._schema import (
    _INTEGERS,
    Boolean,
    Cell,
    Scalar,
    Value,
    _export_cell,
    _export_values,
    _input_column,
    _literal_operand,
    _name,
    _valid_dtype,
)
from piko._stats import _column_distinct_mask, _value_counts
from piko._vector import evaluate


def _indices(
    key: Series | int | slice | range | list[int] | tuple[int, ...], size: int
) -> list[int] | range:
    if isinstance(key, Series):
        key = key._values
    if type(key) is int:
        return [_position(key, size)]
    if isinstance(key, slice):
        return range(size)[key]
    if isinstance(key, (list, tuple, range)):
        return [_position(i, size) for i in key]
    raise TypeError("expected an index, slice, or sequence of indices")


def _is_array(value):
    # Accept both piko.np and NumPy without importing either for list inputs.
    return (
        hasattr(value, "ndim")
        and hasattr(value, "tolist")
        and hasattr(value, "dtype")
    )


class Series:
    """An eager one-dimensional column with one dtype and optional null values."""

    def __init__(
        self,
        name: str | list[Value] | tuple[Value, ...] | range | None = None,
        values: list[Value] | tuple[Value, ...] | range | None = None,
        dtype: str | None = None,
        *,
        strict: bool = True,
    ) -> None:
        """Build a column from values, optionally supplying a name and dtype.

        Pass values alone for an unnamed column. With an explicit dtype,
        strict=False turns failed conversions into nulls.
        """
        if values is None and (
            isinstance(name, (list, tuple, range)) or _is_array(name)
        ):
            values, name = name, None
        if name is not None and not isinstance(name, str):
            raise TypeError("series name must be a string")
        self.name = "" if name is None else name
        if values is None:
            values = []
        if _is_array(values):
            source_dtype, values = piko._np()._series_input(values)
            if dtype is None:
                self._set_column(source_dtype, values)
                return
        if not isinstance(values, (list, tuple, range)):
            raise TypeError("series values must be a list, tuple, or range")

        if dtype is None:
            self._set_column(*_input_column(self.name, values))
            return
        if not _valid_dtype(dtype):
            raise ValueError(f"unknown dtype {dtype!r}")

        from piko._values import _cast

        cells = [_cast(value, dtype, strict=strict) for value in values]
        self._set_column(dtype, cells)

    def _set_column(self, dtype: str, values: list[Cell]) -> None:
        self.dtype, self._values = dtype, values
        self.struct = _SeriesStruct(self.name, dtype, values)

    def __len__(self) -> int:
        """Count all positions, including nulls."""
        return len(self._values)

    def __repr__(self) -> str:
        """Show the name, Python values, and dtype of the Series."""
        return (
            f"Series({self.name!r}, {self.to_list()!r}, dtype={self.dtype!r})"
        )

    def __iter__(self) -> Iterator[Value]:
        """Yield Python values in order, copying nested values."""
        return iter(_export_values(self.dtype, self._values))

    def __getitem__(self, key):
        """Return one value by position or a Series for a slice or gather."""
        if type(key) is int:
            return _export_cell(self._values[_position(key, self.len())])
        return self.gather(key)

    def _gather_indices(self):
        if self.dtype not in _INTEGERS:
            raise TypeError("gather requires integer indices")
        return self._values

    def gather(self, indices, *, null_on_oob: bool = False) -> Series:
        """Return values selected by position, keeping the dtype."""
        if isinstance(indices, (Expr, str)):
            return (
                self.to_frame()
                .gather(indices, null_on_oob=null_on_oob)
                .to_series()
                .alias(self.name)
            )
        if isinstance(indices, Series):
            indices = indices._gather_indices()
        rows = _gather_positions(indices, self.len(), null_on_oob)
        return _series(
            self.name, self.dtype, _gather_values(self._values, rows)
        )

    def gather_every(self, n: int, offset: int = 0) -> Series:
        """Take every nth value starting at offset."""
        return _series(self.name, self.dtype, self._values[_stride(n, offset)])

    def sort(
        self, *, descending: bool = False, nulls_last: bool = False
    ) -> Series:
        """Return a sorted Series with nulls first unless nulls_last=True."""
        return self._transform(
            _column("value").sort(descending=descending, nulls_last=nulls_last)
        )

    def arg_sort(
        self, *, descending: bool = False, nulls_last: bool = False
    ) -> Series:
        """Return the positions that would put the values in sorted order."""
        return self._transform(
            _column("value").arg_sort(
                descending=descending, nulls_last=nulls_last
            )
        )

    def top_k(self, k: int = 5) -> Series:
        """Select up to k largest values, preferring non-null values."""
        return self._transform(_column("value").top_k(k))

    def bottom_k(self, k: int = 5) -> Series:
        """Select up to k smallest values, preferring non-null values."""
        return self._transform(_column("value").bottom_k(k))

    def item(self, index: int | None = None) -> Value:
        """Return the value at index.

        Omit the index only for a one-element Series.
        """
        if index is None:
            if self.len() != 1:
                raise ValueError(
                    "item() without an index requires one element"
                )
            index = 0
        return self[index]

    def to_list(self) -> list[Value]:
        """Return a Python list, copying nested lists and structs."""
        return list(self)

    def to_numpy(self, *, dtype=None):
        """Return an independent one-dimensional piko.np array."""
        return piko._np()._export([self], (self.len(),), dtype)

    def to_frame(self, name: str | None = None):
        """Return a one-column frame.

        An unnamed Series defaults to the column name "column_0".
        """
        from piko._frame import _frame

        column = (self.name or "column_0") if name is None else _name(name)
        return _frame({column: self._values}, {column: self.dtype}, self.len())

    def rename(self, name: str) -> Series:
        """Return a Series with the supplied name and unchanged values."""
        if not isinstance(name, str):
            raise TypeError("series name must be a string")
        return _series(name, self.dtype, self._values)

    def alias(self, name: str) -> Series:
        """Return a renamed Series for use in a projection."""
        return self.rename(name)

    def equals(
        self,
        other: Series,
        *,
        check_dtypes: bool = False,
        check_names: bool = False,
        null_equal: bool = True,
    ) -> bool:
        """Check whether another Series holds the same values in order."""
        if not isinstance(other, Series):
            raise TypeError("Series.equals requires another Series")
        if any(
            type(flag) is not bool
            for flag in (check_dtypes, check_names, null_equal)
        ):
            raise TypeError("Series.equals options must be booleans")
        if check_dtypes and self.dtype != other.dtype:
            return False
        if check_names and self.name != other.name:
            return False
        return _equal_columns(
            self._values, other._values, self.dtype, other.dtype, null_equal
        )

    def _evaluate(self, op: str, *args):
        return self._evaluate_expr(Expr(op, _column("value"), *args))

    def _evaluate_expr(self, expr):
        name = self.name or "value"
        return evaluate(
            expr,
            {"value": self._values, name: self._values},
            {"value": self.dtype, name: self.dtype},
            self.len(),
        )

    def _transform(self, expr) -> Series:
        dtype, values, _ = self._evaluate_expr(expr)
        return _series(self.name, dtype, values)

    def fill_null(
        self,
        value=_UNSET,
        strategy: str | None = None,
        limit: int | None = None,
    ) -> Series:
        """Replace nulls with a value or use a fill strategy.

        For forward and backward fills, limit applies to each consecutive run
        of nulls.
        """
        return self._transform(
            _column("value").fill_null(value, strategy, limit)
        )

    def fill_nan(self, value: Scalar | Expr) -> Series:
        """Replace floating-point NaNs without filling nulls."""
        return self._transform(_column("value").fill_nan(value))

    def drop_nulls(self) -> Series:
        """Remove nulls while retaining floating-point NaNs."""
        return self._transform(_column("value").drop_nulls())

    def drop_nans(self) -> Series:
        """Remove floating-point NaNs while retaining nulls."""
        return self._transform(_column("value").drop_nans())

    def forward_fill(self, limit: int | None = None) -> Series:
        """Fill each null run from the preceding value, up to limit rows."""
        return self.fill_null(strategy="forward", limit=limit)

    def backward_fill(self, limit: int | None = None) -> Series:
        """Fill each null run from the following value, up to limit rows."""
        return self.fill_null(strategy="backward", limit=limit)

    def interpolate(self, method: str = "linear") -> Series:
        """Fill interior gaps by linear or nearest interpolation."""
        return self._transform(_column("value").interpolate(method))

    def interpolate_by(self, by: Series) -> Series:
        """Linearly interpolate gaps using the supplied coordinates."""
        if not isinstance(by, Series):
            raise TypeError("interpolate_by expects a Series of coordinates")
        from piko._interpolate import _interpolate_values

        return _series(
            self.name,
            *_interpolate_values(
                self.dtype,
                self._values,
                coordinates=by._values,
                coordinate_dtype=by.dtype,
            ),
        )

    def replace(self, old, new=_UNSET) -> Series:
        """Replace values using a mapping or paired keys and replacements.

        Preserve the original dtype and leave unmatched values unchanged.
        """
        return self._transform(_column("value").replace(old, new))

    def replace_strict(
        self,
        old,
        new=_UNSET,
        *,
        default=_UNSET,
        return_dtype: str | None = None,
    ) -> Series:
        """Replace values, optionally changing the result dtype.

        Unmatched non-null values raise an error unless a default is supplied.
        Include a None key to replace nulls.
        """
        return self._transform(
            _column("value").replace_strict(
                old, new, default=default, return_dtype=return_dtype
            )
        )

    def diff(self, n: int | Expr = 1, null_behavior: str = "ignore") -> Series:
        """Subtract the value n positions earlier. A negative n looks ahead.

        With null_behavior="drop", omit positions without a partner. Nulls in a
        pair produce a null difference.
        """
        return self._transform(_column("value").diff(n, null_behavior))

    def pct_change(self, n: int | Expr = 1) -> Series:
        """Return the change divided by the value n positions earlier.

        A null at either position produces a null result.
        """
        return self._transform(_column("value").pct_change(n))

    def rolling_mean(
        self,
        window_size: int,
        *,
        min_samples: int | None = None,
        center: bool = False,
    ) -> Series:
        """Compute the mean over a fixed row window, trailing by default.

        Set min_samples to allow fewer non-null observations than the window
        size. Use center=True to center the window on the current row.
        """
        return self._transform(
            _column("value").rolling_mean(
                window_size, min_samples=min_samples, center=center
            )
        )

    def rolling_sum(
        self,
        window_size: int,
        *,
        min_samples: int | None = None,
        center: bool = False,
    ) -> Series:
        """Sum non-null values over a fixed row window, trailing by default.

        Set min_samples to allow fewer non-null observations than the window
        size. Use center=True to center the window on the current row.
        """
        return self._transform(
            _column("value").rolling_sum(
                window_size, min_samples=min_samples, center=center
            )
        )

    def rolling_min(
        self,
        window_size: int,
        *,
        min_samples: int | None = None,
        center: bool = False,
    ) -> Series:
        """Find the minimum over a fixed row window, propagating NaNs.

        The window ends at the current row unless centered. Nulls do not count
        toward min_samples, which defaults to the window size.
        """
        return self._transform(
            _column("value").rolling_min(
                window_size, min_samples=min_samples, center=center
            )
        )

    def rolling_max(
        self,
        window_size: int,
        *,
        min_samples: int | None = None,
        center: bool = False,
    ) -> Series:
        """Find the maximum over a fixed row window, propagating NaNs.

        The window ends at the current row unless centered. Nulls do not count
        toward min_samples, which defaults to the window size.
        """
        return self._transform(
            _column("value").rolling_max(
                window_size, min_samples=min_samples, center=center
            )
        )

    def rolling_std(
        self,
        window_size: int,
        *,
        min_samples: int | None = None,
        center: bool = False,
        ddof: int = 1,
    ) -> Series:
        """Compute the rolling standard deviation with divisor N - ddof.

        N counts non-null values. Return null if N is at most ddof or below
        min_samples, which defaults to the window size.
        """
        return self._transform(
            _column("value").rolling_std(
                window_size, min_samples=min_samples, center=center, ddof=ddof
            )
        )

    def cast(self, dtype: str, *, strict: bool = True) -> Series:
        """Convert values to the given dtype, preserving nulls.

        Set strict=False to turn failed conversions into nulls.
        """
        target, values, _ = self._evaluate("cast", dtype, strict)
        return _series(self.name, target, values)

    def _reduce(self, op: str, *args) -> Value:
        _, values, _ = self._evaluate(op, *args)
        return _export_cell(values[0])

    def sum(self) -> Scalar:
        """Sum non-null values. All-null numeric columns yield zero."""
        return self._reduce("sum")

    def mean(self) -> Scalar:
        """Average the non-null values, or return None if there are none."""
        return self._reduce("mean")

    def min(self) -> Value:
        """Return the smallest non-null value, or None if there are none."""
        return self._reduce("min")

    def max(self) -> Value:
        """Return the largest non-null value, or None if there are none."""
        return self._reduce("max")

    def median(self) -> Scalar:
        """Return the median of non-null values, or None if there are none."""
        return self._reduce("median")

    def count(self) -> int:
        """Count non-null values in the Series."""
        return self._reduce("count")

    def null_count(self) -> int:
        """Count null values in the Series."""
        return self._reduce("null_count")

    def len(self) -> int:
        """Return the number of values, including nulls."""
        return len(self._values)

    def _distinct_mask(self, operation: str) -> Series:
        return _series(
            self.name,
            *_column_distinct_mask(self.dtype, self._values, operation),
        )

    def is_duplicated(self) -> Series:
        """Mark every occurrence of each value that appears more than once."""
        return self._distinct_mask("is_duplicated")

    def is_unique(self) -> Series:
        """Mark values that occur exactly once, counting null as a value."""
        return self._distinct_mask("is_unique")

    def is_first_distinct(self) -> Series:
        """Mark the first occurrence of each distinct value."""
        return self._distinct_mask("is_first_distinct")

    def is_last_distinct(self) -> Series:
        """Mark the last occurrence of each distinct value."""
        return self._distinct_mask("is_last_distinct")

    def value_counts(
        self,
        *,
        sort: bool = False,
        name: str | None = None,
        normalize: bool = False,
    ):
        """Return distinct values and their counts or normalized shares.

        Null counts as a distinct value. Results follow first appearance unless
        sort=True requests descending frequency.
        """
        name = None if name is None else _name(name)
        key = self.name or "column_0"
        counts = _series(
            key,
            *_value_counts(
                key, self.dtype, self._values, sort, name, normalize
            ),
        )
        return counts.struct.unnest()

    def _binary_op(self, op, other, *, reverse=False):
        if isinstance(other, Series):
            # Broadcasting a single value over an empty column yields an empty column.
            height = other.len() if self.len() == 1 else self.len()
            left = _broadcast_arithmetic(self, height)
            right = _broadcast_arithmetic(other, height)
            right_type = other.dtype
        else:
            try:
                right_type, other = _literal_operand(other, self.dtype)
            except TypeError:
                return NotImplemented
            left, right = self._values, repeat(other, self.len())

        if reverse:
            dtype, values = _eager_column(
                op, right, right_type, left, self.dtype
            )
        else:
            dtype, values = _eager_column(
                op,
                left,
                self.dtype,
                right,
                right_type,
                scalar=None if isinstance(other, Series) else other,
            )
        return _series(self.name, dtype, values)

    def __bool__(self) -> bool:
        """Reject an ambiguous truth test on an entire Series."""
        raise TypeError("the truth value of a Series is ambiguous")

    def __eq__(self, other: object) -> Series:  # ty: ignore[invalid-method-override]
        """Return a Boolean Series for ==, preserving nulls."""
        return self.eq(other)

    def __ne__(self, other: object) -> Series:  # ty: ignore[invalid-method-override]
        """Return a Boolean Series for !=, preserving nulls."""
        return self.ne(other)

    def __lt__(self, other: Series | Scalar) -> Series:
        """Return a Boolean Series for <, preserving nulls."""
        return self.lt(other)

    def __le__(self, other: Series | Scalar) -> Series:
        """Return a Boolean Series for <=, preserving nulls."""
        return self.le(other)

    def __gt__(self, other: Series | Scalar) -> Series:
        """Return a Boolean Series for >, preserving nulls."""
        return self.gt(other)

    def __ge__(self, other: Series | Scalar) -> Series:
        """Return a Boolean Series for >=, preserving nulls."""
        return self.ge(other)

    def eq(self, other: Series | Scalar) -> Series:
        """Compare for equality element by element, preserving nulls."""
        return self._binary_op("eq", other)

    def ne(self, other: Series | Scalar) -> Series:
        """Compare for inequality element by element, preserving nulls."""
        return self._binary_op("ne", other)

    def eq_missing(self, other: Series | Scalar) -> Series:
        """Compare for equality, treating two nulls as equal."""
        return self._binary_op("eq_missing", other)

    def ne_missing(self, other: Series | Scalar) -> Series:
        """Compare for inequality, treating two nulls as equal."""
        return self._binary_op("ne_missing", other)

    def lt(self, other: Series | Scalar) -> Series:
        """Compare elementwise with <, preserving nulls."""
        return self._binary_op("lt", other)

    def le(self, other: Series | Scalar) -> Series:
        """Compare elementwise with <=, preserving nulls."""
        return self._binary_op("le", other)

    def gt(self, other: Series | Scalar) -> Series:
        """Compare elementwise with >, preserving nulls."""
        return self._binary_op("gt", other)

    def ge(self, other: Series | Scalar) -> Series:
        """Compare elementwise with >=, preserving nulls."""
        return self._binary_op("ge", other)

    def __and__(self, other: Series | bool | None) -> Series:
        """Combine Boolean values elementwise with AND."""
        return self._binary_op("and", other)

    def __rand__(self, other: bool | None) -> Series:
        """Broadcast a left Boolean operand and apply AND."""
        return self._binary_op("and", other, reverse=True)

    def __or__(self, other: Series | bool | None) -> Series:
        """Combine Boolean values elementwise with OR."""
        return self._binary_op("or", other)

    def __ror__(self, other: bool | None) -> Series:
        """Broadcast a left Boolean operand and apply OR."""
        return self._binary_op("or", other, reverse=True)

    def __invert__(self) -> Series:
        """Negate Boolean values while preserving nulls."""
        dtype, values, _ = self._evaluate("not")
        return _series(self.name, dtype, values)

    def is_null(self) -> Series:
        """Return a Boolean mask marking null positions."""
        dtype, values, _ = self._evaluate("is_null")
        return _series(self.name, dtype, values)

    def is_not_null(self) -> Series:
        """Mark non-null values, including floating-point NaNs."""
        return ~self.is_null()

    def is_nan(self) -> Series:
        """Test each value for NaN, preserving nulls."""
        return self._transform(_column("value").is_nan())

    def filter(
        self, predicate: Series | list[bool | None] | tuple[bool | None, ...]
    ) -> Series:
        """Keep values where the corresponding mask entry is true."""
        mask = _filter_mask(predicate, self.len())
        if len(mask) == 1:
            values = self._values.copy() if mask[0] else []
        else:
            values = list(compress(self._values, mask))
        return _series(self.name, self.dtype, values)

    def __add__(self, other):
        """Add corresponding values or concatenate strings."""
        return self._binary_op("add", other)

    def __radd__(self, other):
        """Add a left operand to each value, preserving string order."""
        return self._binary_op("add", other, reverse=True)

    def __sub__(self, other):
        """Subtract a scalar or the corresponding values of another Series."""
        return self._binary_op("sub", other)

    def __rsub__(self, other):
        """Subtract each value from the left operand."""
        return self._binary_op("sub", other, reverse=True)

    def __mul__(self, other):
        """Multiply corresponding values, broadcasting a single value."""
        return self._binary_op("mul", other)

    def __rmul__(self, other):
        """Multiply the left operand by each value."""
        return self._binary_op("mul", other, reverse=True)

    def __truediv__(self, other):
        """Divide corresponding values using floating-point division."""
        return self._binary_op("div", other)

    def __rtruediv__(self, other):
        """Divide the left operand by each value."""
        return self._binary_op("div", other, reverse=True)

    def __floordiv__(self, other):
        """Divide corresponding values and round down."""
        return self._binary_op("floordiv", other)

    def __rfloordiv__(self, other):
        """Divide the left operand by each value and round down."""
        return self._binary_op("floordiv", other, reverse=True)

    def __mod__(self, other):
        """Return elementwise remainders after floor division."""
        return self._binary_op("mod", other)

    def __rmod__(self, other):
        """Take the remainder of the left operand divided by each value."""
        return self._binary_op("mod", other, reverse=True)


def _filter_mask(predicate, height):
    if _is_array(predicate):
        predicate = Series(predicate)
    if isinstance(predicate, Series):
        if predicate.dtype != Boolean:
            raise TypeError("filter expects a Boolean Series")
        mask = predicate._values
    elif isinstance(predicate, (list, tuple)) and all(
        value is None or type(value) is bool for value in predicate
    ):
        mask = predicate
    else:
        raise TypeError("filter expects a Boolean mask")
    if len(mask) not in (1, height):
        raise ValueError(
            f"filter mask length {len(mask)} differs from input length {height}"
        )
    return mask


def _broadcast_arithmetic(series: Series, height: int) -> list[Cell]:
    size = series.len()
    if size == height:
        return series._values
    if size == 1:
        return series._values * height
    raise ValueError(
        "Series arithmetic requires equal lengths or a single value"
    )


def _series(name: str, dtype: str, values: list[Cell]) -> Series:
    # Operations can share validated columns because Series exports copies.
    result = object.__new__(Series)
    result.name = name
    result._set_column(dtype, values)
    return result


class _SeriesStruct:
    """Field access for a struct-valued Series through Series.struct."""

    def __init__(self, name: str, dtype: str, values: list[Cell]) -> None:
        """Keep the source column and its dtype for field selection."""
        self._name = name
        self._dtype = dtype
        self._values = values

    def field(self, name: str) -> Series:
        """Extract the named field as a Series with the field's name."""
        from piko._values import _struct_field

        return _series(
            name, *_struct_field(self._dtype, self._values, _name(name))
        )

    def unnest(self):
        """Expand the struct fields into separate columns of a DataFrame."""
        return (
            _series(self._name, self._dtype, self._values)
            .to_frame()
            .unnest(self._name or "column_0")
        )
