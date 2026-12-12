"""Eager, typed columns with Python value access."""

from itertools import compress, repeat
from typing import Iterator  # noqa: UP035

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
            from piko.np._interop import _series_input

            source_dtype, values = _series_input(values)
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
        return len(self._values)

    def __repr__(self) -> str:
        return (
            f"Series({self.name!r}, {self.to_list()!r}, dtype={self.dtype!r})"
        )

    def __iter__(self) -> Iterator[Value]:
        return iter(_export_values(self.dtype, self._values))

    def __getitem__(self, key):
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
        return self._transform(
            _column("value").sort(descending=descending, nulls_last=nulls_last)
        )

    def arg_sort(
        self, *, descending: bool = False, nulls_last: bool = False
    ) -> Series:
        return self._transform(
            _column("value").arg_sort(
                descending=descending, nulls_last=nulls_last
            )
        )

    def top_k(self, k: int = 5) -> Series:
        return self._transform(_column("value").top_k(k))

    def bottom_k(self, k: int = 5) -> Series:
        return self._transform(_column("value").bottom_k(k))

    def item(self, index: int | None = None) -> Value:
        if index is None:
            if self.len() != 1:
                raise ValueError(
                    "item() without an index requires one element"
                )
            index = 0
        return self[index]

    def to_list(self) -> list[Value]:
        return list(self)

    def to_numpy(self, *, dtype=None):
        """Return an independent one-dimensional piko.np array."""
        from piko.np._interop import _export

        return _export([self], (self.len(),), dtype)

    def to_frame(self, name: str | None = None):
        from piko._frame import _frame

        column = (self.name or "column_0") if name is None else _name(name)
        return _frame({column: self._values}, {column: self.dtype}, self.len())

    def rename(self, name: str) -> Series:
        if not isinstance(name, str):
            raise TypeError("series name must be a string")
        return _series(name, self.dtype, self._values)

    def alias(self, name: str) -> Series:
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
        return self._transform(
            _column("value").fill_null(value, strategy, limit)
        )

    def fill_nan(self, value: Scalar | Expr) -> Series:
        return self._transform(_column("value").fill_nan(value))

    def drop_nulls(self) -> Series:
        return self._transform(_column("value").drop_nulls())

    def drop_nans(self) -> Series:
        return self._transform(_column("value").drop_nans())

    def forward_fill(self, limit: int | None = None) -> Series:
        return self.fill_null(strategy="forward", limit=limit)

    def backward_fill(self, limit: int | None = None) -> Series:
        return self.fill_null(strategy="backward", limit=limit)

    def interpolate(self, method: str = "linear") -> Series:
        return self._transform(_column("value").interpolate(method))

    def interpolate_by(self, by: Series) -> Series:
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
        return self._transform(_column("value").replace(old, new))

    def replace_strict(
        self,
        old,
        new=_UNSET,
        *,
        default=_UNSET,
        return_dtype: str | None = None,
    ) -> Series:
        return self._transform(
            _column("value").replace_strict(
                old, new, default=default, return_dtype=return_dtype
            )
        )

    def diff(self, n: int | Expr = 1, null_behavior: str = "ignore") -> Series:
        return self._transform(_column("value").diff(n, null_behavior))

    def pct_change(self, n: int | Expr = 1) -> Series:
        return self._transform(_column("value").pct_change(n))

    def rolling_mean(
        self,
        window_size: int,
        *,
        min_samples: int | None = None,
        center: bool = False,
    ) -> Series:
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
        return self._transform(
            _column("value").rolling_std(
                window_size, min_samples=min_samples, center=center, ddof=ddof
            )
        )

    def cast(self, dtype: str, *, strict: bool = True) -> Series:
        target, values, _ = self._evaluate("cast", dtype, strict)
        return _series(self.name, target, values)

    def _reduce(self, op: str, *args) -> Value:
        _, values, _ = self._evaluate(op, *args)
        return _export_cell(values[0])

    def sum(self) -> Scalar:
        return self._reduce("sum")

    def mean(self) -> Scalar:
        return self._reduce("mean")

    def min(self) -> Value:
        return self._reduce("min")

    def max(self) -> Value:
        return self._reduce("max")

    def median(self) -> Scalar:
        return self._reduce("median")

    def count(self) -> int:
        return self._reduce("count")

    def null_count(self) -> int:
        return self._reduce("null_count")

    def len(self) -> int:
        return len(self._values)

    def _distinct_mask(self, operation: str) -> Series:
        return _series(
            self.name,
            *_column_distinct_mask(self.dtype, self._values, operation),
        )

    def is_duplicated(self) -> Series:
        return self._distinct_mask("is_duplicated")

    def is_unique(self) -> Series:
        return self._distinct_mask("is_unique")

    def is_first_distinct(self) -> Series:
        return self._distinct_mask("is_first_distinct")

    def is_last_distinct(self) -> Series:
        return self._distinct_mask("is_last_distinct")

    def value_counts(
        self,
        *,
        sort: bool = False,
        name: str | None = None,
        normalize: bool = False,
    ):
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
        raise TypeError("the truth value of a Series is ambiguous")

    def __eq__(self, other: object) -> Series:  # ty: ignore[invalid-method-override]
        return self.eq(other)

    def __ne__(self, other: object) -> Series:  # ty: ignore[invalid-method-override]
        return self.ne(other)

    def __lt__(self, other: Series | Scalar) -> Series:
        return self.lt(other)

    def __le__(self, other: Series | Scalar) -> Series:
        return self.le(other)

    def __gt__(self, other: Series | Scalar) -> Series:
        return self.gt(other)

    def __ge__(self, other: Series | Scalar) -> Series:
        return self.ge(other)

    def eq(self, other: Series | Scalar) -> Series:
        return self._binary_op("eq", other)

    def ne(self, other: Series | Scalar) -> Series:
        return self._binary_op("ne", other)

    def eq_missing(self, other: Series | Scalar) -> Series:
        """Compare for equality, treating two nulls as equal."""
        return self._binary_op("eq_missing", other)

    def ne_missing(self, other: Series | Scalar) -> Series:
        """Compare for inequality, treating two nulls as equal."""
        return self._binary_op("ne_missing", other)

    def lt(self, other: Series | Scalar) -> Series:
        return self._binary_op("lt", other)

    def le(self, other: Series | Scalar) -> Series:
        return self._binary_op("le", other)

    def gt(self, other: Series | Scalar) -> Series:
        return self._binary_op("gt", other)

    def ge(self, other: Series | Scalar) -> Series:
        return self._binary_op("ge", other)

    def __and__(self, other: Series | bool | None) -> Series:
        return self._binary_op("and", other)

    def __rand__(self, other: bool | None) -> Series:
        return self._binary_op("and", other, reverse=True)

    def __or__(self, other: Series | bool | None) -> Series:
        return self._binary_op("or", other)

    def __ror__(self, other: bool | None) -> Series:
        return self._binary_op("or", other, reverse=True)

    def __invert__(self) -> Series:
        dtype, values, _ = self._evaluate("not")
        return _series(self.name, dtype, values)

    def is_null(self) -> Series:
        dtype, values, _ = self._evaluate("is_null")
        return _series(self.name, dtype, values)

    def is_not_null(self) -> Series:
        return ~self.is_null()

    def is_nan(self) -> Series:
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
        return self._binary_op("add", other)

    def __radd__(self, other):
        return self._binary_op("add", other, reverse=True)

    def __sub__(self, other):
        return self._binary_op("sub", other)

    def __rsub__(self, other):
        return self._binary_op("sub", other, reverse=True)

    def __mul__(self, other):
        return self._binary_op("mul", other)

    def __rmul__(self, other):
        return self._binary_op("mul", other, reverse=True)

    def __truediv__(self, other):
        return self._binary_op("div", other)

    def __rtruediv__(self, other):
        return self._binary_op("div", other, reverse=True)

    def __floordiv__(self, other):
        return self._binary_op("floordiv", other)

    def __rfloordiv__(self, other):
        return self._binary_op("floordiv", other, reverse=True)

    def __mod__(self, other):
        return self._binary_op("mod", other)

    def __rmod__(self, other):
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
    def __init__(self, name: str, dtype: str, values: list[Cell]) -> None:
        self._name = name
        self._dtype = dtype
        self._values = values

    def field(self, name: str) -> Series:
        from piko._values import _struct_field

        return _series(
            name, *_struct_field(self._dtype, self._values, _name(name))
        )

    def unnest(self):
        return (
            _series(self._name, self._dtype, self._values)
            .to_frame()
            .unnest(self._name or "column_0")
        )
