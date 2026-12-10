"""Eager, typed columns with Python value access."""

from itertools import repeat
from typing import Iterator  # noqa: UP035

from piko._eval import _eager_column
from piko._expr import Expr, col
from piko._schema import (
    _DTYPES,
    _LIST_DTYPES,
    Cell,
    Scalar,
    Value,
    _export_cell,
    _input_column,
    _name,
    _scalar_type,
)
from piko._vector import evaluate


def _position(index: int, size: int) -> int:
    if type(index) is not int:
        raise TypeError("indices must be integers")
    if not -size <= index < size:
        raise IndexError(f"index {index} is out of bounds for length {size}")
    return index % size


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
        if isinstance(name, (list, tuple, range)) and values is None:
            values, name = name, None
        if name is not None and not isinstance(name, str):
            raise TypeError("series name must be a string")
        if values is None:
            values = []
        if not isinstance(values, (list, tuple, range)):
            raise TypeError("series values must be a list, tuple, or range")

        self.name = "" if name is None else name
        if dtype is None:
            self.dtype, self._values = _input_column(self.name, values)
            return
        if dtype not in _DTYPES and dtype not in _LIST_DTYPES:
            raise ValueError(f"unknown dtype {dtype!r}")

        from piko._values import _cast

        cells = []
        for value in values:
            try:
                if isinstance(value, list):
                    if dtype not in _LIST_DTYPES:
                        raise TypeError("list values require a list dtype")
                    for item in value:
                        _scalar_type(item)
                    value = tuple(value)
                else:
                    _scalar_type(value)
                cells.append(_cast(value, dtype))
            except TypeError, ValueError, OverflowError:
                if strict:
                    raise
                cells.append(None)
        self.dtype, self._values = dtype, cells

    def __len__(self) -> int:
        return len(self._values)

    def __repr__(self) -> str:
        return (
            f"Series({self.name!r}, {self.to_list()!r}, dtype={self.dtype!r})"
        )

    def __iter__(self) -> Iterator[Value]:
        return iter(_export_cell(value) for value in self._values)

    def __getitem__(self, key):
        if type(key) is int:
            return _export_cell(self._values[_position(key, self.len())])
        return self.gather(key)

    def gather(self, indices) -> Series:
        """Return values selected by position, keeping the dtype."""
        rows = _indices(indices, self.len())
        return _series(self.name, self.dtype, [self._values[i] for i in rows])

    def item(self, index: int | None = None) -> Value:
        if index is None:
            if self.len() != 1:
                raise ValueError(
                    "item() without an index requires one element"
                )
            index = 0
        return self[index]

    def to_list(self) -> list[Value]:
        return [_export_cell(value) for value in self._values]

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

    def _evaluate(self, op: str, *args):
        return evaluate(
            Expr(op, col("value"), *args),
            {"value": self._values},
            {"value": self.dtype},
            self.len(),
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

    def _arith(self, op, other, *, reverse=False):
        if isinstance(other, Series):
            # Broadcasting a single value over an empty column yields an empty column.
            height = other.len() if self.len() == 1 else self.len()
            left = _broadcast_arithmetic(self, height)
            right = _broadcast_arithmetic(other, height)
            right_type = other.dtype
        else:
            try:
                right_type = _scalar_type(other)
            except TypeError:
                return NotImplemented
            left, right = self._values, repeat(other, self.len())

        if reverse:
            dtype, values = _eager_column(
                op, right, right_type, left, self.dtype
            )
        else:
            dtype, values = _eager_column(
                op, left, self.dtype, right, right_type
            )
        return _series(self.name, dtype, values)

    def __add__(self, other):
        return self._arith("add", other)

    def __radd__(self, other):
        return self._arith("add", other, reverse=True)

    def __sub__(self, other):
        return self._arith("sub", other)

    def __rsub__(self, other):
        return self._arith("sub", other, reverse=True)

    def __mul__(self, other):
        return self._arith("mul", other)

    def __rmul__(self, other):
        return self._arith("mul", other, reverse=True)

    def __truediv__(self, other):
        return self._arith("div", other)

    def __rtruediv__(self, other):
        return self._arith("div", other, reverse=True)

    def __floordiv__(self, other):
        return self._arith("floordiv", other)

    def __rfloordiv__(self, other):
        return self._arith("floordiv", other, reverse=True)

    def __mod__(self, other):
        return self._arith("mod", other)

    def __rmod__(self, other):
        return self._arith("mod", other, reverse=True)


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
    result = Series(name)
    result.dtype, result._values = dtype, values
    return result
