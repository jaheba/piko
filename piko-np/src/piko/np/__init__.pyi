from builtins import type as _type
from collections.abc import Callable, Iterable, Iterator, Sequence
from math import inf as inf
from math import nan as nan
from math import pi as pi
from types import EllipsisType
from typing import Any, Literal, Self, overload

from piko import DataFrame, Scalar, Series, _Array, _DType

from . import exceptions as exceptions
from . import linalg as linalg
from . import ma as ma
from . import random as random

__all__ = [
    "abs",
    "all",
    "any",
    "append",
    "arange",
    "argmax",
    "argmin",
    "argsort",
    "argwhere",
    "array",
    "array_equal",
    "asarray",
    "bool_",
    "clip",
    "complex64",
    "complex128",
    "complexfloating",
    "concatenate",
    "copy",
    "cos",
    "cumsum",
    "diff",
    "dot",
    "dtype",
    "empty",
    "exceptions",
    "exp",
    "expand_dims",
    "eye",
    "flatnonzero",
    "float16",
    "float32",
    "float64",
    "floating",
    "full",
    "greater",
    "hstack",
    "inexact",
    "inf",
    "int8",
    "int16",
    "int32",
    "int64",
    "integer",
    "interp",
    "invert",
    "isfinite",
    "isnan",
    "isnat",
    "issubdtype",
    "linalg",
    "linspace",
    "log",
    "log10",
    "ma",
    "matmul",
    "max",
    "maximum",
    "mean",
    "median",
    "min",
    "minimum",
    "mod",
    "nan",
    "nan_to_num",
    "nanmax",
    "nanmean",
    "nanmedian",
    "nanmin",
    "nansum",
    "ndarray",
    "newaxis",
    "nonzero",
    "number",
    "ones",
    "ones_like",
    "pad",
    "percentile",
    "pi",
    "r_",
    "random",
    "ravel",
    "repeat",
    "reshape",
    "round",
    "searchsorted",
    "shape",
    "signedinteger",
    "sin",
    "sort",
    "sqrt",
    "square",
    "squeeze",
    "stack",
    "std",
    "sum",
    "take",
    "tile",
    "transpose",
    "trim_zeros",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "unique",
    "unsignedinteger",
    "var",
    "vstack",
    "where",
    "zeros",
    "zeros_like",
]

type _Shape = int | tuple[int, ...] | list[int]
type _Axis = int | tuple[int, ...]
type _ArrayInput = ndarray | Sequence[object] | _Array | Series | DataFrame
type _Like = _ArrayInput | Scalar | complex
type _Numeric = integer | floating | complexfloating | bool
type _Result = ndarray | _Numeric
type _Index = (
    int
    | slice
    | EllipsisType
    | None
    | ndarray
    | list[int]
    | list[bool]
    | list[list[int]]
)
type _KeyParts = tuple[_Index, ...]
type _Key = _Index | _KeyParts
type _Casting = Literal["no", "equiv", "safe", "same_kind", "unsafe"]
newaxis: None
bool_ = bool

class dtype(str):
    def __new__(cls, name: _DType) -> Self: ...
    @property
    def name(self) -> str: ...
    @property
    def type(self) -> _type: ...
    @property
    def kind(self) -> str: ...
    @property
    def itemsize(self) -> int: ...

type _ArrayDType = dtype

class number:
    shape: tuple[()]
    ndim: Literal[0]
    size: Literal[1]
    @property
    def dtype(self) -> _ArrayDType: ...
    def item(self) -> int | float | complex: ...
    def tolist(self) -> int | float | complex: ...
    def astype(
        self, target: _DType
    ) -> int | float | complex | str | bytes: ...
    def __truediv__(self, other: object) -> Any: ...
    def __rtruediv__(self, other: object) -> Any: ...

class integer(number, int):
    def __new__(cls, value: object = ...) -> Self: ...

class signedinteger(integer): ...
class unsignedinteger(integer): ...
class inexact(number): ...

class floating(inexact, float):
    def __new__(cls, value: object = ...) -> Self: ...

class int8(signedinteger): ...
class int16(signedinteger): ...
class int32(signedinteger): ...
class int64(signedinteger): ...
class uint8(unsignedinteger): ...
class uint16(unsignedinteger): ...
class uint32(unsignedinteger): ...
class uint64(unsignedinteger): ...
class float16(floating): ...
class float32(floating): ...
class float64(floating): ...

class complexfloating(inexact, complex):
    def __new__(cls, real: object = 0, imag: float | None = None) -> Self: ...

class complex64(complexfloating): ...
class complex128(complexfloating): ...

def issubdtype(arg1: _DType, arg2: _DType) -> bool: ...

class _Flags:
    c_contiguous: bool
    f_contiguous: bool

class _Extremum:
    @overload
    def __call__(self, a: _ArrayInput, b: _Like) -> ndarray: ...
    @overload
    def __call__(self, a: _Like, b: _ArrayInput) -> ndarray: ...
    @overload
    def __call__(self, a: _Like, b: _Like) -> _Result: ...
    def accumulate(
        self, a: _Like, axis: int = 0, out: ndarray | None = None
    ) -> ndarray: ...

maximum: _Extremum
minimum: _Extremum

class _RowConcatenator:
    def __getitem__(self, key: object) -> ndarray: ...

r_: _RowConcatenator

class ndarray:
    @classmethod
    def __get_validators__(cls) -> Iterator[Callable[[object], ndarray]]: ...
    def __init__(self, shape: _Shape, dtype: _DType = float) -> None: ...
    @property
    def shape(self) -> tuple[int, ...]: ...
    @property
    def dtype(self) -> _ArrayDType: ...
    @property
    def ndim(self) -> int: ...
    @property
    def size(self) -> int: ...
    @property
    def flags(self) -> _Flags: ...
    @property
    def T(self) -> ndarray: ...
    def __len__(self) -> int: ...
    def __float__(self) -> float: ...
    def __iter__(self) -> Iterator[Any]: ...
    def __bool__(self) -> bool: ...
    def __array__(
        self, dtype: _DType | None = None, copy: bool | None = None
    ) -> Any: ...
    def item(self) -> Any: ...
    def tolist(self) -> Any: ...
    def astype(self, dtype: _DType, *, copy: bool = True) -> ndarray: ...
    def copy(self) -> ndarray: ...
    def reshape(self, *shape: _Shape) -> ndarray: ...
    def flatten(self) -> ndarray: ...
    def ravel(self) -> ndarray: ...
    def transpose(self, *axes: _Shape) -> ndarray: ...
    def squeeze(self, axis: _Axis | None = None) -> ndarray: ...
    def sort(self, axis: int = -1) -> None: ...
    @overload
    def __getitem__(
        self,
        key: slice
        | None
        | EllipsisType
        | list[int]
        | list[bool]
        | list[list[int]]
        | ndarray,
    ) -> ndarray: ...
    @overload
    def __getitem__(
        self, key: tuple[slice, *_KeyParts] | tuple[int, slice, *_KeyParts]
    ) -> ndarray: ...
    @overload
    def __getitem__(self, key: _Key) -> Any: ...
    def __setitem__(self, key: _Key, value: _Like) -> None: ...
    def __neg__(self) -> ndarray: ...
    def __abs__(self) -> ndarray: ...
    def __invert__(self) -> ndarray: ...
    def __matmul__(self, other: _Like) -> _Result: ...
    def __rmatmul__(self, other: _Like) -> _Result: ...
    def __add__(self, other: _Like) -> ndarray: ...
    def __radd__(self, other: _Like) -> ndarray: ...
    def __iadd__(self, other: _Like) -> Self: ...
    def __sub__(self, other: _Like) -> ndarray: ...
    def __rsub__(self, other: _Like) -> ndarray: ...
    def __isub__(self, other: _Like) -> Self: ...
    def __mul__(self, other: _Like) -> ndarray: ...
    def __rmul__(self, other: _Like) -> ndarray: ...
    def __imul__(self, other: _Like) -> Self: ...
    def __truediv__(self, other: _Like) -> ndarray: ...
    def __rtruediv__(self, other: _Like) -> ndarray: ...
    def __itruediv__(self, other: _Like) -> Self: ...
    def __floordiv__(self, other: _Like) -> ndarray: ...
    def __rfloordiv__(self, other: _Like) -> ndarray: ...
    def __ifloordiv__(self, other: _Like) -> Self: ...
    def __mod__(self, other: _Like) -> ndarray: ...
    def __rmod__(self, other: _Like) -> ndarray: ...
    def __imod__(self, other: _Like) -> Self: ...
    def __pow__(self, other: _Like) -> ndarray: ...
    def __rpow__(self, other: _Like) -> ndarray: ...
    def __ipow__(self, other: _Like) -> Self: ...
    def __and__(self, other: _Like) -> ndarray: ...
    def __rand__(self, other: _Like) -> ndarray: ...
    def __iand__(self, other: _Like) -> Self: ...
    def __or__(self, other: _Like) -> ndarray: ...
    def __ror__(self, other: _Like) -> ndarray: ...
    def __ior__(self, other: _Like) -> Self: ...
    # Elementwise comparisons override the boolean result of object.
    def __eq__(self, other: object) -> ndarray: ...  # type: ignore
    def __ne__(self, other: object) -> ndarray: ...  # type: ignore
    def __lt__(self, other: _Like) -> ndarray: ...
    def __le__(self, other: _Like) -> ndarray: ...
    def __gt__(self, other: _Like) -> ndarray: ...
    def __ge__(self, other: _Like) -> ndarray: ...
    @overload
    def all(
        self,
        axis: None = None,
        *,
        keepdims: Literal[False] = False,
        out: None = None,
    ) -> bool: ...
    @overload
    def all(
        self,
        axis: _Axis | None = None,
        *,
        keepdims: Literal[True],
        out: ndarray | None = None,
    ) -> ndarray: ...
    @overload
    def all(
        self,
        axis: _Axis | None = None,
        *,
        keepdims: bool = False,
        out: ndarray | None = None,
    ) -> bool | ndarray: ...
    @overload
    def any(
        self,
        axis: None = None,
        *,
        keepdims: Literal[False] = False,
        out: None = None,
    ) -> bool: ...
    @overload
    def any(
        self,
        axis: _Axis | None = None,
        *,
        keepdims: Literal[True],
        out: ndarray | None = None,
    ) -> ndarray: ...
    @overload
    def any(
        self,
        axis: _Axis | None = None,
        *,
        keepdims: bool = False,
        out: ndarray | None = None,
    ) -> bool | ndarray: ...
    @overload
    def sum(
        self,
        axis: None = None,
        *,
        keepdims: Literal[False] = False,
        dtype: _DType | None = None,
        out: None = None,
    ) -> _Numeric: ...
    @overload
    def sum(
        self,
        axis: _Axis | None = None,
        *,
        keepdims: Literal[True],
        dtype: _DType | None = None,
        out: ndarray | None = None,
    ) -> ndarray: ...
    @overload
    def sum(
        self,
        axis: _Axis | None = None,
        *,
        keepdims: bool = False,
        dtype: _DType | None = None,
        out: ndarray | None = None,
    ) -> _Numeric | ndarray: ...
    @overload
    def mean(
        self,
        axis: None = None,
        *,
        keepdims: Literal[False] = False,
        dtype: _DType | None = None,
        out: None = None,
    ) -> _Numeric: ...
    @overload
    def mean(
        self,
        axis: _Axis | None = None,
        *,
        keepdims: Literal[True],
        dtype: _DType | None = None,
        out: ndarray | None = None,
    ) -> ndarray: ...
    @overload
    def mean(
        self,
        axis: _Axis | None = None,
        *,
        keepdims: bool = False,
        dtype: _DType | None = None,
        out: ndarray | None = None,
    ) -> _Numeric | ndarray: ...
    @overload
    def min(
        self,
        axis: None = None,
        *,
        keepdims: Literal[False] = False,
        out: None = None,
    ) -> _Numeric: ...
    @overload
    def min(
        self,
        axis: _Axis | None = None,
        *,
        keepdims: Literal[True],
        out: ndarray | None = None,
    ) -> ndarray: ...
    @overload
    def min(
        self,
        axis: _Axis | None = None,
        *,
        keepdims: bool = False,
        out: ndarray | None = None,
    ) -> _Numeric | ndarray: ...
    @overload
    def max(
        self,
        axis: None = None,
        *,
        keepdims: Literal[False] = False,
        out: None = None,
    ) -> _Numeric: ...
    @overload
    def max(
        self,
        axis: _Axis | None = None,
        *,
        keepdims: Literal[True],
        out: ndarray | None = None,
    ) -> ndarray: ...
    @overload
    def max(
        self,
        axis: _Axis | None = None,
        *,
        keepdims: bool = False,
        out: ndarray | None = None,
    ) -> _Numeric | ndarray: ...
    @overload
    def std(
        self,
        axis: None = None,
        ddof: float = 0,
        *,
        keepdims: Literal[False] = False,
    ) -> floating: ...
    @overload
    def std(
        self,
        axis: _Axis | None = None,
        ddof: float = 0,
        *,
        keepdims: Literal[True],
    ) -> ndarray: ...
    @overload
    def std(
        self,
        axis: _Axis | None = None,
        ddof: float = 0,
        *,
        keepdims: bool = False,
    ) -> floating | ndarray: ...
    @overload
    def var(
        self,
        axis: None = None,
        ddof: float = 0,
        *,
        keepdims: Literal[False] = False,
    ) -> floating: ...
    @overload
    def var(
        self,
        axis: _Axis | None = None,
        ddof: float = 0,
        *,
        keepdims: Literal[True],
    ) -> ndarray: ...
    @overload
    def var(
        self,
        axis: _Axis | None = None,
        ddof: float = 0,
        *,
        keepdims: bool = False,
    ) -> floating | ndarray: ...

def array(
    object: _Like, dtype: _DType | None = None, *, copy: bool = True
) -> ndarray: ...
def asarray(a: _Like, dtype: _DType | None = None) -> ndarray: ...
def copy(a: _Like) -> ndarray: ...
def shape(a: _Like) -> tuple[int, ...]: ...
@overload
def linspace(
    start: _Like,
    stop: _Like,
    num: int = 50,
    endpoint: bool = True,
    retstep: Literal[False] = False,
    dtype: _DType | None = None,
    axis: int = 0,
) -> ndarray: ...
@overload
def linspace(
    start: _Like,
    stop: _Like,
    num: int = 50,
    endpoint: bool = True,
    *,
    retstep: Literal[True],
    dtype: _DType | None = None,
    axis: int = 0,
) -> tuple[ndarray, ndarray | complex]: ...
@overload
def linspace(
    start: _Like,
    stop: _Like,
    num: int,
    endpoint: bool,
    retstep: Literal[True],
    dtype: _DType | None = None,
    axis: int = 0,
) -> tuple[ndarray, ndarray | complex]: ...
@overload
def linspace(
    start: _Like,
    stop: _Like,
    num: int = 50,
    endpoint: bool = True,
    retstep: bool = False,
    dtype: _DType | None = None,
    axis: int = 0,
) -> ndarray | tuple[ndarray, ndarray | complex]: ...
@overload
def where(condition: _Like, /) -> tuple[ndarray, ...]: ...
@overload
def where(condition: _Like, x: _Like, y: _Like, /) -> ndarray: ...
def full(
    shape: _Shape, fill_value: object, dtype: _DType | None = None
) -> ndarray: ...
def zeros(shape: _Shape, dtype: _DType = ...) -> ndarray: ...
def ones(shape: _Shape, dtype: _DType = ...) -> ndarray: ...
def eye(
    N: int,
    M: int | None = None,
    k: int = 0,
    dtype: _DType = ...,
    order: Literal["C", "F"] = "C",
) -> ndarray: ...
def arange(
    start: float,
    stop: float | None = None,
    step: float = 1,
    dtype: _DType | None = None,
) -> ndarray: ...
def reshape(a: _Like, shape: _Shape) -> ndarray: ...
def ravel(a: _Like) -> ndarray: ...
def transpose(a: _Like, axes: Sequence[int] | None = None) -> ndarray: ...
def squeeze(a: _Like, axis: _Axis | None = None) -> ndarray: ...
def concatenate(arrays: Iterable[_Like], axis: int | None = 0) -> ndarray: ...
def stack(arrays: Iterable[_Like], axis: int = 0) -> ndarray: ...
def vstack(
    tup: Iterable[_Like],
    *,
    dtype: _DType | None = None,
    casting: _Casting = "same_kind",
) -> ndarray: ...
def hstack(
    tup: Iterable[_Like],
    *,
    dtype: _DType | None = None,
    casting: _Casting = "same_kind",
) -> ndarray: ...
def zeros_like(a: _Like, dtype: _DType | None = None) -> ndarray: ...
def ones_like(a: _Like, dtype: _DType | None = None) -> ndarray: ...
def expand_dims(a: _Like, axis: _Axis) -> ndarray: ...
def tile(A: _Like, reps: _Shape) -> ndarray: ...
def pad(
    array: _Like,
    pad_width: _Like,
    mode: Literal["constant"] = "constant",
    *,
    constant_values: _Like = 0,
) -> ndarray: ...
def empty(shape: _Shape, dtype: _DType = ...) -> ndarray: ...
def repeat(a: _Like, repeats: _Like, axis: int | None = None) -> ndarray: ...
def append(arr: _Like, values: _Like, axis: int | None = None) -> ndarray: ...
def diff(
    a: _Like,
    n: int = 1,
    axis: int = -1,
    prepend: _Like = None,
    append: _Like = None,
) -> ndarray: ...
def cumsum(
    a: _Like, axis: int | None = None, dtype: _DType | None = None
) -> ndarray: ...
def flatnonzero(a: _Like) -> ndarray: ...
def nonzero(a: _Like) -> tuple[ndarray, ...]: ...
def argwhere(a: _Like) -> ndarray: ...
def trim_zeros(
    filt: _Like, trim: str = "fb", axis: int | None = None
) -> ndarray: ...
@overload
def take(
    a: _Like, indices: _ArrayInput, axis: int | None = None
) -> ndarray: ...
@overload
def take(a: _Like, indices: int, axis: int | None = None) -> Any: ...
@overload
def searchsorted(
    a: _Like, v: _ArrayInput, side: Literal["left", "right"] = "left"
) -> ndarray: ...
@overload
def searchsorted(
    a: _Like, v: float, side: Literal["left", "right"] = "left"
) -> int64: ...
@overload
def searchsorted(
    a: _Like, v: _Like, side: Literal["left", "right"] = "left"
) -> ndarray | int64: ...
@overload
def sqrt(x: _ArrayInput) -> ndarray: ...
@overload
def sqrt(x: _Like) -> _Numeric | ndarray: ...
@overload
def exp(x: _ArrayInput) -> ndarray: ...
@overload
def exp(x: _Like) -> _Numeric | ndarray: ...
@overload
def log10(x: _ArrayInput) -> ndarray: ...
@overload
def log10(x: _Like) -> _Numeric | ndarray: ...
@overload
def log(x: _ArrayInput) -> ndarray: ...
@overload
def log(x: _Like) -> _Numeric | ndarray: ...
@overload
def sin(x: _ArrayInput) -> ndarray: ...
@overload
def sin(x: _Like) -> _Numeric | ndarray: ...
@overload
def cos(x: _ArrayInput) -> ndarray: ...
@overload
def cos(x: _Like) -> _Numeric | ndarray: ...
@overload
def isnan(x: _ArrayInput) -> ndarray: ...
@overload
def isnan(x: _Like) -> bool | ndarray: ...
@overload
def isfinite(x: _ArrayInput) -> ndarray: ...
@overload
def isfinite(x: _Like) -> bool | ndarray: ...
@overload
def abs(x: _ArrayInput) -> ndarray: ...
@overload
def abs(x: _Like) -> _Numeric | ndarray: ...
@overload
def round(a: _ArrayInput, decimals: int = 0) -> ndarray: ...
@overload
def round(a: _Like, decimals: int = 0) -> _Numeric | ndarray: ...
@overload
def clip(a: _ArrayInput, a_min: _Like, a_max: _Like) -> ndarray: ...
@overload
def clip(a: _Like, a_min: _Like, a_max: _Like) -> _Numeric | ndarray: ...
@overload
def greater(x1: _ArrayInput, x2: _Like) -> ndarray: ...
@overload
def greater(x1: _Like, x2: _Like) -> bool | ndarray: ...
def matmul(x1: _Like, x2: _Like) -> _Result: ...
def dot(a: _Like, b: _Like) -> _Result: ...
def array_equal(a: _Like, b: _Like, equal_nan: bool = False) -> bool: ...
@overload
def mod(x: _ArrayInput, y: _Like) -> ndarray: ...
@overload
def mod(x: _Like, y: _Like) -> _Numeric | ndarray: ...
@overload
def square(x: _ArrayInput) -> ndarray: ...
@overload
def square(x: _Like) -> _Numeric | ndarray: ...
@overload
def interp(
    x: _ArrayInput,
    xp: _Like,
    fp: _Like,
    left: complex | None = None,
    right: complex | None = None,
    period: float | None = None,
) -> ndarray: ...
@overload
def interp(
    x: _Like,
    xp: _Like,
    fp: _Like,
    left: complex | None = None,
    right: complex | None = None,
    period: float | None = None,
) -> _Numeric | ndarray: ...
@overload
def invert(a: _ArrayInput, out: ndarray | None = None) -> ndarray: ...
@overload
def invert(a: _Like, out: ndarray | None = None) -> _Numeric | ndarray: ...
@overload
def nan_to_num(
    x: _ArrayInput,
    copy: bool = True,
    nan: float = 0.0,
    posinf: float | None = None,
    neginf: float | None = None,
) -> ndarray: ...
@overload
def nan_to_num(
    x: _Like,
    copy: bool = True,
    nan: float = 0.0,
    posinf: float | None = None,
    neginf: float | None = None,
) -> _Numeric | ndarray: ...
@overload
def isnat(x: _ArrayInput) -> ndarray: ...
@overload
def isnat(x: _Like) -> bool | ndarray: ...
@overload
def sum(
    a: _Like,
    axis: None = None,
    dtype: _DType | None = None,
    *,
    keepdims: Literal[False] = False,
) -> _Numeric: ...
@overload
def sum(
    a: _Like,
    axis: _Axis | None = None,
    dtype: _DType | None = None,
    *,
    keepdims: Literal[True],
) -> ndarray: ...
@overload
def sum(
    a: _Like,
    axis: _Axis | None = None,
    dtype: _DType | None = None,
    *,
    keepdims: bool = False,
) -> _Numeric | ndarray: ...
@overload
def nansum(
    a: _Like, axis: None = None, *, keepdims: Literal[False] = False
) -> _Numeric: ...
@overload
def nansum(
    a: _Like, axis: _Axis | None = None, *, keepdims: Literal[True]
) -> ndarray: ...
@overload
def nansum(
    a: _Like, axis: _Axis | None = None, *, keepdims: bool = False
) -> _Numeric | ndarray: ...
@overload
def min(
    a: _Like, axis: None = None, *, keepdims: Literal[False] = False
) -> _Numeric: ...
@overload
def min(
    a: _Like, axis: _Axis | None = None, *, keepdims: Literal[True]
) -> ndarray: ...
@overload
def min(
    a: _Like, axis: _Axis | None = None, *, keepdims: bool = False
) -> _Numeric | ndarray: ...
@overload
def max(
    a: _Like, axis: None = None, *, keepdims: Literal[False] = False
) -> _Numeric: ...
@overload
def max(
    a: _Like, axis: _Axis | None = None, *, keepdims: Literal[True]
) -> ndarray: ...
@overload
def max(
    a: _Like, axis: _Axis | None = None, *, keepdims: bool = False
) -> _Numeric | ndarray: ...
@overload
def mean(
    a: _Like,
    axis: None = None,
    dtype: _DType | None = None,
    *,
    keepdims: Literal[False] = False,
) -> _Numeric: ...
@overload
def mean(
    a: _Like,
    axis: _Axis | None = None,
    dtype: _DType | None = None,
    *,
    keepdims: Literal[True],
) -> ndarray: ...
@overload
def mean(
    a: _Like,
    axis: _Axis | None = None,
    dtype: _DType | None = None,
    *,
    keepdims: bool = False,
) -> _Numeric | ndarray: ...
@overload
def nanmean(
    a: _Like, axis: None = None, *, keepdims: Literal[False] = False
) -> _Numeric: ...
@overload
def nanmean(
    a: _Like, axis: _Axis | None = None, *, keepdims: Literal[True]
) -> ndarray: ...
@overload
def nanmean(
    a: _Like, axis: _Axis | None = None, *, keepdims: bool = False
) -> _Numeric | ndarray: ...
@overload
def var(
    a: _Like,
    axis: None = None,
    ddof: float = 0,
    *,
    keepdims: Literal[False] = False,
) -> floating: ...
@overload
def var(
    a: _Like,
    axis: _Axis | None = None,
    ddof: float = 0,
    *,
    keepdims: Literal[True],
) -> ndarray: ...
@overload
def var(
    a: _Like,
    axis: _Axis | None = None,
    ddof: float = 0,
    *,
    keepdims: bool = False,
) -> floating | ndarray: ...
@overload
def std(
    a: _Like,
    axis: None = None,
    ddof: float = 0,
    *,
    keepdims: Literal[False] = False,
) -> floating: ...
@overload
def std(
    a: _Like,
    axis: _Axis | None = None,
    ddof: float = 0,
    *,
    keepdims: Literal[True],
) -> ndarray: ...
@overload
def std(
    a: _Like,
    axis: _Axis | None = None,
    ddof: float = 0,
    *,
    keepdims: bool = False,
) -> floating | ndarray: ...
@overload
def percentile(
    a: _Like, q: float, axis: None = None, *, keepdims: Literal[False] = False
) -> _Numeric: ...
@overload
def percentile(
    a: _Like, q: float, axis: _Axis | None = None, *, keepdims: Literal[True]
) -> ndarray: ...
@overload
def percentile(
    a: _Like, q: float, axis: _Axis | None = None, *, keepdims: bool = False
) -> _Numeric | ndarray: ...
def median(
    a: _Like,
    axis: _Axis | None = None,
    out: ndarray | None = None,
    overwrite_input: bool = False,
    keepdims: bool = False,
) -> _Numeric | ndarray: ...
@overload
def argmin(
    a: _Like, axis: None = None, *, keepdims: Literal[False] = False
) -> int64: ...
@overload
def argmin(
    a: _Like, axis: int | None = None, *, keepdims: Literal[True]
) -> ndarray: ...
@overload
def argmin(
    a: _Like, axis: int | None = None, *, keepdims: bool = False
) -> int64 | ndarray: ...
@overload
def argmax(
    a: _Like, axis: None = None, *, keepdims: Literal[False] = False
) -> int64: ...
@overload
def argmax(
    a: _Like, axis: int | None = None, *, keepdims: Literal[True]
) -> ndarray: ...
@overload
def argmax(
    a: _Like, axis: int | None = None, *, keepdims: bool = False
) -> int64 | ndarray: ...
def sort(a: _Like, axis: int = -1) -> ndarray: ...
def argsort(a: _Like, axis: int = -1) -> ndarray: ...
def unique(a: _Like) -> ndarray: ...
@overload
def nanmin(
    a: _Like, axis: None = None, *, keepdims: Literal[False] = False
) -> _Numeric: ...
@overload
def nanmin(
    a: _Like, axis: _Axis | None = None, *, keepdims: Literal[True]
) -> ndarray: ...
@overload
def nanmin(
    a: _Like, axis: _Axis | None = None, *, keepdims: bool = False
) -> _Numeric | ndarray: ...
@overload
def nanmax(
    a: _Like, axis: None = None, *, keepdims: Literal[False] = False
) -> _Numeric: ...
@overload
def nanmax(
    a: _Like, axis: _Axis | None = None, *, keepdims: Literal[True]
) -> ndarray: ...
@overload
def nanmax(
    a: _Like, axis: _Axis | None = None, *, keepdims: bool = False
) -> _Numeric | ndarray: ...
@overload
def nanmedian(
    a: _Like, axis: None = None, *, keepdims: Literal[False] = False
) -> _Numeric: ...
@overload
def nanmedian(
    a: _Like, axis: _Axis | None = None, *, keepdims: Literal[True]
) -> ndarray: ...
@overload
def nanmedian(
    a: _Like, axis: _Axis | None = None, *, keepdims: bool = False
) -> _Numeric | ndarray: ...
@overload
def all(
    a: _Like, axis: None = None, *, keepdims: Literal[False] = False
) -> bool: ...
@overload
def all(
    a: _Like, axis: _Axis | None = None, *, keepdims: Literal[True]
) -> ndarray: ...
@overload
def all(
    a: _Like, axis: _Axis | None = None, *, keepdims: bool = False
) -> bool | ndarray: ...
@overload
def any(
    a: _Like, axis: None = None, *, keepdims: Literal[False] = False
) -> bool: ...
@overload
def any(
    a: _Like, axis: _Axis | None = None, *, keepdims: Literal[True]
) -> ndarray: ...
@overload
def any(
    a: _Like, axis: _Axis | None = None, *, keepdims: bool = False
) -> bool | ndarray: ...
