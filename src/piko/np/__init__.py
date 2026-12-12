"""Pure-Python numeric arrays for small tables on CPython."""

from math import inf as inf
from math import nan as nan
from math import pi as pi

from piko.np import linalg, random
from piko.np._array import array, asarray, ndarray
from piko.np._creation import (
    arange,
    concatenate,
    eye,
    full,
    hstack,
    linspace,
    ones,
    ravel,
    reshape,
    squeeze,
    stack,
    transpose,
    vstack,
    zeros,
)
from piko.np._dtype import dtype
from piko.np._ops import (
    abs,
    clip,
    cos,
    dot,
    exp,
    greater,
    isfinite,
    isnan,
    log,
    matmul,
    round,
    sin,
    sqrt,
    where,
)
from piko.np._reduce import (
    argmax,
    argmin,
    argsort,
    max,
    mean,
    median,
    min,
    nanmean,
    nansum,
    percentile,
    sort,
    std,
    sum,
    unique,
    var,
)

newaxis = None
bool_ = "bool"
int8 = "int8"
int16 = "int16"
int32 = "int32"
int64 = "int64"
uint8 = "uint8"
uint16 = "uint16"
uint32 = "uint32"
uint64 = "uint64"
float16 = "float16"
float32 = "float32"
float64 = "float64"

__all__ = [
    "abs",
    "arange",
    "argmax",
    "argmin",
    "argsort",
    "array",
    "asarray",
    "bool_",
    "clip",
    "concatenate",
    "cos",
    "dot",
    "dtype",
    "exp",
    "eye",
    "float16",
    "float32",
    "float64",
    "full",
    "greater",
    "hstack",
    "inf",
    "int8",
    "int16",
    "int32",
    "int64",
    "isfinite",
    "isnan",
    "linalg",
    "linspace",
    "log",
    "matmul",
    "max",
    "mean",
    "median",
    "min",
    "nan",
    "nanmean",
    "nansum",
    "ndarray",
    "newaxis",
    "ones",
    "percentile",
    "pi",
    "random",
    "ravel",
    "reshape",
    "round",
    "sin",
    "sort",
    "sqrt",
    "squeeze",
    "stack",
    "std",
    "sum",
    "transpose",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "unique",
    "var",
    "vstack",
    "where",
    "zeros",
]
