from typing import Literal, overload

from . import _Axis, _Like, floating, ndarray

@overload
def norm(
    x: _Like, axis: None = None, *, keepdims: Literal[False] = False
) -> floating: ...
@overload
def norm(
    x: _Like, axis: _Axis | None = None, *, keepdims: Literal[True]
) -> ndarray: ...
@overload
def norm(
    x: _Like, axis: _Axis | None = None, *, keepdims: bool = False
) -> floating | ndarray: ...
