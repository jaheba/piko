from typing import Literal

from piko.np import _Like, ndarray

__all__ = [
    "dct",
    "dctn",
    "dst",
    "dstn",
    "fft",
    "fft2",
    "fftfreq",
    "fftn",
    "fftshift",
    "hfft",
    "hfft2",
    "hfftn",
    "idct",
    "idctn",
    "idst",
    "idstn",
    "ifft",
    "ifft2",
    "ifftn",
    "ifftshift",
    "ihfft",
    "ihfft2",
    "ihfftn",
    "irfft",
    "irfft2",
    "irfftn",
    "next_fast_len",
    "prev_fast_len",
    "rfft",
    "rfft2",
    "rfftfreq",
    "rfftn",
]
type _Norm = Literal["forward", "backward", "ortho"] | None
type _Axes = int | tuple[int, ...] | list[int] | None

def dct(
    x: _Like,
    type: Literal[1, 2, 3, 4] = ...,
    n: int | None = ...,
    axis: int = ...,
    norm: _Norm = ...,
    overwrite_x: bool = ...,
    workers: int | None = ...,
    orthogonalize: bool | None = ...,
) -> ndarray: ...
def dctn(
    x: _Like,
    type: Literal[1, 2, 3, 4] = ...,
    s: _Axes = ...,
    axes: _Axes = ...,
    norm: _Norm = ...,
    overwrite_x: bool = ...,
    workers: int | None = ...,
    *,
    orthogonalize: bool | None = ...,
) -> ndarray: ...
def dst(
    x: _Like,
    type: Literal[1, 2, 3, 4] = ...,
    n: int | None = ...,
    axis: int = ...,
    norm: _Norm = ...,
    overwrite_x: bool = ...,
    workers: int | None = ...,
    orthogonalize: bool | None = ...,
) -> ndarray: ...
def dstn(
    x: _Like,
    type: Literal[1, 2, 3, 4] = ...,
    s: _Axes = ...,
    axes: _Axes = ...,
    norm: _Norm = ...,
    overwrite_x: bool = ...,
    workers: int | None = ...,
    orthogonalize: bool | None = ...,
) -> ndarray: ...
def idct(
    x: _Like,
    type: Literal[1, 2, 3, 4] = ...,
    n: int | None = ...,
    axis: int = ...,
    norm: _Norm = ...,
    overwrite_x: bool = ...,
    workers: int | None = ...,
    orthogonalize: bool | None = ...,
) -> ndarray: ...
def idctn(
    x: _Like,
    type: Literal[1, 2, 3, 4] = ...,
    s: _Axes = ...,
    axes: _Axes = ...,
    norm: _Norm = ...,
    overwrite_x: bool = ...,
    workers: int | None = ...,
    orthogonalize: bool | None = ...,
) -> ndarray: ...
def idst(
    x: _Like,
    type: Literal[1, 2, 3, 4] = ...,
    n: int | None = ...,
    axis: int = ...,
    norm: _Norm = ...,
    overwrite_x: bool = ...,
    workers: int | None = ...,
    orthogonalize: bool | None = ...,
) -> ndarray: ...
def idstn(
    x: _Like,
    type: Literal[1, 2, 3, 4] = ...,
    s: _Axes = ...,
    axes: _Axes = ...,
    norm: _Norm = ...,
    overwrite_x: bool = ...,
    workers: int | None = ...,
    orthogonalize: bool | None = ...,
) -> ndarray: ...
def fft(
    x: _Like,
    n: int | None = ...,
    axis: int = ...,
    norm: _Norm = ...,
    overwrite_x: bool = ...,
    workers: int | None = ...,
    *,
    plan: None = ...,
) -> ndarray: ...
def ifft(
    x: _Like,
    n: int | None = ...,
    axis: int = ...,
    norm: _Norm = ...,
    overwrite_x: bool = ...,
    workers: int | None = ...,
    *,
    plan: None = ...,
) -> ndarray: ...
def rfft(
    x: _Like,
    n: int | None = ...,
    axis: int = ...,
    norm: _Norm = ...,
    overwrite_x: bool = ...,
    workers: int | None = ...,
    *,
    plan: None = ...,
) -> ndarray: ...
def irfft(
    x: _Like,
    n: int | None = ...,
    axis: int = ...,
    norm: _Norm = ...,
    overwrite_x: bool = ...,
    workers: int | None = ...,
    *,
    plan: None = ...,
) -> ndarray: ...
def fftn(
    x: _Like,
    s: _Axes = ...,
    axes: _Axes = ...,
    norm: _Norm = ...,
    overwrite_x: bool = ...,
    workers: int | None = ...,
    *,
    plan: None = ...,
) -> ndarray: ...
def ifftn(
    x: _Like,
    s: _Axes = ...,
    axes: _Axes = ...,
    norm: _Norm = ...,
    overwrite_x: bool = ...,
    workers: int | None = ...,
    *,
    plan: None = ...,
) -> ndarray: ...
def rfftn(
    x: _Like,
    s: _Axes = ...,
    axes: _Axes = ...,
    norm: _Norm = ...,
    overwrite_x: bool = ...,
    workers: int | None = ...,
    *,
    plan: None = ...,
) -> ndarray: ...
def irfftn(
    x: _Like,
    s: _Axes = ...,
    axes: _Axes = ...,
    norm: _Norm = ...,
    overwrite_x: bool = ...,
    workers: int | None = ...,
    *,
    plan: None = ...,
) -> ndarray: ...
def fft2(
    x: _Like,
    s: _Axes = ...,
    axes: _Axes = ...,
    norm: _Norm = ...,
    overwrite_x: bool = ...,
    workers: int | None = ...,
    *,
    plan: None = ...,
) -> ndarray: ...
def ifft2(
    x: _Like,
    s: _Axes = ...,
    axes: _Axes = ...,
    norm: _Norm = ...,
    overwrite_x: bool = ...,
    workers: int | None = ...,
    *,
    plan: None = ...,
) -> ndarray: ...
def rfft2(
    x: _Like,
    s: _Axes = ...,
    axes: _Axes = ...,
    norm: _Norm = ...,
    overwrite_x: bool = ...,
    workers: int | None = ...,
    *,
    plan: None = ...,
) -> ndarray: ...
def irfft2(
    x: _Like,
    s: _Axes = ...,
    axes: _Axes = ...,
    norm: _Norm = ...,
    overwrite_x: bool = ...,
    workers: int | None = ...,
    *,
    plan: None = ...,
) -> ndarray: ...
def fftshift(x: _Like, axes: _Axes = ...) -> ndarray: ...
def ifftshift(x: _Like, axes: _Axes = ...) -> ndarray: ...
def fftfreq(
    n: int, d: float = ..., *, xp: None = ..., device: None = ...
) -> ndarray: ...
def rfftfreq(
    n: int, d: float = ..., *, xp: None = ..., device: None = ...
) -> ndarray: ...
def next_fast_len(target: int, real: bool = ...) -> int: ...
def prev_fast_len(target: int, real: bool = ...) -> int: ...
def hfft(
    x: _Like,
    n: int | None = ...,
    axis: int = ...,
    norm: _Norm = ...,
    overwrite_x: bool = ...,
    workers: int | None = ...,
    *,
    plan: None = ...,
) -> ndarray: ...
def ihfft(
    x: _Like,
    n: int | None = ...,
    axis: int = ...,
    norm: _Norm = ...,
    overwrite_x: bool = ...,
    workers: int | None = ...,
    *,
    plan: None = ...,
) -> ndarray: ...
def hfft2(
    x: _Like,
    s: _Axes = ...,
    axes: _Axes = ...,
    norm: _Norm = ...,
    overwrite_x: bool = ...,
    workers: int | None = ...,
    *,
    plan: None = ...,
) -> ndarray: ...
def ihfft2(
    x: _Like,
    s: _Axes = ...,
    axes: _Axes = ...,
    norm: _Norm = ...,
    overwrite_x: bool = ...,
    workers: int | None = ...,
    *,
    plan: None = ...,
) -> ndarray: ...
def hfftn(
    x: _Like,
    s: _Axes = ...,
    axes: _Axes = ...,
    norm: _Norm = ...,
    overwrite_x: bool = ...,
    workers: int | None = ...,
    *,
    plan: None = ...,
) -> ndarray: ...
def ihfftn(
    x: _Like,
    s: _Axes = ...,
    axes: _Axes = ...,
    norm: _Norm = ...,
    overwrite_x: bool = ...,
    workers: int | None = ...,
    *,
    plan: None = ...,
) -> ndarray: ...
