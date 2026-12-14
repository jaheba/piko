"""Discrete Fourier transforms, frequency bins and shifts."""

import math
import operator

from piko.np._array import _axes
from piko.science._axis import Vectors, floats, numeric_array, real_array
from piko.science._fast_len import next_fast_len, prev_fast_len
from piko.science._fft import (
    forward,
    input_scale,
    inverse,
    real_forward,
    real_inverse,
)
from piko.science._trig import kernel as _trig_kernel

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


def _transform(
    x, n, axis, norm, workers, plan, *, real, backward, hermitian=False
):
    if workers not in (None, 1) or plan is not None:
        raise NotImplementedError(
            "Only single-worker transforms without plans are supported"
        )
    if norm not in (None, "backward", "forward", "ortho"):
        raise ValueError("Invalid FFT normalization")
    if axis is None:
        raise TypeError("Expected an integer axis")
    # For Hermitian transforms the one-sided input belongs to the
    # forward direction. Conjugate only on the shortened axis.
    reverse = backward != hermitian
    a = real_array(x) if real and not reverse else numeric_array(x)
    vectors = Vectors(a, axis)
    if n is None:
        n = 2 * (vectors.length - 1) if real and reverse else vectors.length
    n = operator.index(n)
    if n < 1:
        raise ValueError("Expected a positive transform length")
    size = n // 2 + 1 if real and reverse else n
    length = n // 2 + 1 if real and not reverse else n
    if norm == "ortho":
        scale = 1 / math.sqrt(n)
    else:
        scale = 1 / n if backward != (norm == "forward") else 1.0
    data = []
    for row in vectors:
        if len(row) > size:
            row = row[:size]
        elif len(row) < size:
            row += (0.0,) * (size - len(row))
        multiplier = (
            input_scale(row) if a.dtype in ("float64", "complex128") else 1.0
        )
        if multiplier != 1.0:
            row = [v * multiplier for v in row]
        if real:
            if hermitian and reverse:
                row = [v.conjugate() for v in row]
            values = real_inverse(row, n) if reverse else real_forward(row)
            if hermitian and not reverse:
                values = [v.conjugate() for v in values]
        else:
            values = inverse(row) if backward else forward(row)
        output_scale = scale / multiplier
        if output_scale != 1:
            data.extend(v * output_scale for v in values)
        else:
            data.extend(values)
    single = a.dtype in ("float32", "complex64")
    if real and reverse:
        dtype = "float32" if single else "float64"
    else:
        dtype = "complex64" if single else "complex128"
    return vectors.restore(data, length, dtype=dtype)


def fft(
    x,
    n=None,
    axis=-1,
    norm=None,
    overwrite_x=False,
    workers=None,
    *,
    plan=None,
):
    """Compute a complex forward discrete Fourier transform."""
    return _transform(
        x, n, axis, norm, workers, plan, real=False, backward=False
    )


def ifft(
    x,
    n=None,
    axis=-1,
    norm=None,
    overwrite_x=False,
    workers=None,
    *,
    plan=None,
):
    """Invert a complex discrete Fourier transform."""
    return _transform(
        x, n, axis, norm, workers, plan, real=False, backward=True
    )


def rfft(
    x,
    n=None,
    axis=-1,
    norm=None,
    overwrite_x=False,
    workers=None,
    *,
    plan=None,
):
    """Return the nonnegative frequencies of a real signal."""
    return _transform(
        x, n, axis, norm, workers, plan, real=True, backward=False
    )


def irfft(
    x,
    n=None,
    axis=-1,
    norm=None,
    overwrite_x=False,
    workers=None,
    *,
    plan=None,
):
    """Reconstruct a real signal from its nonnegative frequencies."""
    return _transform(
        x, n, axis, norm, workers, plan, real=True, backward=True
    )


def _bins(n, d, xp, device, onesided):
    if xp is not None or device is not None:
        raise NotImplementedError(
            "Only the default array backend is supported"
        )
    n = operator.index(n)
    if n < 1:
        raise ValueError("Expected a positive transform length")
    step = 1 / (n * d)
    if onesided:
        return floats([k * step for k in range(n // 2 + 1)], (n // 2 + 1,))
    return floats(
        [step * (k if k < (n + 1) // 2 else k - n) for k in range(n)], (n,)
    )


def fftfreq(n, d=1.0, *, xp=None, device=None):
    """Return frequencies in cycles per unit of sample spacing."""
    return _bins(n, d, xp, device, False)


def rfftfreq(n, d=1.0, *, xp=None, device=None):
    """Return nonnegative frequencies including the even-length Nyquist bin."""
    return _bins(n, d, xp, device, True)


def _shift(x, axes, reverse):
    a = numeric_array(x)
    if axes is None:
        axes = tuple(range(a.ndim))
    if isinstance(axes, list):
        axes = tuple(axes)
    for axis in _axes(axes, a.ndim):
        vectors = Vectors(a, axis)
        mid = (vectors.length + int(not reverse)) // 2
        data = []
        for row in vectors:
            data.extend(row[mid:])
            data.extend(row[:mid])
        a = vectors.restore(data, vectors.length, dtype=a.dtype)
    return a


def fftshift(x, axes=None):
    """Move the zero-frequency component to the center of selected axes."""
    return _shift(x, axes, False)


def ifftshift(x, axes=None):
    """Undo a frequency shift, including for odd lengths."""
    return _shift(x, axes, True)


def _dimensions(a, s, axes):
    if s is not None:
        s = tuple(s) if isinstance(s, (list, tuple)) else (operator.index(s),)
        if len(s) > a.ndim:
            raise ValueError("Too many transform dimensions")
    if axes is None:
        count = a.ndim if s is None else len(s)
        axes = tuple(range(a.ndim - count, a.ndim))
    axes = _axes(tuple(axes) if isinstance(axes, list) else axes, a.ndim)
    if s is not None and len(s) != len(axes):
        raise ValueError("Shape and axes must have the same length")
    if s is None:
        lengths = [None] * len(axes)
    else:
        lengths = [
            a.shape[i] if size == -1 else size for i, size in zip(axes, s)
        ]
    return axes, lengths


def _trig(x, kind, n, axis, norm, workers, orthogonalize, *, sine, backward):
    if workers not in (None, 1):
        raise NotImplementedError(
            "Only single-worker transforms are supported"
        )
    if norm not in (None, "backward", "forward", "ortho"):
        raise ValueError("Invalid FFT normalization")
    if kind not in (1, 2, 3, 4):
        raise ValueError("Expected transform type 1, 2, 3 or 4")
    a = numeric_array(x)
    vectors = Vectors.along(a, axis)
    n = vectors.length if n is None else operator.index(n)
    if n < 1 or (n == 1 and kind == 1 and not sine):
        raise ValueError(
            "DCT-I needs at least two samples, other transforms need one"
        )
    if orthogonalize is None:
        orthogonalize = norm == "ortho"
    # Types II and III are an inverse pair. Types I and IV are self-inverse.
    if backward and kind in (2, 3):
        kind = 5 - kind
    size = 2 * n
    if kind == 1:
        size += 2 if sine else -2
    if norm == "ortho":
        scale = 1 / math.sqrt(size)
    else:
        scale = 1 / size if backward != (norm == "forward") else 1.0
    transform = _trig_kernel(n, kind, sine, orthogonalize)
    complex_data = a.dtype.kind == "c"
    dtype = "complex128" if complex_data else "float64"
    if a.dtype in ("float32", "complex64"):
        dtype = a.dtype
    data = []
    for row in vectors:
        if len(row) > n:
            row = row[:n]
        elif len(row) < n:
            row += (0.0,) * (n - len(row))
        if complex_data:
            re = transform([v.real for v in row])
            im = transform([v.imag for v in row])
            values = map(complex, re, im)
        else:
            values = transform(list(row))
        if scale == 1.0:
            data.extend(values)
        else:
            data.extend(v * scale for v in values)
    return vectors.restore(data, n, dtype=dtype)


def _trign(x, kind, s, axes, norm, workers, orthogonalize, *, sine, backward):
    a = numeric_array(x)
    axes, lengths = _dimensions(a, s, axes)
    for axis, n in zip(axes, lengths):
        a = _trig(
            a,
            kind,
            n,
            axis,
            norm,
            workers,
            orthogonalize,
            sine=sine,
            backward=backward,
        )
    return a


def dct(
    x,
    type=2,
    n=None,
    axis=-1,
    norm=None,
    overwrite_x=False,
    workers=None,
    orthogonalize=None,
):
    """Compute a discrete cosine transform along one axis."""
    return _trig(
        x,
        type,
        n,
        axis,
        norm,
        workers,
        orthogonalize,
        sine=False,
        backward=False,
    )


def dctn(
    x,
    type=2,
    s=None,
    axes=None,
    norm=None,
    overwrite_x=False,
    workers=None,
    *,
    orthogonalize=None,
):
    """Compute a discrete cosine transform along selected axes."""
    return _trign(
        x,
        type,
        s,
        axes,
        norm,
        workers,
        orthogonalize,
        sine=False,
        backward=False,
    )


def dst(
    x,
    type=2,
    n=None,
    axis=-1,
    norm=None,
    overwrite_x=False,
    workers=None,
    orthogonalize=None,
):
    """Compute a discrete sine transform along one axis."""
    return _trig(
        x,
        type,
        n,
        axis,
        norm,
        workers,
        orthogonalize,
        sine=True,
        backward=False,
    )


def dstn(
    x,
    type=2,
    s=None,
    axes=None,
    norm=None,
    overwrite_x=False,
    workers=None,
    orthogonalize=None,
):
    """Compute a discrete sine transform along selected axes."""
    return _trign(
        x,
        type,
        s,
        axes,
        norm,
        workers,
        orthogonalize,
        sine=True,
        backward=False,
    )


def idct(
    x,
    type=2,
    n=None,
    axis=-1,
    norm=None,
    overwrite_x=False,
    workers=None,
    orthogonalize=None,
):
    """Invert a discrete cosine transform along one axis."""
    return _trig(
        x,
        type,
        n,
        axis,
        norm,
        workers,
        orthogonalize,
        sine=False,
        backward=True,
    )


def idctn(
    x,
    type=2,
    s=None,
    axes=None,
    norm=None,
    overwrite_x=False,
    workers=None,
    orthogonalize=None,
):
    """Invert a discrete cosine transform along selected axes."""
    return _trign(
        x,
        type,
        s,
        axes,
        norm,
        workers,
        orthogonalize,
        sine=False,
        backward=True,
    )


def idst(
    x,
    type=2,
    n=None,
    axis=-1,
    norm=None,
    overwrite_x=False,
    workers=None,
    orthogonalize=None,
):
    """Invert a discrete sine transform along one axis."""
    return _trig(
        x,
        type,
        n,
        axis,
        norm,
        workers,
        orthogonalize,
        sine=True,
        backward=True,
    )


def idstn(
    x,
    type=2,
    s=None,
    axes=None,
    norm=None,
    overwrite_x=False,
    workers=None,
    orthogonalize=None,
):
    """Invert a discrete sine transform along selected axes."""
    return _trign(
        x,
        type,
        s,
        axes,
        norm,
        workers,
        orthogonalize,
        sine=True,
        backward=True,
    )


def _nd(x, s, axes, norm, workers, plan, *, real, backward, hermitian=False):
    a = numeric_array(x)
    axes, lengths = _dimensions(a, s, axes)
    if not axes:
        if real:
            raise ValueError("Real transforms require at least one axis")
        return a
    # Only the final transform axis uses a one-sided spectrum. Reduce it
    # first on forward transforms and restore it last on the inverse.
    order = (
        range(len(axes))
        if backward != hermitian
        else reversed(range(len(axes)))
    )
    for i in order:
        a = _transform(
            a,
            lengths[i],
            axes[i],
            norm,
            workers,
            plan,
            real=real and i == len(axes) - 1,
            hermitian=hermitian and i == len(axes) - 1,
            backward=backward,
        )
    return a


def fftn(
    x,
    s=None,
    axes=None,
    norm=None,
    overwrite_x=False,
    workers=None,
    *,
    plan=None,
):
    """Apply the forward complex Fourier transform over selected axes."""
    return _nd(x, s, axes, norm, workers, plan, real=False, backward=False)


def ifftn(
    x,
    s=None,
    axes=None,
    norm=None,
    overwrite_x=False,
    workers=None,
    *,
    plan=None,
):
    """Apply the inverse complex Fourier transform over selected axes."""
    return _nd(x, s, axes, norm, workers, plan, real=False, backward=True)


def rfftn(
    x,
    s=None,
    axes=None,
    norm=None,
    overwrite_x=False,
    workers=None,
    *,
    plan=None,
):
    """Apply the forward real Fourier transform over selected axes."""
    return _nd(x, s, axes, norm, workers, plan, real=True, backward=False)


def irfftn(
    x,
    s=None,
    axes=None,
    norm=None,
    overwrite_x=False,
    workers=None,
    *,
    plan=None,
):
    """Apply the inverse real Fourier transform over selected axes."""
    return _nd(x, s, axes, norm, workers, plan, real=True, backward=True)


def fft2(
    x,
    s=None,
    axes=(-2, -1),
    norm=None,
    overwrite_x=False,
    workers=None,
    *,
    plan=None,
):
    """Apply the forward complex Fourier transform on the last two axes by default."""
    return _nd(x, s, axes, norm, workers, plan, real=False, backward=False)


def ifft2(
    x,
    s=None,
    axes=(-2, -1),
    norm=None,
    overwrite_x=False,
    workers=None,
    *,
    plan=None,
):
    """Apply the inverse complex Fourier transform on the last two axes by default."""
    return _nd(x, s, axes, norm, workers, plan, real=False, backward=True)


def rfft2(
    x,
    s=None,
    axes=(-2, -1),
    norm=None,
    overwrite_x=False,
    workers=None,
    *,
    plan=None,
):
    """Apply the forward real Fourier transform on the last two axes by default."""
    return _nd(x, s, axes, norm, workers, plan, real=True, backward=False)


def irfft2(
    x,
    s=None,
    axes=(-2, -1),
    norm=None,
    overwrite_x=False,
    workers=None,
    *,
    plan=None,
):
    """Apply the inverse real Fourier transform on the last two axes by default."""
    return _nd(x, s, axes, norm, workers, plan, real=True, backward=True)


def hfft(
    x,
    n=None,
    axis=-1,
    norm=None,
    overwrite_x=False,
    workers=None,
    *,
    plan=None,
):
    """Transform a one-sided Hermitian signal to a real spectrum."""
    return _transform(
        x,
        n,
        axis,
        norm,
        workers,
        plan,
        real=True,
        backward=False,
        hermitian=True,
    )


def ihfft(
    x,
    n=None,
    axis=-1,
    norm=None,
    overwrite_x=False,
    workers=None,
    *,
    plan=None,
):
    """Recover a one-sided Hermitian signal from a real spectrum."""
    return _transform(
        x,
        n,
        axis,
        norm,
        workers,
        plan,
        real=True,
        backward=True,
        hermitian=True,
    )


def hfft2(
    x,
    s=None,
    axes=(-2, -1),
    norm=None,
    overwrite_x=False,
    workers=None,
    *,
    plan=None,
):
    """Transform a one-sided Hermitian signal to a real spectrum in two dimensions."""
    return _nd(
        x,
        s,
        axes,
        norm,
        workers,
        plan,
        real=True,
        backward=False,
        hermitian=True,
    )


def ihfft2(
    x,
    s=None,
    axes=(-2, -1),
    norm=None,
    overwrite_x=False,
    workers=None,
    *,
    plan=None,
):
    """Recover a one-sided Hermitian signal from a real spectrum in two dimensions."""
    return _nd(
        x,
        s,
        axes,
        norm,
        workers,
        plan,
        real=True,
        backward=True,
        hermitian=True,
    )


def hfftn(
    x,
    s=None,
    axes=None,
    norm=None,
    overwrite_x=False,
    workers=None,
    *,
    plan=None,
):
    """Transform a one-sided Hermitian signal to a real spectrum along selected axes."""
    return _nd(
        x,
        s,
        axes,
        norm,
        workers,
        plan,
        real=True,
        backward=False,
        hermitian=True,
    )


def ihfftn(
    x,
    s=None,
    axes=None,
    norm=None,
    overwrite_x=False,
    workers=None,
    *,
    plan=None,
):
    """Recover a one-sided Hermitian signal from a real spectrum along selected axes."""
    return _nd(
        x,
        s,
        axes,
        norm,
        workers,
        plan,
        real=True,
        backward=True,
        hermitian=True,
    )
