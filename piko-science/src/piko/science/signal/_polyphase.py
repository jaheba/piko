"""Sample-rate changes by decimated, phase-specific FIR convolutions."""

import math
import operator
import statistics
from functools import lru_cache

from piko.np._dtype import _promote
from piko.science._axis import Vectors, numeric_array
from piko.science.signal._fir import firwin


def _extend(row, width, mode, cval):
    if not width:
        return row
    if mode == "constant":
        edge = (cval,) * width
        return edge + row + edge
    if mode == "edge" or len(row) == 1:
        return (row[0],) * width + row + (row[-1],) * width
    if mode in ("line", "smooth"):
        if mode == "line":
            left = right = (row[-1] - row[0]) / (len(row) - 1)
        else:
            left, right = row[1] - row[0], row[-1] - row[-2]
        prefix = tuple(row[0] - left * j for j in range(width, 0, -1))
        suffix = tuple(row[-1] + right * j for j in range(1, width + 1))
        return prefix + row + suffix

    n = len(row)

    def lookup(j):
        if mode == "wrap":
            return row[j % n]
        period = 2 * n if mode == "symmetric" else 2 * n - 2
        k = j % period
        if k >= n:
            k = period - k - int(mode == "symmetric")
        return row[k]

    return (
        tuple(map(lookup, range(-width, 0)))
        + row
        + tuple(map(lookup, range(n, n + width)))
    )


_REDUCTIONS = {
    "mean": statistics.fmean,
    "median": statistics.median,
    "maximum": max,
    "minimum": min,
}
_MODES = ("constant", "edge", "reflect", "symmetric", "wrap", "line", "smooth")


def _run(rows, taps, dtype, up, down, start, length, mode, cval):
    reduce = _REDUCTIONS.get(mode)
    if reduce:
        if rows.dtype.kind == "c":
            raise NotImplementedError(
                "Statistical padding requires real input"
            )
        mode = "constant"
    if mode not in _MODES:
        raise ValueError(f"Unknown extension mode {mode!r}")
    cast = complex if dtype.startswith("complex") else float
    taps = tuple(map(cast, taps))
    # A nonzero sample in the conceptual upsampled vector occurs at every
    # multiple of up. Only one residue class of taps contributes per output.
    # Avoid allocating empty phases for up factors larger than the kernel.
    phases = [taps[j::up][::-1] for j in range(min(up, len(taps)))]
    width = (len(taps) + up - 2) // up
    offset = width + 1
    ticks = range(start, start + down * length, down)
    result = []
    dot = math.sumprod
    zero = cast(0)
    for row in rows:
        center = zero
        if reduce:
            center = reduce(row)
            row = tuple(v - center for v in row)
        data = _extend(row, width, mode, cast(cval))
        for t in ticks:
            end, phase = divmod(t, up)
            if phase >= len(phases):
                result.append(center)
                continue
            coeffs = phases[phase]
            end += offset
            result.append(dot(data[end - len(coeffs) : end], coeffs) + center)
    return rows.restore(result, length, dtype=dtype)


def _rates(x, axis, up, down):
    up, down = operator.index(up), operator.index(down)
    if up < 1 or down < 1:
        raise ValueError("Both rate factors must be positive integers")
    rows = Vectors.along(numeric_array(x), axis)
    if not rows.length:
        raise ValueError("Expected a nonempty sample axis")
    return rows, up, down


def _taps(h):
    kernel = numeric_array(h)
    if kernel.ndim != 1 or not kernel.size:
        raise ValueError("Expected a nonempty filter vector")
    return tuple(kernel._flat()), kernel.dtype


def upfirdn(h, x, up=1, down=1, axis=-1, mode="constant", cval=0):
    """Upsample, convolve and downsample without inserting explicit zeros."""
    rows, up, down = _rates(x, axis, up, down)
    taps, dtype = _taps(h)
    dtype = _promote(_promote(dtype, rows.dtype), "float32")
    length = ((rows.length - 1) * up + len(taps) - 1) // down + 1
    if mode not in _MODES:
        raise ValueError(f"Unknown extension mode {mode!r}")
    return _run(rows, taps, dtype, up, down, 0, length, mode, cval)


def _lowpass(rate):
    return tuple(
        firwin(20 * rate + 1, 1 / rate, window=("kaiser", 5.0))._flat()
    )


# Reuse small default filters across channels and repeated conversions.
_cached_lowpass = lru_cache(maxsize=8)(_lowpass)


def resample_poly(
    x, up, down, axis=0, window=("kaiser", 5.0), padtype="constant", cval=None
):
    """Resample by a rational factor using a centered polyphase filter."""
    rows, up, down = _rates(x, axis, up, down)
    if cval is not None and padtype != "constant":
        raise ValueError("cval only applies to constant padding")
    divisor = math.gcd(up, down)
    up, down = up // divisor, down // divisor
    if up == down:
        return numeric_array(x).copy()
    rate = max(up, down)
    if isinstance(window, (tuple, str, float, int)):
        if window == ("kaiser", 5.0):
            taps = _cached_lowpass(rate) if rate <= 160 else _lowpass(rate)
        else:
            taps = tuple(
                firwin(20 * rate + 1, 1 / rate, window=window)._flat()
            )
        dtype = rows.dtype if rows.dtype.kind in "fc" else "float64"
    else:
        taps, dtype = _taps(window)
        dtype = _promote(_promote(dtype, rows.dtype), "float32")

    length = (rows.length * up + down - 1) // down
    start = (len(taps) - 1) // 2
    taps = [up * v for v in taps]
    return _run(
        rows,
        taps,
        dtype,
        up,
        down,
        start,
        length,
        padtype,
        0 if cval is None else cval,
    )
