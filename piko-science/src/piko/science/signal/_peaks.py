"""One-dimensional peak detection and geometry."""

import itertools
import math
from bisect import bisect_left, bisect_right
from collections import deque

from piko.np._array import _view
from piko.science._axis import real_array


def _signal(x):
    a = real_array(x)
    if a.ndim != 1:
        raise ValueError("Expected a one-dimensional signal")
    return list(map(float, a._flat()))


def _indices(peaks, length):
    a = real_array(peaks)
    if a.ndim != 1 or (a.size and a.dtype.kind not in "iu"):
        raise ValueError("Expected a one-dimensional array of integer indices")
    result = list(a._flat())
    if any(p < 0 or p >= length for p in result):
        raise ValueError("Peak index outside the signal")
    return result


def _array(data, integer=False):
    return _view(data, (len(data),), "int64" if integer else "float64")


def _maxima(x):
    # A plateau is a single peak, rounded down to its middle sample.
    i = 1
    end = len(x) - 1
    while i < end:
        if x[i - 1] < x[i]:
            start = i
            while i < end and x[i + 1] == x[i]:
                i += 1
            if i < end and x[i] > x[i + 1]:
                yield (start + i) // 2, start, i
        i += 1


def _bases(x, peaks, step, radius):
    # Sweep from the outside in. When another peak lies on a search
    # path, its entire explored range can be skipped if it fits inside
    # our window. Strict comparison keeps the closest tied minimum.
    known = {}
    bases = []
    end = len(x) - 1 if step > 0 else 0
    minima = deque()
    cursor = end
    for p in peaks:
        limit = min(p + radius, end) if step > 0 else max(p - radius, end)
        i = base = p
        while i != limit:
            i += step
            if not x[i] <= x[p]:
                i -= step
                break
            if x[i] < x[base]:
                base = i
            if i in known:
                other, stop = known[i]
                if (stop - limit) * step <= 0:
                    if x[other] < x[base]:
                        base = other
                    i = stop
                else:
                    # The cached search crossed our window boundary.
                    # Its minimum is usable only if still inside. Otherwise
                    # maintain a monotone deque for clipped windows, visiting
                    # each sample at most once in the direction of the sweep.
                    if (other - limit) * step <= 0:
                        if x[other] < x[base]:
                            base = other
                    else:
                        while minima and (minima[0] - limit) * step > 0:
                            minima.popleft()
                        if (cursor - limit) * step > 0:
                            cursor = limit
                        while (cursor - p) * step >= 0:
                            while minima and x[minima[-1]] >= x[cursor]:
                                minima.pop()
                            minima.append(cursor)
                            cursor -= step
                        base = minima[0]
                    i = limit
        known[p] = base, i
        bases.append(base)
    return bases


def _prominences(x, peaks, wlen):
    if wlen is not None and not wlen > 1:
        raise ValueError("wlen must be greater than 1")
    radius = len(x) if wlen is None else math.ceil(wlen) // 2
    if not all(a < b for a, b in itertools.pairwise(peaks)):
        order = sorted(set(peaks))
        heights, left, right = _prominences(x, order, wlen)
        positions = dict(zip(order, range(len(order))))
        return tuple(
            [column[positions[p]] for p in peaks]
            for column in (heights, left, right)
        )
    left = _bases(x, peaks, -1, radius)
    right = _bases(x, reversed(peaks), 1, radius)
    right.reverse()
    heights = [x[p] - max(x[l], x[r]) for p, l, r in zip(peaks, left, right)]
    return heights, left, right


def peak_prominences(x, peaks, wlen=None):
    """Measure peak heights above the higher of their two surrounding bases."""
    data = _signal(x)
    indices = _indices(peaks, len(data))
    heights, left, right = _prominences(data, indices, wlen)
    return _array(heights), _array(left, True), _array(right, True)


def _widths(x, peaks, rel_height, prominences, left, right):
    if not rel_height >= 0:
        raise ValueError("rel_height must be non-negative")
    widths, heights, starts, ends = [], [], [], []
    for p, prom, lo, hi in zip(peaks, prominences, left, right, strict=True):
        if prom < 0 or not 0 <= lo <= p <= hi < len(x):
            raise ValueError("Invalid prominence data")
        height = x[p] - prom * rel_height
        i = j = p
        while i > lo and x[i] > height:
            i -= 1
        while j < hi and x[j] > height:
            j += 1
        start = float(i)
        end = float(j)
        if x[i] < height:
            start += (height - x[i]) / (x[i + 1] - x[i])
        if x[j] < height:
            end -= (height - x[j]) / (x[j - 1] - x[j])
        widths.append(end - start)
        heights.append(height)
        starts.append(start)
        ends.append(end)
    return widths, heights, starts, ends


def peak_widths(x, peaks, rel_height=0.5, prominence_data=None, wlen=None):
    """Return widths, evaluation heights and interpolated crossing positions."""
    data = _signal(x)
    indices = _indices(peaks, len(data))
    if prominence_data is None:
        geometry = _prominences(data, indices, wlen)
    else:
        heights, left, right = prominence_data
        geometry = (
            _signal(heights),
            _indices(left, len(data)),
            _indices(right, len(data)),
        )
    return tuple(
        _array(col) for col in _widths(data, indices, rel_height, *geometry)
    )


def _bounds(condition, n):
    if isinstance(condition, (tuple, list)) and len(condition) == 2:
        low, high = condition
    else:
        low, high = condition, None

    def bound(value):
        if value is None or isinstance(value, (int, float)):
            return value
        values = _signal(value)
        if len(values) != n:
            raise ValueError("Condition array must match signal length")
        return values

    return bound(low), bound(high)


def _separated(x, peaks, distance):
    # A kept peak excludes its open neighbourhood. Kept intervals can
    # overlap at most twice, bounding the total cost of slice writes.
    keep = bytearray([1]) * len(peaks)
    order = sorted(range(len(peaks)), key=lambda i: x[peaks[i]])
    for i in reversed(order):
        if keep[i]:
            left = bisect_right(peaks, peaks[i] - distance, 0, i)
            right = bisect_left(peaks, peaks[i] + distance, i + 1)
            keep[left:right] = bytes(right - left)
            keep[i] = 1
    return [i for i, flag in enumerate(keep) if flag]


def find_peaks(
    x,
    height=None,
    threshold=None,
    distance=None,
    prominence=None,
    width=None,
    wlen=None,
    rel_height=0.5,
    plateau_size=None,
):
    """Find local maxima and filter by inclusive conditions in SciPy order."""
    data = _signal(x)
    if distance is not None and distance < 1:
        raise ValueError("distance must be at least 1")
    peaks, left, right = [], [], []
    for p, lo, hi in _maxima(data):
        peaks.append(p)
        if plateau_size is not None:
            left.append(lo)
            right.append(hi)

    props = {}

    def select(indices):
        nonlocal peaks
        peaks = [peaks[i] for i in indices]
        for name, values in props.items():
            props[name] = [values[i] for i in indices]

    def apply(condition, values, upper_values=None):
        low, high = _bounds(condition, len(data))
        if low is high is None:
            return
        if upper_values is None:
            upper_values = values
        selected = []
        for i, p in enumerate(peaks):
            lo = low[p] if isinstance(low, list) else low
            hi = high[p] if isinstance(high, list) else high
            if (lo is None or values[i] >= lo) and (
                hi is None or upper_values[i] <= hi
            ):
                selected.append(i)
        select(selected)

    if plateau_size is not None:
        sizes = [r - l + 1 for l, r in zip(left, right)]
        props.update(plateau_sizes=sizes, left_edges=left, right_edges=right)
        apply(plateau_size, sizes)
    if height is not None:
        props["peak_heights"] = [data[p] for p in peaks]
        apply(height, props["peak_heights"])
    if threshold is not None:
        lt = [data[p] - data[p - 1] for p in peaks]
        rt = [data[p] - data[p + 1] for p in peaks]
        props.update(left_thresholds=lt, right_thresholds=rt)
        apply(threshold, list(map(min, lt, rt)), list(map(max, lt, rt)))
    if distance is not None:
        select(_separated(data, peaks, math.ceil(distance)))
    if prominence is not None or width is not None:
        prom, lbase, rbase = _prominences(data, peaks, wlen)
        props.update(prominences=prom, left_bases=lbase, right_bases=rbase)
        if prominence is not None:
            apply(prominence, prom)
    if width is not None:
        widths, levels, starts, ends = _widths(
            data,
            peaks,
            rel_height,
            props["prominences"],
            props["left_bases"],
            props["right_bases"],
        )
        props.update(
            widths=widths,
            width_heights=levels,
            left_ips=starts,
            right_ips=ends,
        )
        apply(width, widths)
    integer = {
        "plateau_sizes",
        "left_edges",
        "right_edges",
        "left_bases",
        "right_bases",
    }
    return _array(peaks, True), {
        key: _array(col, key in integer) for key, col in props.items()
    }
