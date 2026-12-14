"""Stateful transposed direct-form II filters and section cascades."""

import operator
from itertools import batched, repeat

from piko.np._array import _result, _view
from piko.np._dtype import _promote
from piko.science._axis import Vectors, numeric_array
from piko.science.signal._convolution import _auto, _direct, _frequency

from piko import np


def _coefficients(b, a):
    b, a = numeric_array(b), numeric_array(a)
    if a.ndim > 1 or b.ndim > 1 or not a.size or not b.size:
        raise ValueError("Expected nonempty coefficient vectors")
    denom = tuple(a._flat())
    scale = denom[0]
    if not scale:
        raise ValueError("The first denominator coefficient must be nonzero")
    size = max(a.size, b.size)

    def normalize(values):
        return tuple(v / scale for v in values) + (0.0,) * (size - len(values))

    section = normalize(tuple(b._flat())), normalize(denom)
    return [section], _promote(a.dtype, b.dtype)


def _sections(sos):
    sos = numeric_array(sos)
    if sos.ndim not in (1, 2) or sos.shape[-1] != 6 or not sos.size:
        raise ValueError("Expected one or more rows of six coefficients")
    sections = []
    for row in batched(sos._flat(), 6):
        if row[3] != 1:
            raise ValueError("The first denominator coefficient must be one")
        sections.append((row[:3], row[3:]))
    return sections, sos.dtype


def _working_dtype(dtype):
    return dtype if dtype.startswith(("float", "complex")) else "float64"


def _steady(sections):
    # For constant input, the output of one stage drives the next. Solve
    # backwards from the last delay instead of building a dense system.
    value = 1.0
    for b, a in sections:
        divisor = sum(a)
        if not divisor:
            raise ValueError("Filter has no unique steady state")
        output = value * sum(b) / divisor
        state = [0.0] * (len(a) - 1)
        delay = 0.0
        for j in range(len(a) - 1, 0, -1):
            delay += b[j] * value - a[j] * output
            state[j - 1] = delay
        yield state
        value = output


def lfilter_zi(b, a):
    """Return initial delays for steady response to a unit step."""
    sections, dtype = _coefficients(b, a)
    state = next(_steady(sections))
    return _result(state, (len(state),), _working_dtype(dtype))


def sosfilt_zi(sos):
    """Return steady unit-step delays for a cascade of second-order sections."""
    sections, dtype = _sections(sos)
    values = [z for state in _steady(sections) for z in state]
    return _result(values, (len(sections), 2), _working_dtype(dtype))


def _fir(row, b, state):
    # The unconsumed convolution tail is exactly the state for the next
    # block, even when this block is shorter than the filter.
    n = len(row)
    size = n + len(state)
    dtype = np.dtype(
        "complex128"
        if isinstance(row[0], complex) or isinstance(b[0], complex)
        else "float64"
    )
    if _auto(row, b, size, dtype) == "fft":
        data = _frequency(list(row), list(b), 0, size, dtype.kind == "c")
    else:
        data = _direct(row, b, 0, size)
    for j, delay in enumerate(state):
        data[j] += delay
    return data[:n], data[n:]


def _filter(row, section, state):
    b, a = section
    size = len(state)
    output = []
    # Keep both delays in locals in the common second-order case. Each
    # input is read once and the caller's initial conditions stay untouched.
    if size == 2:
        b0, b1, b2 = b
        _, a1, a2 = a
        first, second = state
        for x in row:
            y = b0 * x + first
            first = b1 * x + second - a1 * y
            second = b2 * x - a2 * y
            output.append(y)
        return output, (first, second)
    if size == 1:
        b0, b1 = b
        a1 = a[1]
        delay = state[0]
        for x in row:
            y = b0 * x + delay
            delay = b1 * x - a1 * y
            output.append(y)
        return output, (delay,)
    if size == 0:
        return [b[0] * x for x in row], ()

    if size >= 8 and row and not any(a[1:]):
        return _fir(row, b, state)

    delays = list(state)
    indices = range(1, size)
    for x in row:
        y = b[0] * x + delays[0]
        for j in indices:
            delays[j - 1] = b[j] * x + delays[j] - a[j] * y
        delays[-1] = b[-1] * x - a[-1] * y
        output.append(y)
    return output, delays


def _initial(zi, vectors, count, size, cascade):
    if zi is None:
        return [repeat((0.0,) * size) for _ in range(count)]
    shape = list(vectors.shape)
    shape[vectors.axis] = size
    shape = tuple(shape)
    if cascade:
        if zi.shape != (count,) + shape:
            raise ValueError(f"Expected zi.shape == {(count,) + shape}")
        return [iter(Vectors(zi[i], vectors.axis)) for i in range(count)]
    # Only lfilter expands singleton dimensions outside the sample axis.
    if zi.shape != shape:
        if (
            zi.ndim != len(shape)
            or zi.shape[vectors.axis] != size
            or any(n not in (1, m) for n, m in zip(zi.shape, shape))
        ):
            raise ValueError(f"Expected zi compatible with shape {shape}")
        strides = tuple(
            0 if n == 1 else s for n, s in zip(zi.shape, zi._strides)
        )
        zi = _view(zi._data, shape, zi.dtype, strides, zi._offset)
    return [iter(Vectors(zi, vectors.axis))]


def _stream(coefficients, x, axis, zi, cascade):
    sections, dtype = coefficients
    rows = Vectors.along(numeric_array(x), axis)
    dtype = _promote(dtype, rows.dtype)
    if zi is not None:
        zi = numeric_array(zi)
        dtype = _promote(dtype, zi.dtype)
    if not dtype.startswith(("float", "complex")):
        raise NotImplementedError("Expected floating-point or complex data")
    size = len(sections[0][0]) - 1
    # The raw output view needs homogeneous storage even when the signal
    # is integral and only the initial conditions are floating or complex.
    cast = complex if dtype.startswith("complex") else float
    sections = [
        (tuple(map(cast, b)), tuple(map(cast, a))) for b, a in sections
    ]
    states = _initial(zi, rows, len(sections), size, cascade)
    finals = [[] for _ in sections]
    values = []
    for row in rows:
        for i, section in enumerate(sections):
            row, final = _filter(row, section, next(states[i]))
            if zi is not None:
                finals[i].extend(final)
        values.extend(row)
    result = rows.restore(values, rows.length, dtype=dtype)
    if zi is None:
        return result
    delays = [rows.restore(data, size, dtype=dtype) for data in finals]
    return result, np.stack(delays) if cascade else delays[0]


def lfilter(b, a, x, axis=-1, zi=None):
    """Apply a linear filter, returning final delays when zi is supplied."""
    return _stream(_coefficients(b, a), x, axis, zi, False)


def sosfilt(sos, x, axis=-1, zi=None):
    """Filter along one axis using a cascade of second-order sections."""
    return _stream(_sections(sos), x, axis, zi, True)


def _pad(row, width, mode):
    if not width:
        return row
    if mode == "constant":
        left, right = (row[0],) * width, (row[-1],) * width
    else:
        left, right = row[width:0:-1], row[-2 : -width - 2 : -1]
        if mode == "odd":
            left = tuple(2 * row[0] - x for x in left)
            right = tuple(2 * row[-1] - x for x in right)
    return left + row + right


def _forward_backward(coefficients, x, axis, padtype, padlen, cascade):
    sections, dtype = coefficients
    rows = Vectors.along(numeric_array(x), axis)
    dtype = _working_dtype(_promote(dtype, rows.dtype))
    if padtype not in ("odd", "even", "constant", None):
        raise ValueError("Invalid padtype")
    if padtype is None:
        padlen = 0
    elif padlen is None:
        taps = len(sections[0][0])
        if cascade:
            # Trailing zeros account for first-order sections stored as
            # second-order sections when the overall order is odd.
            zeros = sum(b[2] == 0 for b, _ in sections)
            poles = sum(a[2] == 0 for _, a in sections)
            taps = 2 * len(sections) + 1 - min(zeros, poles)
        padlen = 3 * taps
    width = operator.index(padlen)
    if not 0 <= width < rows.length:
        raise ValueError(
            "padlen must be nonnegative and shorter than the signal"
        )
    initial = list(_steady(sections))
    values = []
    for row in rows:
        data = _pad(row, width, padtype)
        for _ in range(2):
            edge = data[0]
            for section, state in zip(sections, initial):
                data, _ = _filter(data, section, [v * edge for v in state])
            data.reverse()
        values.extend(data[width : width + rows.length])
    return rows.restore(values, rows.length, dtype=dtype)


def filtfilt(
    b, a, x, axis=-1, padtype="odd", padlen=None, method="pad", irlen=None
):
    """Filter forward and backward with optional endpoint extension."""
    if method != "pad" or irlen is not None:
        raise NotImplementedError("Only the padding method is supported")
    return _forward_backward(
        _coefficients(b, a), x, axis, padtype, padlen, False
    )


def sosfiltfilt(sos, x, axis=-1, padtype="odd", padlen=None):
    """Apply a cascade in both directions with optional endpoint extension."""
    return _forward_backward(_sections(sos), x, axis, padtype, padlen, True)
