"""Binary morphology using shifts of packed Boolean image data."""

import math
import operator
from functools import lru_cache
from itertools import product

from piko.np._array import _strides, _view
from piko.science._axis import real_array
from piko.science.ndimage._components import generate_binary_structure
from piko.science.ndimage._core import anchor, dimensions, expand, target

from piko import np


def _pack(a):
    # One byte per pixel makes conversion linear and lets a single integer
    # shift move an entire image. Only the low bit of each byte is used.
    return int.from_bytes(bytes(map(bool, a._flat())), "little")


def _unpack(bits, shape, output):
    data = list(map(bool, bits.to_bytes(math.prod(shape), "little")))
    result = _view(data, shape, "bool")
    if isinstance(output, np.ndarray):
        target(result, output)
        output[...] = result
        return output
    return result


def _offsets(structure, origin, axes):
    if structure is None:
        # Construct face neighbors directly even on high-rank arrays.
        shifts = [anchor(3, v) - 1 for v in expand(origin, len(axes))]
        return [
            tuple(
                (axis, delta)
                for axis, shift in zip(axes, shifts)
                if (delta := (step if axis == active else 0) - shift)
            )
            for active, step in [
                (None, 0),
                *((axis, d) for axis in axes for d in (-1, 1)),
            ]
        ]
    structure = real_array(structure)
    if structure.ndim != len(axes) or not structure.size:
        raise RuntimeError(
            "Structure must be nonempty and match filtered axes"
        )
    shifts = dict(zip(axes, expand(origin, len(axes))))
    ordered = sorted(axes)
    center = [
        anchor(n, shifts[axis]) for n, axis in zip(structure.shape, ordered)
    ]
    positions = product(*(range(n) for n in structure.shape))
    return [
        tuple(
            (axis, i - c) for axis, i, c in zip(ordered, pos, center) if i != c
        )
        for pos, used in zip(positions, structure._flat())
        if used
    ]


def _iterate(bits, shape, offsets, iterations, mask, border, dilation):
    size = math.prod(shape)
    if not size:
        return 0
    strides = _strides(shape)
    full = int.from_bytes(b"\x01" * size, "little")
    fixed = bits & (full ^ mask) if mask is not None else 0
    sign = -1 if dilation else 1

    @lru_cache(maxsize=8)
    def valid(axis, delta):
        n, stride = shape[axis], strides[axis]
        if abs(delta) >= n:
            return 0
        # A shift across a row boundary must never wrap into the next row.
        inside = b"\x01" * ((n - abs(delta)) * stride)
        outside = bytes(abs(delta) * stride)
        block = outside + inside if delta < 0 else inside + outside
        return int.from_bytes(block * (size // len(block)), "little")

    def moves():
        for offset in offsets:
            allowed = full
            shift = 0
            for axis, delta in offset:
                allowed &= valid(axis, sign * delta)
                shift += sign * delta * strides[axis]
                if not allowed:
                    break
            yield shift * 8, allowed

    # Cache common small stencils, but avoid one image-sized mask for
    # every cell of a large structuring element.
    stencil = tuple(moves()) if len(offsets) <= 12 else None
    checkpoint = bits
    period = power = 1
    count = 0
    while True:
        updated = 0 if dilation else full
        for shift, allowed in stencil if stencil is not None else moves():
            if not allowed:
                sample = full if border else 0
            else:
                sample = (
                    bits >> shift if shift >= 0 else bits << -shift
                ) & allowed
                if border:
                    sample |= full ^ allowed
            if dilation:
                updated |= sample
            else:
                updated &= sample
        if mask is not None:
            updated = (updated & mask) | fixed
        count += 1
        if updated == bits or count == iterations:
            return updated
        if iterations < 1:
            # Off-center masks need not be monotone. Detect a periodic
            # orbit without retaining a history of image-sized states.
            if updated == checkpoint:
                raise RuntimeError(
                    "Binary operation does not reach a fixed point"
                )
            if period == power:
                checkpoint = updated
                period = 0
                power *= 2
            period += 1
        bits = updated


def _morphology(
    input,
    structure,
    iterations,
    mask,
    output,
    border_value,
    origin,
    axes,
    operations,
):
    a = real_array(input)
    selected = dimensions(axes, a.ndim)
    iterations = operator.index(iterations)
    offsets = _offsets(structure, origin, selected)
    if mask is not None:
        mask = real_array(mask)
        if mask.shape != a.shape:
            raise RuntimeError("Mask shape must match input")
        mask = _pack(mask)
    bits = _pack(a)
    for dilation in operations:
        bits = _iterate(
            bits, a.shape, offsets, iterations, mask, border_value, dilation
        )
    return _unpack(bits, a.shape, output)


def binary_erosion(
    input,
    structure=None,
    iterations=1,
    mask=None,
    output=None,
    border_value=0,
    origin=0,
    brute_force=False,
    *,
    axes=None,
):
    """Erode a Boolean image, optionally restricting updates with a mask."""
    return _morphology(
        input,
        structure,
        iterations,
        mask,
        output,
        border_value,
        origin,
        axes,
        (False,),
    )


def binary_dilation(
    input,
    structure=None,
    iterations=1,
    mask=None,
    output=None,
    border_value=0,
    origin=0,
    brute_force=False,
    *,
    axes=None,
):
    """Dilate a Boolean image, optionally restricting updates with a mask."""
    return _morphology(
        input,
        structure,
        iterations,
        mask,
        output,
        border_value,
        origin,
        axes,
        (True,),
    )


def binary_opening(
    input,
    structure=None,
    iterations=1,
    output=None,
    origin=0,
    mask=None,
    border_value=0,
    brute_force=False,
    *,
    axes=None,
):
    """Erode a Boolean image and then dilate it."""
    return _morphology(
        input,
        structure,
        iterations,
        mask,
        output,
        border_value,
        origin,
        axes,
        (False, True),
    )


def binary_closing(
    input,
    structure=None,
    iterations=1,
    output=None,
    origin=0,
    mask=None,
    border_value=0,
    brute_force=False,
    *,
    axes=None,
):
    """Dilate a Boolean image and then erode it."""
    return _morphology(
        input,
        structure,
        iterations,
        mask,
        output,
        border_value,
        origin,
        axes,
        (True, False),
    )


def binary_propagation(
    input,
    structure=None,
    mask=None,
    output=None,
    border_value=0,
    origin=0,
    *,
    axes=None,
):
    """Propagate foreground through a mask until no more samples change."""
    return _morphology(
        input, structure, 0, mask, output, border_value, origin, axes, (True,)
    )


def binary_fill_holes(
    input, structure=None, output=None, origin=0, *, axes=None
):
    """Fill background regions disconnected from the image boundary."""
    a = real_array(input)
    offsets = _offsets(structure, origin, dimensions(axes, a.ndim))
    full = int.from_bytes(b"\x01" * a.size, "little")
    outside = _iterate(0, a.shape, offsets, 0, full ^ _pack(a), True, True)
    result = _unpack(full ^ outside, a.shape, output)
    return None if isinstance(output, np.ndarray) else result


def binary_hit_or_miss(
    input,
    structure1=None,
    structure2=None,
    output=None,
    origin1=0,
    origin2=None,
    *,
    axes=None,
):
    """Locate neighborhoods matching both foreground and background requirements."""
    a = real_array(input)
    selected = dimensions(axes, a.ndim)
    if structure1 is None:
        structure1 = generate_binary_structure(len(selected), 1)
    if structure2 is None:
        mask = real_array(structure1)
        structure2 = _view([not v for v in mask._flat()], mask.shape, "bool")
    if origin2 is None:
        origin2 = origin1
    bits = _pack(a)
    full = int.from_bytes(b"\x01" * a.size, "little")
    hit = _iterate(
        bits,
        a.shape,
        _offsets(structure1, origin1, selected),
        1,
        None,
        0,
        False,
    )
    miss = _iterate(
        full ^ bits,
        a.shape,
        _offsets(structure2, origin2, selected),
        1,
        None,
        1,
        False,
    )
    result = _unpack(hit & miss, a.shape, output)
    return None if isinstance(output, np.ndarray) else result


def iterate_structure(structure, iterations, origin=None):
    """Dilate a structuring element with itself to combine repeated passes."""
    data = real_array(structure)
    iterations = operator.index(iterations)
    if iterations < 2:
        return data.copy()
    shape = tuple((n - 1) * iterations + 1 for n in data.shape)
    start = [(n // 2) * (iterations - 1) for n in data.shape]
    expanded = np.zeros(shape, dtype=bool)
    expanded[tuple(slice(i, i + n) for i, n in zip(start, data.shape))] = data
    result = binary_dilation(expanded, data, iterations - 1)
    if origin is None:
        return result
    return result, [iterations * v for v in expand(origin, data.ndim)]
