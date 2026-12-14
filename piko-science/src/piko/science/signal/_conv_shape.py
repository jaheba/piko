"""Convolution shapes, output windows and operand validation."""

import math

from piko.np._array import _axes
from piko.np._dtype import _promote
from piko.science._axis import numeric_array

from piko import np


def inputs(a, b):
    a, b = numeric_array(a), numeric_array(b)
    if a.ndim != b.ndim or not a.ndim:
        raise ValueError(
            "Expected arrays with matching positive dimensionality"
        )
    return a, b, np.dtype(_promote(a.dtype, b.dtype))


def axes_for(a, b, axes):
    if axes is None:
        axes = tuple(range(a.ndim))
    else:
        if isinstance(axes, (list, np.ndarray)):
            axes = tuple(axes)
        axes = _axes(axes, a.ndim)
        if not axes:
            raise ValueError("Expected at least one axis")
    # Multiplication along singleton axes requires no transform.
    return tuple(i for i in axes if a.shape[i] > 1 and b.shape[i] > 1)


class Window:
    """Track the requested crop independently of any operand swaps."""

    def __init__(self, a, b, mode, axes=None, *, shift=False):
        if mode not in ("full", "same", "valid"):
            raise ValueError("mode must be 'full', 'same' or 'valid'")
        if axes is None:
            axes = tuple(range(len(a)))
        if mode == "valid" and not (
            all(a[i] >= b[i] for i in axes) or all(b[i] >= a[i] for i in axes)
        ):
            raise ValueError(
                "One input must dominate along all convolution axes"
            )
        full = []
        shape = []
        start = []
        for i, (n, m) in enumerate(zip(a, b)):
            if i in axes:
                length = n + m - 1
            elif m == n or min(m, n) == 1:
                length = max(n, m)
            else:
                raise ValueError("Incompatible non-convolution dimensions")
            if mode == "full":
                count = length
            elif mode == "valid":
                count = abs(n - m) + 1 if i in axes else length
            else:
                count = n
            full.append(length)
            shape.append(count)
            start.append((length - count + int(shift and mode == "same")) // 2)
        self.full = tuple(full)
        self.start = tuple(start)
        self.shape = tuple(shape)
        self.size = math.prod(shape)
        self.crop = tuple(slice(s, s + n) for s, n in zip(start, shape))
