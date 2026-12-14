"""Directional and summed derivatives of multidimensional images."""

import cmath
import math

from piko.science._axis import numeric_array
from piko.science.ndimage._core import (
    cast,
    dimensions,
    expand,
    finish,
    passes,
    target,
)
from piko.science.ndimage._linear import correlate1d, gaussian_filter, kernel


def _edge(input, axis, output, mode, cval, center):
    data = numeric_array(input)
    (primary,) = dimensions((axis,), data.ndim)
    modes = expand(mode, data.ndim)
    order = [primary] + [i for i in range(data.ndim) if i != primary]
    kernels = []
    for i in order:
        weights = (-1.0, 0.0, 1.0) if i == primary else (1.0, center, 1.0)
        kernels.append(kernel(data.shape[i], weights, 0, modes[i], cval))
    return passes(data, order, target(data, output), output, kernels)


def sobel(input, axis=-1, output=None, mode="reflect", cval=0.0):
    """Apply a Sobel derivative along one axis and smooth the other axes."""
    return _edge(input, axis, output, mode, cval, 2.0)


def prewitt(input, axis=-1, output=None, mode="reflect", cval=0.0):
    """Apply a Prewitt derivative along one axis and smooth the other axes."""
    return _edge(input, axis, output, mode, cval, 1.0)


def _derivatives(
    input,
    output,
    mode,
    cval,
    axes,
    *,
    sigma=None,
    magnitude=False,
    options=None,
):
    data = numeric_array(input)
    selected = dimensions(axes, data.ndim)
    dtype = target(data, output)
    if not selected:
        return finish(data.astype(dtype), output)
    # The gradient magnitude takes selected components of a field smoothed
    # along every dimension. Gaussian Laplace smooths just the selected axes.
    smooth = tuple(range(data.ndim)) if magnitude else selected
    total = None
    for axis, border in zip(selected, expand(mode, len(selected))):
        if sigma is None:
            part = correlate1d(
                data, (1.0, -2.0, 1.0), axis, dtype, border, cval
            )
        else:
            order = [
                (1 if magnitude else 2) if i == axis else 0 for i in smooth
            ]
            part = gaussian_filter(
                data, sigma, order, dtype, border, cval, axes=smooth, **options
            )
        if magnitude:
            part *= part
        if total is None:
            total = part
        else:
            total += part
    if magnitude:
        root = cmath.sqrt if dtype.kind == "c" else math.sqrt
        total = cast(map(root, total._flat()), data.shape, dtype)
    return finish(total, output)


def laplace(input, output=None, mode="reflect", cval=0.0, *, axes=None):
    """Sum centered second differences over the requested axes."""
    return _derivatives(input, output, mode, cval, axes)


def gaussian_laplace(
    input, sigma, output=None, mode="reflect", cval=0.0, *, axes=None, **kwargs
):
    """Sum the second derivatives of a Gaussian-smoothed image."""
    return _derivatives(
        input, output, mode, cval, axes, sigma=sigma, options=kwargs
    )


def gaussian_gradient_magnitude(
    input, sigma, output=None, mode="reflect", cval=0.0, *, axes=None, **kwargs
):
    """Combine first Gaussian derivatives into a gradient magnitude."""
    return _derivatives(
        input,
        output,
        mode,
        cval,
        axes,
        sigma=sigma,
        magnitude=True,
        options=kwargs,
    )
