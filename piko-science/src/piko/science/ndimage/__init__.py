"""Multidimensional image filtering on Piko arrays."""

from piko.science.ndimage._binary import (
    binary_closing,
    binary_dilation,
    binary_erosion,
    binary_fill_holes,
    binary_hit_or_miss,
    binary_opening,
    binary_propagation,
    iterate_structure,
)
from piko.science.ndimage._components import (
    find_objects,
    generate_binary_structure,
    label,
    value_indices,
)
from piko.science.ndimage._distance import (
    distance_transform_edt,
)
from piko.science.ndimage._edges import (
    gaussian_gradient_magnitude,
    gaussian_laplace,
    laplace,
    prewitt,
    sobel,
)
from piko.science.ndimage._geometry import (
    affine_transform,
    map_coordinates,
    rotate,
)
from piko.science.ndimage._linear import (
    convolve1d,
    correlate1d,
    gaussian_filter,
    gaussian_filter1d,
)
from piko.science.ndimage._measure import (
    center_of_mass,
    extrema,
    maximum,
    maximum_position,
    mean,
    median,
    minimum,
    minimum_position,
    standard_deviation,
    sum_labels,
    variance,
)
from piko.science.ndimage._moving import (
    maximum_filter,
    maximum_filter1d,
    minimum_filter,
    minimum_filter1d,
    uniform_filter,
    uniform_filter1d,
)
from piko.science.ndimage._region import (
    convolve,
    correlate,
    median_filter,
    percentile_filter,
    rank_filter,
)
from piko.science.ndimage._sample import (
    shift,
    zoom,
)
from piko.science.ndimage._spline import (
    spline_filter,
    spline_filter1d,
)

__all__ = [
    "affine_transform",
    "binary_closing",
    "binary_dilation",
    "binary_erosion",
    "binary_fill_holes",
    "binary_hit_or_miss",
    "binary_opening",
    "binary_propagation",
    "center_of_mass",
    "convolve",
    "convolve1d",
    "correlate",
    "correlate1d",
    "distance_transform_edt",
    "extrema",
    "find_objects",
    "gaussian_filter",
    "gaussian_filter1d",
    "gaussian_gradient_magnitude",
    "gaussian_laplace",
    "generate_binary_structure",
    "iterate_structure",
    "label",
    "laplace",
    "map_coordinates",
    "maximum",
    "maximum_filter",
    "maximum_filter1d",
    "maximum_position",
    "mean",
    "median",
    "median_filter",
    "minimum",
    "minimum_filter",
    "minimum_filter1d",
    "minimum_position",
    "percentile_filter",
    "prewitt",
    "rank_filter",
    "rotate",
    "shift",
    "sobel",
    "spline_filter",
    "spline_filter1d",
    "standard_deviation",
    "sum_labels",
    "uniform_filter",
    "uniform_filter1d",
    "value_indices",
    "variance",
    "zoom",
]
