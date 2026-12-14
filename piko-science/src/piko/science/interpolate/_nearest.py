"""Nearest-neighbor interpolation of scattered observations."""

import math

from piko.np._array import _view
from piko.science._axis import Vectors, numeric_array, real_array
from piko.science.interpolate._grid import coordinates

from piko import np


def _stack(rows, n, m):
    return _view([float(v) for row in rows for v in row], (n, m), "float64")


class NearestNDInterpolator:
    """Interpolate scattered samples by looking up their nearest point."""

    def __init__(self, x, y, rescale=False, tree_options=None):
        """Index the points, optionally rescaling each dimension to unit range."""
        from piko.science.spatial import KDTree

        if isinstance(x, tuple):
            shape, rows = coordinates(x, len(x))
            x = _stack(rows, math.prod(shape), len(x))
        points = real_array(x)
        if points.ndim != 2 or points.shape[1] < 2:
            raise ValueError("Expected points with at least two coordinates")
        n = points.shape[0]
        self.values = numeric_array(y).copy()
        if not self.values.ndim or self.values.shape[0] != n:
            raise ValueError("Expected one observation per point")
        self.scale = None
        if rescale:
            if not n:
                raise ValueError("Cannot rescale an empty point cloud")
            offsets, spans = [], []
            for column in Vectors(points, 0):
                offsets.append(math.fsum(column) / n)
                spans.append(float(max(column) - min(column)) or 1.0)
            self.offset = np.asarray(offsets)
            self.scale = np.asarray(spans)
            points = (points - self.offset) / self.scale
        self.tree = KDTree(points, **(tree_options or {}))
        self.points = self.tree.data

    def __call__(self, *args, **query_options):
        """Interpolate a point array or broadcast coordinate arrays."""
        if not args:
            raise TypeError("Expected query coordinates")
        if "k" in query_options:
            raise TypeError("Nearest interpolation selects a single neighbor")
        m = self.tree.m
        shape, rows = coordinates(args[0] if len(args) == 1 else args, m)
        queries = _stack(rows, math.prod(shape), m)
        if self.scale is not None:
            queries = (queries - self.offset) / self.scale
        _, indices = self.tree.query(queries, **query_options)
        tail = self.values.shape[1:]
        width = math.prod(tail)
        data = self.values._data
        output = []
        for i in indices._flat():
            if i == self.tree.n:
                output.extend([math.nan] * width)
            else:
                output.extend(data[i * width : (i + 1) * width])
        dtype = (
            self.values.dtype if self.values.dtype.kind == "c" else "float64"
        )
        return np.asarray(output, dtype=dtype).reshape(shape + tail)
