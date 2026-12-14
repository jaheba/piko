"""Polynomial interpolation in barycentric form on distinct real nodes."""

import math
import operator
from random import Random

from piko.np._array import _view
from piko.science._axis import Vectors, numeric_array, real_array
from piko.science.interpolate._polynomial import _restore

from piko import np


def _weights(nodes, rng):
    # A common factor cancels in the barycentric quotient. Scale the
    # differences by the inverse capacity of the interpolation interval.
    if len(nodes) == 1:
        return [1.0]
    low, high = min(nodes), max(nodes)
    order = list(nodes)
    Random(0 if rng is None else operator.index(rng)).shuffle(order)
    weights = []
    for x in nodes:
        product = math.prod(
            4 * ((x - t) / (high - low)) for t in order if x != t
        )
        if (
            not product
            or not math.isfinite(product)
            or not math.isfinite(1 / product)
        ):
            raise ValueError(
                "Unstable node spacing, supply scaled weights via wi"
            )
        weights.append(1 / product)
    return weights


def _differentiate(nodes, weights, columns):
    # Apply the barycentric differentiation matrix a row at a time.
    # Subtracting the current sample first gives exact zeros on constants.
    result = [[] for _ in columns]
    for i, x in enumerate(nodes):
        factors = [
            0.0 if i == j else (w / weights[i]) / (x - t)
            for j, (t, w) in enumerate(zip(nodes, weights))
        ]
        for column, out in zip(columns, result):
            origin = column[i]
            out.append(math.sumprod(factors, (v - origin for v in column)))
    return result


class BarycentricInterpolator:
    """Interpolate distinct real nodes with a polynomial in barycentric form."""

    def __init__(
        self, xi, yi=None, axis=0, *, wi=None, rng=None, random_state=None
    ):
        """Compute weights once, or reuse supplied nonzero barycentric weights."""
        if rng is not None and random_state is not None:
            raise TypeError("Specify a single random seed")
        a = real_array(xi)
        if a.ndim != 1 or not a.size:
            raise ValueError("Expected a nonempty vector of nodes")
        nodes = tuple(map(float, a._flat()))
        if not all(map(math.isfinite, nodes)) or len(set(nodes)) != len(nodes):
            raise ValueError("Nodes must be finite and distinct")
        if wi is None:
            weights = _weights(nodes, random_state if rng is None else rng)
        else:
            w = real_array(wi)
            weights = list(map(float, w._flat()))
            if w.shape != a.shape or not all(
                v and math.isfinite(v) for v in weights
            ):
                raise ValueError("Expected a finite nonzero weight per node")
        self.xi = np.asarray(nodes)
        self.wi = np.asarray(weights)
        self._nodes = nodes
        self._indices = {v: i for i, v in enumerate(nodes)}
        self._axis = axis
        self.set_yi(yi)

    def set_yi(self, yi, axis=None):
        """Replace all samples while retaining the nodes and their weights."""
        if yi is None:
            self.yi = None
            self._columns = None
            if axis is not None:
                self._axis = axis
            return
        a = numeric_array(yi)
        vectors = Vectors.along(a, self._axis if axis is None else axis)
        if vectors.length != len(self._nodes):
            raise ValueError("Expected one sample per interpolation node")
        dtype = "complex128" if a.dtype.kind == "c" else "float64"
        cast = complex if a.dtype.kind == "c" else float
        columns = [tuple(map(cast, row)) for row in vectors]
        data = [v for col in columns for v in col]
        self.yi = _view(data, (len(columns), vectors.length), dtype).T
        self._axis = vectors.axis
        self._outer = vectors.outer
        self._columns = columns

    def _evaluate(self, points, columns):
        nodes = self._nodes
        weights = self.wi._data
        output = [[] for _ in columns]
        for x in points._flat():
            hit = self._indices.get(x)
            if hit is not None:
                for column, out in zip(columns, output):
                    out.append(column[hit])
                continue
            terms = [w / (x - t) for w, t in zip(weights, nodes)]
            if not all(map(math.isfinite, terms)):
                # For a subnormal gap scale by the nearest distance before
                # dividing, keeping the dominant term finite.
                gap = min(abs(x - t) for t in nodes)
                terms = [w * (gap / (x - t)) for w, t in zip(weights, nodes)]
            denominator = sum(terms)
            for column, out in zip(columns, output):
                value = math.sumprod(terms, column)
                out.append(value / denominator if denominator else math.nan)
        return _restore(
            [v for row in output for v in row],
            self._outer,
            self._axis,
            points.shape,
            self.yi.dtype,
        )

    def __call__(self, x):
        """Evaluate the interpolating polynomial at one or more points."""
        return self.derivative(x, 0)

    def derivative(self, x, der=1):
        """Evaluate the derivative of order der, with order zero giving values."""
        if self.yi is None:
            raise ValueError("Set interpolation samples with set_yi first")
        der = operator.index(der)
        if der < 0:
            raise ValueError("Derivative order must be nonnegative")
        points = real_array(x)
        if der >= len(self._nodes):
            return np.zeros(self._shape(points), dtype=self.yi.dtype)
        columns = self._columns
        for _ in range(der):
            columns = _differentiate(self._nodes, self.wi._data, columns)
        return self._evaluate(points, columns)

    def _shape(self, points):
        return (
            self._outer[: self._axis]
            + points.shape
            + self._outer[self._axis :]
        )

    def derivatives(self, x, der=None):
        """Return values and successive derivatives up to but excluding der."""
        if self.yi is None:
            raise ValueError("Set interpolation samples with set_yi first")
        count = len(self._nodes) if der is None else operator.index(der)
        if count < 0:
            raise ValueError("Derivative count must be nonnegative")
        return self._selected(real_array(x), range(count))

    def _selected(self, points, orders):
        # Higher derivatives vanish. Retain only the requested results,
        # even when the list is sparse or contains very large orders.
        wanted = {i for i in orders if i < len(self._nodes)}
        columns = self._columns
        selected = {}
        for order in range(max(wanted, default=-1) + 1):
            if order:
                columns = _differentiate(self._nodes, self.wi._data, columns)
            if order in wanted:
                selected[order] = list(self._evaluate(points, columns)._flat())
        shape = self._shape(points)
        zeros = [self.yi.dtype.type(0)] * math.prod(shape)
        data = [v for order in orders for v in selected.get(order, zeros)]
        return _view(data, (len(orders),) + shape, self.yi.dtype)


def barycentric_interpolate(xi, yi, x, axis=0, *, der=0, rng=None):
    """Evaluate the polynomial interpolant or a selection of its derivatives."""
    curve = BarycentricInterpolator(xi, yi, axis, rng=rng)
    if isinstance(der, (tuple, list, np.ndarray)):
        orders = list(map(operator.index, der))
        if not orders or min(orders) < 0:
            raise ValueError("Expected nonnegative derivative orders")
        return curve._selected(real_array(x), orders)
    return curve.derivative(x, der)
