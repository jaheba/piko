"""Least-squares signal transforms using centered coordinates."""

import math
import operator

from piko.science._axis import Vectors, floats, real_array


def _trend(row):
    """Fit a line using centered coordinates with orthogonal design columns."""
    n = len(row)
    mean = sum(row) / n
    center = (n - 1) / 2
    # The squared length of the linear design column is n*(n²-1)/12.
    covariance = sum((i - center) * (v - mean) for i, v in enumerate(row))
    return mean, center, 12 * covariance / (n * (n * n - 1))


def detrend(data, axis=-1, type="linear", bp=0, overwrite_data=False):
    """Subtract a constant mean or a line fitted separately between breakpoints."""
    if type not in ("constant", "c", "linear", "l"):
        raise ValueError("type must be 'linear' or 'constant'")
    a = real_array(data)
    vectors = Vectors.along(a, axis)
    if type in ("constant", "c"):

        def centered(row):
            if not row:
                return []
            mean = sum(row) / len(row)
            return [v - mean for v in row]

        return vectors.transform(centered)

    breaks = real_array(bp)
    if breaks.ndim > 1 or (breaks.size and breaks.dtype.kind not in "iu"):
        raise ValueError("Breakpoints must be integer indices")
    boundaries = sorted({0, vectors.length, *breaks._flat()})
    if boundaries[0] < 0 or boundaries[-1] > vectors.length:
        raise ValueError("Breakpoint outside the selected axis")

    def fit(row):
        if not all(map(math.isfinite, row)):
            raise ValueError("Linear detrending requires finite input")
        result = []
        start = 0
        for stop in boundaries[1:]:
            segment = row[start:stop]
            start = stop
            n = len(segment)
            if n == 1:
                result.append(0.0)
                continue
            mean, center, slope = _trend(segment)
            result.extend(
                (v - mean) - slope * (i - center)
                for i, v in enumerate(segment)
            )
        return result

    result = vectors.transform(fit)
    if overwrite_data and a.dtype.kind == "f":
        a[...] = result
        return a
    return result


class _PolynomialFit:
    """Discrete orthonormal polynomials on an equally spaced symmetric grid."""

    def __init__(self, length, order, deriv, delta):
        length = operator.index(length)
        order = operator.index(order)
        self.deriv = operator.index(deriv)
        if not 0 <= order < length:
            raise ValueError(
                "polyorder must be nonnegative and less than window_length"
            )
        if self.deriv < 0:
            raise ValueError("deriv must be nonnegative")
        self.length = length
        self.center = (length - 1) / 2
        self.delta = delta
        grid = [i - self.center for i in range(length)]
        previous = [0.0] * length
        current = [1 / math.sqrt(length)] * length
        self.basis = [current]
        self.norms = [0.0]
        # Symmetry eliminates the diagonal term of the three-term recurrence.
        # Avoid forming a Vandermonde matrix or squaring its condition number.
        for _ in range(order):
            beta = self.norms[-1]
            raw = [
                t * v - beta * u for t, v, u in zip(grid, current, previous)
            ]
            norm = math.hypot(*raw)
            previous, current = current, [v / norm for v in raw]
            self.norms.append(norm)
            self.basis.append(current)

    def evaluate(self, pos):
        """Evaluate the requested derivative of every basis function at pos."""
        if self.deriv >= len(self.basis):
            return [0.0] * len(self.basis)
        t = pos - self.center
        previous = [0.0] * (self.deriv + 1)
        current = previous.copy()
        current[0] = self.basis[0][0]
        values = [current[-1]]
        # Differentiate t*P(t) using (t*P)^(j) = t*P^(j) + j*P^(j-1).
        for k in range(1, len(self.basis)):
            beta, norm = self.norms[k - 1 : k + 1]
            following = [
                (t * v + j * current[j - 1] - beta * previous[j]) / norm
                for j, v in enumerate(current)
            ]
            previous, current = current, following
            values.append(current[-1])
        factor = self.delta**self.deriv
        return [v / factor for v in values]

    def weights(self, pos):
        values = self.evaluate(pos)
        return [math.sumprod(values, col) for col in zip(*self.basis)]

    def edge(self, row, evaluations):
        # Project once per boundary instead of fitting a full window at each point.
        projection = [math.sumprod(row, b) for b in self.basis]
        return [math.sumprod(projection, v) for v in evaluations]


def savgol_coeffs(
    window_length,
    polyorder,
    deriv=0,
    delta=1.0,
    pos=None,
    use="conv",
    *,
    xp=None,
    device=None,
):
    """Compute Savitzky-Golay coefficients in convolution or dot-product order."""
    if xp is not None or device is not None:
        raise NotImplementedError(
            "Only the default array backend is supported"
        )
    if use not in ("conv", "dot"):
        raise ValueError("use must be 'conv' or 'dot'")
    fit = _PolynomialFit(window_length, polyorder, deriv, delta)
    if pos is None:
        pos = fit.center
    if not 0 <= pos < fit.length:
        raise ValueError("pos must be within the window")
    weights = fit.weights(pos)
    if use == "conv":
        weights.reverse()
    return floats(weights, (fit.length,))


def _pad(row, left, right, mode, cval):
    n = len(row)
    if mode == "constant":
        return (float(cval),) * left + row + (float(cval),) * right
    if mode == "nearest" or n == 1:
        return (row[0],) * left + row + (row[-1],) * right

    def index(i):
        if mode == "wrap":
            return i % n
        period = 2 * (n - 1)
        j = i % period
        return min(j, period - j)

    return (
        tuple(row[index(i)] for i in range(-left, 0))
        + row
        + tuple(row[index(i)] for i in range(n, n + right))
    )


def savgol_filter(
    x,
    window_length,
    polyorder,
    deriv=0,
    delta=1.0,
    axis=-1,
    mode="interp",
    cval=0.0,
):
    """Smooth or differentiate a signal using local polynomial fits."""
    if mode not in ("interp", "mirror", "nearest", "constant", "wrap"):
        raise ValueError("Unsupported edge mode")
    vectors = Vectors.along(real_array(x), axis)
    if mode == "interp" and window_length > vectors.length:
        raise ValueError(
            "window_length must not exceed the axis length in interp mode"
        )
    fit = _PolynomialFit(window_length, polyorder, deriv, delta)
    w = fit.length
    half = w // 2
    weights = fit.weights(fit.center)
    if mode == "interp":
        left = [fit.evaluate(i) for i in range(half)]
        right = [fit.evaluate(i) for i in range(w - half, w)]

    def apply(row):
        n = len(row)
        if not n:
            return []
        if mode == "interp":
            start = fit.edge(row[:w], left)
            stop = fit.edge(row[-w:], right)
            # Even windows are centered halfway to the next sample.
            middle = [
                math.sumprod(row[i : i + w], weights)
                for i in range(1 - w % 2, n - w + 1)
            ]
            return start + middle + stop
        padded = _pad(row, w - half - 1, half, mode, cval)
        return [math.sumprod(padded[i : i + w], weights) for i in range(n)]

    return vectors.transform(apply)
