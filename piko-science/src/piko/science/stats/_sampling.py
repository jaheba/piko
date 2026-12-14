"""Sample univariate laws with Piko's independent random streams."""

import math
from functools import partial

from piko.np._array import _broadcast_shape, _shape, _view
from piko.science._axis import real_array
from piko.science._tails import _log1pmx
from piko.science.stats import _beta, _discrete, _f, _gamma, _symmetric
from piko.science.stats._gaussian import generator


def _positive_uniform(rng):
    # Infinite quantiles should never be drawn at an endpoint.
    while not (p := rng.random()):
        pass
    return p


def _poisson(rng, mu):
    if mu >= 10:
        return _transformed_poisson(rng, mu, *_envelope(mu))
    threshold = math.exp(-mu)
    product = rng.random()
    count = 0
    while product > threshold:
        count += 1
        product *= rng.random()
    return count


def _envelope(mu):
    # Hörmann (1993), transformed rejection with squeeze (PTRS).
    b = 0.931 + 2.53 * math.sqrt(mu)
    a = 0.02483 * b - 0.059
    inverse = 1.1239 + 1.1328 / (b - 3.4)
    squeeze = 0.9277 - 3.6224 / (b - 2)
    return a, b, inverse, squeeze


def _transformed_poisson(rng, mu, a, b, inverse, squeeze):
    center = int(mu)
    offset = mu - center + 0.43
    while True:
        u = rng.random() - 0.5
        width = 0.5 - abs(u)
        v = rng.random()
        if width == 0 or (width < 0.013 and v > width):
            continue
        # Round before adding the integer center to preserve the units
        # digit when mu approaches the precision of a double.
        k = center + math.floor(offset + u * (b + 2 * a / width))
        if k < 0:
            continue
        if width >= 0.07 and v <= squeeze:
            return k
        bound = v * inverse / (b + a / (width * width))
        if not bound or math.log(bound) <= _discrete._poisson_log_mass(k, mu):
            return k


def _count(rng, n, p, loc):
    x = _poisson(rng, p) if n == math.inf else rng.binomialvariate(int(n), p)
    value = int(loc + x)
    if not -(2**63) <= value < 2**63:
        raise ValueError("Counts exceed the int64 range")
    return value


def _beta_draw(rng, a, b, loc, scale):
    if max(a, b) < 1e-300:
        # All interior mass has vanished at double precision.
        x = float(rng.random() < a / (a + b))
    elif min(a, b) < 0.05 or max(a, b) >= 1e7:
        # Draw gamma variates in log space to keep the ratio meaningful
        # when both random variates round to zero.
        u = _log_gamma(rng, a)
        v = _log_gamma(rng, b)
        if u < v:
            ratio = math.exp(u - v)
            x = ratio / (1 + ratio)
        else:
            x = 1 / (1 + math.exp(v - u))
    else:
        x = rng.betavariate(a, b)
    return loc + scale * x


def _log_gamma(rng, a):
    if a < 1:
        return (
            math.log(rng.gammavariate(1 + a, 1.0))
            + math.log(_positive_uniform(rng)) / a
        )
    return math.log(_unit_gamma(rng, a))


def _f_draw(rng, n, d, loc, scale):
    a, b = n / 2, d / 2
    z = _log_gamma(rng, a) - math.log(a) - _log_gamma(rng, b) + math.log(b)
    try:
        return loc + scale * math.exp(z)
    except OverflowError:
        return math.inf


def _student(rng, df, loc, scale):
    x = rng.gauss()
    if df != math.inf:
        half = df / 2
        y = _unit_gamma(rng, half)
        if y == 0:
            return math.copysign(math.inf, x)
        x *= math.sqrt(half / y)
    return loc + scale * x


def _unit_gamma(rng, a):
    if a < 1e7:
        return rng.gammavariate(a, 1.0)
    # Marsaglia & Tsang (2000). At large shapes the usual difference
    # of two terms of order a loses the rejection probability. Keep
    # the proposed relative change separate until the draw is accepted.
    d = a - 1 / 3
    c = 1 / (3 * math.sqrt(d))
    while True:
        x = rng.gauss()
        w = x * c
        if w <= -1:
            continue
        delta = w * (3 + w * (3 + w))
        if math.log(_positive_uniform(rng)) <= 0.5 * x * x + d * _log1pmx(
            delta
        ):
            return d + d * delta


def _gamma_draw(rng, a, loc, scale):
    return loc + _unit_gamma(rng, a) * scale


def _inverse(kernels, rng, *params):
    return kernels.quantile(_positive_uniform(rng), *params, upper=False)


def _draw_function(kernels, rng):
    if kernels is _symmetric:
        return partial(_student, rng)
    if kernels is _gamma:
        return partial(_gamma_draw, rng)
    if kernels is _beta:
        return partial(_beta_draw, rng)
    if kernels is _f:
        return partial(_f_draw, rng)
    if kernels is _discrete:
        return partial(_count, rng)
    return partial(_inverse, kernels, rng)


def _check(kernels, params):
    if kernels is _discrete:
        n, p, loc = params
        if not (_discrete._valid(n, p) and math.isfinite(loc)):
            raise ValueError("Invalid count distribution parameters")
        if (p + 10 * math.sqrt(p) if n == math.inf else n) >= 2**63:
            raise ValueError("Counts exceed the int64 range")
        return
    *shapes, loc, scale = params
    if not (scale >= 0 and math.isfinite(scale) and math.isfinite(loc)):
        raise ValueError("Expected a finite location and nonnegative scale")
    if hasattr(kernels, "valid_shapes"):
        if not kernels.valid_shapes(*shapes):
            raise ValueError("Invalid shape parameters")
        return
    for a in shapes:
        if not a > 0 or (a == math.inf and kernels is not _symmetric):
            raise ValueError("Expected positive shape parameters")


def _strip_units(array):
    # scipy.stats drops leading singleton axes in the parameter shape.
    shape = array.shape
    while shape and shape[0] == 1:
        shape = shape[1:]
    return array.reshape(shape) if shape != array.shape else array


def sample(kernels, params, size, random_state):
    rng = generator(random_state)._random
    draw = _draw_function(kernels, rng)
    discrete = kernels is _discrete
    dtype = "int64" if discrete else "float64"
    arrays = [_strip_units(real_array(x)) for x in params]
    batch = _broadcast_shape(*arrays)
    shape = batch if size is None else _shape(size)
    if len(batch) > len(shape) or any(
        n != 1 and n != m
        for n, m in zip(reversed(batch), reversed(shape), strict=False)
    ):
        raise ValueError(
            "size does not match the broadcast shape of the parameters"
        )

    if not batch:
        values = tuple(a.item() for a in arrays)
        _check(kernels, values)
        if not discrete and values[-1] == 0:
            data = [float(values[-2])] * math.prod(shape)
        elif (
            discrete
            and values[0] == math.inf
            and values[1] >= 10
            and values[2] == 0
        ):
            mu = values[1]
            generate = partial(_transformed_poisson, rng, mu, *_envelope(mu))
            data = [generate() for _ in range(math.prod(shape))]
        elif kernels is _symmetric and values[0] == math.inf:
            _, loc, scale = values
            data = [rng.gauss(loc, scale) for _ in range(math.prod(shape))]
        else:
            data = [draw(*values) for _ in range(math.prod(shape))]
        return _view(data, shape, dtype) if shape else data[0]

    # Validate the parameter batch before advancing a caller-owned stream.
    for values in zip(*(a._broadcast(batch) for a in arrays), strict=True):
        _check(kernels, values)
    data = [
        draw(*values) if discrete or values[-1] else float(values[-2])
        for values in zip(*(a._broadcast(shape) for a in arrays), strict=True)
    ]
    return _view(data, shape, dtype)
