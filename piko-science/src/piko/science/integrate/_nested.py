"""Nested adaptive integration with bounds depending on outer variables."""

from collections.abc import Mapping

from piko.science.integrate._quadrature import quad


def nquad(func, ranges, args=None, opts=None, full_output=False):
    """Integrate over nested ranges, with the innermost variable first."""
    ranges = tuple(ranges)
    if not ranges:
        raise ValueError("At least one integration range is required")
    if opts is None or isinstance(opts, Mapping):
        options = (opts or {},) * len(ranges)
    else:
        options = tuple(opts) or ({},) * len(ranges)
        if len(options) != len(ranges):
            raise ValueError("Expected one options dictionary per range")
    error = 0.0
    neval = 0

    def counted(*values):
        nonlocal neval
        neval += 1
        return func(*values)

    def integrate(level, outer):
        nonlocal error
        bounds, settings = ranges[level], options[level]
        a, b = bounds(*outer) if callable(bounds) else bounds
        if callable(settings):
            settings = settings(*outer)
        if settings.get("complex_func") or settings.get("full_output"):
            raise NotImplementedError(
                "Expected real scalar quadrature options"
            )
        if level:

            def inner(x):
                return integrate(level - 1, (x, *outer))

            value, estimate = quad(inner, a, b, **settings)
        else:
            value, estimate = quad(
                counted if full_output else func, a, b, args=outer, **settings
            )
        error = max(error, estimate)
        return value

    value = integrate(len(ranges) - 1, () if args is None else tuple(args))
    if full_output:
        return value, error, {"neval": neval}
    return value, error


def _bounds(low, high, *values):
    return (
        low(*values) if callable(low) else low,
        high(*values) if callable(high) else high,
    )


def dblquad(func, a, b, gfun, hfun, args=(), epsabs=1.49e-8, epsrel=1.49e-8):
    """Integrate func(y, x, *args) between two curves over a <= x <= b."""

    def curves(x, *_):
        return _bounds(gfun, hfun, x)

    return nquad(
        func, [curves, (a, b)], args, {"epsabs": epsabs, "epsrel": epsrel}
    )


def tplquad(
    func, a, b, gfun, hfun, qfun, rfun, args=(), epsabs=1.49e-8, epsrel=1.49e-8
):
    """Integrate func(z, y, x, *args) between surfaces of (x, y)."""

    def curves(x, *_):
        return _bounds(gfun, hfun, x)

    def surfaces(y, x, *_):
        # The public boundary callbacks take the reverse of the integrand order.
        return _bounds(qfun, rfun, x, y)

    return nquad(
        func,
        [surfaces, curves, (a, b)],
        args,
        {"epsabs": epsabs, "epsrel": epsrel},
    )
