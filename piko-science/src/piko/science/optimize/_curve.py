"""Parametric curve fitting with independent or correlated measurement errors."""

import inspect
import math
import sys
import warnings

from piko.science._axis import floats, real_array
from piko.science.linalg._cholesky import factor
from piko.science.linalg._matrix import rows, substitute
from piko.science.linalg._svd import _decompose
from piko.science.optimize._differences import limits, vector
from piko.science.optimize._least_squares import least_squares
from piko.science.optimize._lm import diagnostics


class OptimizeWarning(UserWarning):
    """Report a fit for which parameter uncertainty cannot be estimated."""


def _initial(fun, p0, bounds):
    if p0 is not None:
        values = vector(p0, "p0")
        low, high = limits(bounds, len(values))
    else:
        parameters = inspect.signature(fun).parameters.values()
        n = (
            sum(
                p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
                for p in parameters
            )
            - 1
        )
        if n < 1:
            raise ValueError(
                "Provide p0 when the parameter count cannot be inferred"
            )
        low, high = limits(bounds, n)
        values = []
        for a, b in zip(low, high):
            if math.isfinite(a):
                values.append(a / 2 + b / 2 if math.isfinite(b) else a + 1)
            else:
                values.append(b - 1 if math.isfinite(b) else 1.0)
    return values, low, high


def _observations(x, y, sigma, check_finite, policy):
    if policy not in (None, "raise", "omit"):
        raise ValueError("nan_policy must be 'raise', 'omit' or None")
    if check_finite is None:
        check_finite = policy is None
    x = real_array(x).astype(float, copy=False)
    y = real_array(y)
    if y.ndim != 1 or not y.size or not x.ndim or x.shape[-1] != y.size:
        raise ValueError(
            "Expected a nonempty response vector matching the last predictor dimension"
        )
    if sigma is not None:
        sigma = real_array(sigma)
        if sigma.shape not in ((), (1,), (y.size,), (y.size, y.size)):
            raise ValueError("Invalid sigma shape")
    if check_finite:
        if not all(map(math.isfinite, y._flat())) or not all(
            map(math.isfinite, x._flat())
        ):
            raise ValueError("Inputs must be finite")
    elif policy is not None:
        missing = {i for i, v in enumerate(y._flat()) if math.isnan(v)}
        missing.update(
            i % y.size for i, v in enumerate(x._flat()) if math.isnan(v)
        )
        if missing:
            if policy == "raise":
                raise ValueError("The input contains nan values")
            keep = [i for i in range(y.size) if i not in missing]
            if not keep:
                raise ValueError("No complete observations")
            x, y = x[..., keep], y[keep]
            if sigma is not None and sigma.size > 1:
                sigma = (
                    sigma[keep] if sigma.ndim == 1 else sigma[keep, :][:, keep]
                )
    return x, list(map(float, y._flat())), sigma


def _whitener(sigma, m):
    if sigma is None:
        return lambda col: col
    if not all(map(math.isfinite, sigma._flat())):
        raise ValueError("Expected finite sigma")
    if sigma.ndim == 2:
        # Whitening by a Cholesky solve works for both residuals and
        # Jacobian columns without explicitly inverting the covariance.
        lower = factor(rows(sigma), True, False)

        def whiten(col):
            substitute(lower, [col], True)
            return col

        return whiten
    std = list(sigma._flat())
    if not all(v > 0 for v in std):
        raise ValueError("Standard deviations must be positive")
    if len(std) == 1:
        std *= m
    return lambda col: [v / s for v, s in zip(col, std)]


def _covariance(result, absolute_sigma, lm):
    m, n = result.jac.shape
    _, values, basis = _decompose(result.jac)
    threshold = max(m, n) * sys.float_info.epsilon * values[0]
    keep = [i for i, v in enumerate(values) if v > threshold]
    if (lm and len(keep) < n) or (not absolute_sigma and m <= n):
        warnings.warn(
            "Covariance of the parameters could not be estimated",
            OptimizeWarning,
            stacklevel=3,
        )
        return floats([math.inf] * (n * n), (n, n))
    scale = 1.0 if absolute_sigma else 2 * result.cost / (m - n)
    scaled = [[basis[i][j] / values[i] for i in keep] for j in range(n)]
    return floats(
        [scale * math.sumprod(x, y) for x in scaled for y in scaled], (n, n)
    )


def _diagnostics(result, lm, calls):
    info = {"fvec": result.fun, "nfev": calls if lm else result.nfev}
    if lm:
        if result.njev is not None:
            info["njev"] = result.njev
        info.update(diagnostics(result))
    return info


def curve_fit(
    f,
    xdata,
    ydata,
    p0=None,
    sigma=None,
    absolute_sigma=False,
    check_finite=None,
    bounds=(-math.inf, math.inf),
    method=None,
    jac=None,
    *,
    full_output=False,
    nan_policy=None,
    **kwargs,
):
    """Fit a real model to observations and estimate parameter covariance."""
    if "args" in kwargs or "kwargs" in kwargs:
        raise ValueError("Additional model arguments are unsupported")
    initial, low, high = _initial(f, p0, bounds)
    x, y, sigma = _observations(xdata, ydata, sigma, check_finite, nan_policy)
    m, n = len(y), len(initial)
    if method is None:
        method = "trf" if any(map(math.isfinite, low + high)) else "lm"
    lm = method == "lm"
    if lm and m < n:
        raise TypeError(
            "LM requires at least as many observations as parameters"
        )
    if lm and isinstance(jac, str):
        raise TypeError(
            "LM curve fitting requires a callable Jacobian or None"
        )
    if "maxfev" in kwargs:
        if "max_nfev" in kwargs:
            raise TypeError("Specify only one evaluation limit")
        kwargs["max_nfev"] = kwargs.pop("maxfev")

    whiten = _whitener(sigma, m)
    calls = 0

    def residual(params):
        nonlocal calls
        calls += 1
        predicted = real_array(f(x, *params._flat()))
        if predicted.ndim == 0:
            model = [float(predicted.item())] * m
        elif predicted.shape == (m,):
            model = predicted._flat()
        else:
            raise ValueError("The model must return one value per observation")
        return whiten([v - target for v, target in zip(model, y)])

    derivative = jac if jac is not None else "2-point"
    if callable(jac):

        def derivative(params):
            a = real_array(jac(x, *params._flat()))
            if a.shape != (m, n):
                raise ValueError("Invalid model Jacobian shape")
            cols = [whiten(col) for col in rows(a.T)]
            return floats([v for col in cols for v in col], (n, m)).T

    result = least_squares(
        residual,
        initial,
        jac=derivative,
        bounds=(low, high),
        method=method,
        **kwargs,
    )
    if not result.success:
        raise RuntimeError(f"Optimal parameters not found. {result.message}")
    covariance = _covariance(result, absolute_sigma, lm)
    if full_output:
        return (
            result.x,
            covariance,
            _diagnostics(result, lm, calls),
            result.message,
            {1: 4, 2: 1, 3: 2, 4: 3}[result.status] if lm else result.status,
        )
    return result.x, covariance
