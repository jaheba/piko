"""Structural validation of full and condensed distance arrays."""

import math
import warnings

from piko.science._axis import real_array


def condensed_size(length):
    n = (1 + math.isqrt(1 + 8 * length)) // 2
    if n * (n - 1) // 2 != length:
        raise ValueError("Invalid condensed distance length")
    return n


def _validate(a, condensed, tol):
    if condensed:
        if a.ndim != 1:
            raise ValueError("Expected a condensed distance vector")
        return condensed_size(a.size)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("Expected a square distance matrix")
    n = a.shape[0]
    if tol == math.inf:
        if any(map(math.isnan, a._flat())):
            raise ValueError("Distance matrix contains NaN")
        return n
    if a._contiguous():
        data, offset = a._data, a._offset
    else:
        data, offset = list(a._flat()), 0
    for i in range(n):
        if not abs(data[offset + i * (n + 1)]) <= tol:
            raise ValueError("Expected a zero diagonal")
        for j in range(i):
            x, y = data[offset + i * n + j], data[offset + j * n + i]
            if not (x == y or abs(x - y) <= tol):
                raise ValueError("Expected a symmetric distance matrix")
    return n


def _valid(a, condensed, tol, throw, warning, name):
    try:
        _validate(real_array(a), condensed, tol)
    except (ValueError, TypeError) as err:
        message = f"{name}: {err}" if name else str(err)
        if throw:
            raise ValueError(message) from err
        if warning:
            warnings.warn(message, stacklevel=3)
        return False
    return True


def is_valid_dm(D, tol=0.0, throw=False, name="D", warning=False):
    """Check shape, symmetry and zero diagonal within a tolerance."""
    return _valid(D, False, tol, throw, warning, name)


def is_valid_y(y, warning=False, throw=False, name=None):
    """Check that the vector length encodes a whole number of observations."""
    return _valid(y, True, 0.0, throw, warning, name)


def num_obs_dm(d):
    """Return the number of observations in a square distance matrix."""
    return _validate(real_array(d), False, math.inf)


def num_obs_y(Y):
    """Recover the number of observations from a nonempty condensed vector."""
    y = real_array(Y)
    if not y.size:
        raise ValueError(
            "An empty vector cannot determine the observation count"
        )
    return _validate(y, True, 0.0)
