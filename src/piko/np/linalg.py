"""Basic linear algebra."""

from piko.np._array import asarray
from piko.np._ops import sqrt
from piko.np._reduce import sum


def norm(x, axis=None, *, keepdims=False):
    """Euclidean vector norm or Frobenius matrix norm."""
    a = asarray(x)
    if a.dtype.kind == "c":
        a = abs(a)
    elif a.dtype.kind != "f":
        a = a.astype(float)
    return sqrt(sum(a * a, axis=axis, keepdims=keepdims))
