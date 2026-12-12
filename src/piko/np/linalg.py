"""Basic linear algebra."""

from piko.np._array import asarray
from piko.np._ops import sqrt
from piko.np._reduce import sum


def norm(x, axis=None, *, keepdims=False):
    """Euclidean vector norm or Frobenius matrix norm."""
    a = asarray(x)
    if not a.dtype.startswith("float"):
        a = a.astype(float)
    return sqrt(sum(a * a, axis=axis, keepdims=keepdims))
