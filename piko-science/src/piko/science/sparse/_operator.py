"""Array-backed and callback-backed linear maps."""

import math
import operator
from functools import partial

from piko.np._array import _result, _view
from piko.np._dtype import _promote
from piko.science._axis import numeric_array
from piko.science.sparse._arithmetic import _arrays, column_matvec, matvec
from piko.science.sparse._arrays import issparse
from piko.science.sparse._storage import dimensions, numeric_dtype

from piko import np


def _conj(a):
    if a.dtype.kind != "c":
        return a
    if issparse(a):
        return a.conjugate()
    return _view([v.conjugate() for v in a._flat()], a.shape, a.dtype)


def _vector(f, x, m, n):
    if f is None:
        raise NotImplementedError("This operator does not define an adjoint")
    x = numeric_array(x)
    if x.shape not in ((n,), (n, 1)):
        raise ValueError("Expected a vector with matching dimension")
    y = numeric_array(f(x))
    if y.size != m:
        raise ValueError(
            "Operator returned a vector with an incompatible size"
        )
    return y.reshape((m,) + x.shape[1:])


def _matrix(f, mv, x, m, n, dtype):
    x = numeric_array(x)
    if x.ndim != 2 or x.shape[0] != n:
        raise ValueError("Expected a matrix with matching row count")
    width = x.shape[1]
    if f is not None:
        y = numeric_array(f(x))
        if y.shape != (m, width):
            raise ValueError("Operator returned an incompatible matrix")
        return y
    if not width:
        return np.empty((m, 0), dtype=_promote(dtype, x.dtype))
    columns = [mv(x[:, j : j + 1]) for j in range(width)]
    dtype = columns[0].dtype
    for col in columns[1:]:
        dtype = _promote(dtype, col.dtype)
    return _result(
        (v for col in columns for v in col._flat()), (width, m), dtype
    ).T


class LinearOperator:
    """A linear map defined by its action on dense vectors."""

    ndim = 2

    def __init__(
        self,
        shape,
        matvec,
        rmatvec=None,
        matmat=None,
        dtype=None,
        rmatmat=None,
        *,
        xp=None,
    ):
        """Specify the forward operation and optional adjoint and matrix callbacks."""
        if xp is not None and xp is not np:
            raise NotImplementedError("Only Piko arrays are supported")
        self.shape = dimensions(shape, "csc")
        self._mv = matvec
        self._rmv = rmatvec
        self._mm = matmat
        self._rmm = rmatmat
        self._array = None
        if dtype is None:
            dtype = self.matvec(np.zeros(self.shape[1], dtype="int8")).dtype
        self.dtype = numeric_dtype(dtype)

    def matvec(self, x):
        """Apply the map to a vector or a single-column matrix."""
        return _vector(self._mv, x, *self.shape)

    def rmatvec(self, x):
        """Apply the Hermitian adjoint to a vector."""
        return _vector(self._rmv, x, *self.shape[::-1])

    def matmat(self, X):
        """Apply the map independently to each matrix column."""
        return _matrix(self._mm, self.matvec, X, *self.shape, self.dtype)

    def rmatmat(self, X):
        """Apply the adjoint independently to each matrix column."""
        return _matrix(
            self._rmm, self.rmatvec, X, *self.shape[::-1], self.dtype
        )

    @property
    def H(self):
        """Return the Hermitian adjoint."""
        return self.adjoint()

    def adjoint(self):
        """Exchange forward and conjugate-transposed products."""
        return LinearOperator(
            self.shape[::-1],
            self.rmatvec,
            self.matvec,
            self.rmatmat,
            self.dtype,
            self.matmat,
        )

    @property
    def T(self):
        """Return the nonconjugating transpose."""
        return self.transpose()

    def transpose(self):
        """Transpose the map without conjugating its entries."""
        if self.dtype.kind != "c":
            return self.adjoint()
        return LinearOperator(
            self.shape[::-1],
            lambda x: _conj(self.rmatvec(_conj(x))),
            lambda x: _conj(self.matvec(_conj(x))),
            dtype=self.dtype,
        )

    def dot(self, x):
        """Apply, compose or scale this operator."""
        if isinstance(x, LinearOperator):
            if self.shape[1] != x.shape[0]:
                raise ValueError("Incompatible operator dimensions")
            return LinearOperator(
                (self.shape[0], x.shape[1]),
                lambda y: self.matvec(x.matvec(y)),
                lambda y: x.rmatvec(self.rmatvec(y)),
                lambda y: self.matmat(x.matmat(y)),
                _promote(self.dtype, x.dtype),
                lambda y: x.rmatmat(self.rmatmat(y)),
            )
        a = numeric_array(x)
        if a.ndim == 0:
            return self._scale(a.item())
        if a.ndim == 1 or (a.ndim == 2 and a.shape[1] == 1):
            return self.matvec(a)
        return self.matmat(a)

    def __call__(self, x):
        """Apply, compose or scale this operator."""
        return self.dot(x)

    def __pow__(self, p):
        """Apply a square operator a nonnegative integer number of times."""
        p = operator.index(p)
        if p < 0 or self.shape[0] != self.shape[1]:
            raise ValueError(
                "Expected a nonnegative power of a square operator"
            )

        def repeated(f):
            def apply(x):
                for _ in range(p):
                    x = f(x)
                return x

            return apply

        return LinearOperator(
            self.shape,
            repeated(self.matvec),
            repeated(self.rmatvec),
            repeated(self.matmat),
            self.dtype,
            repeated(self.rmatmat),
        )

    def __matmul__(self, other):
        """Apply to a vector or matrix, or compose with another operator."""
        if (
            not isinstance(other, LinearOperator)
            and not numeric_array(other).ndim
        ):
            raise ValueError(
                "Matrix multiplication requires a nonscalar operand"
            )
        return self.dot(other)

    def __mul__(self, other):
        """Apply, compose or scale this map."""
        return self.dot(other)

    def _scale(self, c):
        dtype = (np.empty(0, dtype=self.dtype) * c).dtype
        return LinearOperator(
            self.shape,
            lambda x: self.matvec(x) * c,
            lambda x: self.rmatvec(x) * c.conjugate(),
            lambda x: self.matmat(x) * c,
            dtype,
            lambda x: self.rmatmat(x) * c.conjugate(),
        )

    def __rmul__(self, other):
        """Scale by a scalar on the left."""
        return self._scale(numeric_array(other).item())

    def __neg__(self):
        """Return the additive inverse of this map."""
        return self._scale(-1)

    def __add__(self, other):
        """Return the sum of two linear maps."""
        if not isinstance(other, LinearOperator):
            return NotImplemented
        if self.shape != other.shape:
            raise ValueError("Incompatible operator dimensions")
        return LinearOperator(
            self.shape,
            lambda x: self.matvec(x) + other.matvec(x),
            lambda x: self.rmatvec(x) + other.rmatvec(x),
            dtype=_promote(self.dtype, other.dtype),
        )

    def __sub__(self, other):
        """Return the difference of two linear maps."""
        return self + (-other)


def aslinearoperator(A):
    """Wrap a dense matrix, sparse array or object implementing matvec."""
    if isinstance(A, LinearOperator):
        return A
    if hasattr(A, "matvec") and hasattr(A, "shape"):
        return LinearOperator(
            A.shape,
            A.matvec,
            getattr(A, "rmatvec", None),
            getattr(A, "matmat", None),
            getattr(A, "dtype", None),
            getattr(A, "rmatmat", None),
        )
    if not issparse(A):
        A = numeric_array(A)
    if A.ndim == 1:
        A = A.reshape(1, -1)
    if A.ndim != 2:
        raise ValueError("Expected a matrix")

    def forward(x):
        return A @ x

    def adjoint(x):
        return _conj(A.T @ _conj(x)) if A.dtype.kind == "c" else A.T @ x

    op = LinearOperator(A.shape, forward, adjoint, forward, A.dtype, adjoint)
    op._array = A
    return op


def kernel(op, dtype, adjoint=False):
    """Prepare a native-list matrix product once for repeated solver calls."""
    if op is None:
        return lambda x: x
    a = op._array
    if a is None:
        f = op.rmatvec if adjoint else op.matvec
        return lambda x: list(f(_result(x, (len(x),), dtype))._flat())
    if issparse(a) and a.format in ("csr", "csc"):
        # CSR buffers also describe the transpose in CSC format. Conjugate
        # vectors for an adjoint product to avoid copying all stored entries.
        parts = _arrays(a)
        rows = a.shape[1 if adjoint else 0]
        if (a.format == "csr") != adjoint:
            product = partial(matvec, parts)
        else:
            product = partial(column_matvec, parts, rows)

        if adjoint and a.dtype.kind == "c":
            return lambda x: [
                v.conjugate() for v in product([u.conjugate() for u in x])
            ]
        return product
    if adjoint:
        a = _conj(a.T)
    if issparse(a):
        if a.format == "dia":
            return a._matvec
        parts = _arrays(a.tocsr())
        return lambda x: matvec(parts, x)
    rows = a.tolist()
    return lambda x: [math.sumprod(row, x) for row in rows]
