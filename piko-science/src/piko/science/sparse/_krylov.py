"""Short-recurrence Krylov solvers with optional preconditioning."""

import math
import operator

from piko.np._array import _result
from piko.np._dtype import _promote
from piko.science._axis import numeric_array
from piko.science.sparse._operator import aslinearoperator, kernel

from piko import np


def _dot(x, y):
    return sum(a.conjugate() * b for a, b in zip(x, y))


def _norm(x):
    return math.hypot(*map(abs, x))


def _real_norm(x):
    square = math.sumprod(x, x)
    if 1.0e-300 < square < math.inf:
        return math.sqrt(square)
    return math.hypot(*x)


def _dtype(a):
    return a.dtype if a.dtype.kind in "fc" else "float64"


def _vector(x, n):
    x = numeric_array(x)
    if x.shape not in ((n,), (n, 1)):
        raise ValueError("Vector dimensions do not match the operator")
    return x


def _values(x, dtype):
    cast = complex if dtype.kind == "c" else float
    return list(map(cast, x._flat()))


class _System:
    """Validate a square system and bind the inner-loop kernels."""

    def __init__(self, A, b, x0, rtol, atol, maxiter, M):
        A = aslinearoperator(A)
        m, n = A.shape
        if n != m:
            raise ValueError("Expected a square linear operator")
        b = _vector(b, n)
        if M is not None:
            M = aslinearoperator(M)
            if M.shape != A.shape:
                raise ValueError(
                    "Preconditioner and operator must have matching shapes"
                )
        self.dtype = np.dtype(_promote(_dtype(A), _dtype(b)))
        self.norm = _norm if self.dtype.kind == "c" else _real_norm
        self.dot = _dot if self.dtype.kind == "c" else math.sumprod
        self.limit = 10 * n if maxiter is None else operator.index(maxiter)
        if self.limit < 0 or atol is None or atol < 0 or rtol < 0:
            raise ValueError(
                "Iteration limit and tolerances must be nonnegative"
            )
        self.mv = kernel(A, self.dtype)
        self.pre = kernel(M, self.dtype)
        self.b = _values(b, self.dtype)
        self.scale = 1.0
        self.bnorm = self.norm(self.b)
        # Exact binary rescaling keeps inner products in range for very
        # large and tiny right-hand sides without changing relative tolerance.
        if self.bnorm and (self.bnorm < 1e-100 or self.bnorm > 1e100):
            largest = max(map(abs, self.b))
            self.scale = math.ldexp(1.0, math.frexp(largest)[1] - 1)
            self.b = [v / self.scale for v in self.b]
            self.bnorm = self.norm(self.b)
        self.tol = max(float(atol) / self.scale, float(rtol) * self.bnorm)
        if x0 is None:
            self.x = [0.0] * n
        elif isinstance(x0, str):
            if x0 != "Mb":
                raise ValueError("Expected a starting vector or 'Mb'")
            self.x = self.pre(self.b).copy()
        else:
            self.x = [
                v / self.scale for v in _values(_vector(x0, n), self.dtype)
            ]
        if not self.bnorm:
            self.x = [0.0] * n

    def residual(self):
        if not any(self.x):
            return self.b.copy()
        return [v - w for v, w in zip(self.b, self.mv(self.x))]

    def verified_residual(self):
        # Recurrence errors accumulate, and the output dtype can round x.
        # Restart from the same point whose residual we measured.
        if self.dtype.name in ("float32", "complex64") or self.scale != 1.0:
            self.x = [v / self.scale for v in self.array()._flat()]
        return self.residual()

    def array(self):
        if self.scale == 1.0:
            return _result(self.x, (len(self.x),), self.dtype)
        return _result(
            (v * self.scale for v in self.x), (len(self.x),), self.dtype
        )


def cg(
    A,
    b,
    x0=None,
    *,
    rtol=1.0e-5,
    atol=0.0,
    maxiter=None,
    M=None,
    callback=None,
):
    """Solve a Hermitian positive-definite system by conjugate gradients."""
    s = _System(A, b, x0, rtol, atol, maxiter, M)
    r = s.residual()
    rho = None
    for _ in range(s.limit):
        if s.norm(r) <= s.tol:
            r = s.verified_residual()
            if s.norm(r) <= s.tol:
                return s.array(), 0
            rho = None
        z = s.pre(r)
        prev, rho = rho, s.dot(r, z)
        if not rho:
            return s.array(), -1
        if prev is None:
            p = z
        else:
            beta = rho / prev
            p = [a + beta * v for a, v in zip(z, p)]
        q = s.mv(p)
        curvature = s.dot(p, q)
        if not curvature:
            return s.array(), -1
        alpha = rho / curvature
        s.x = [x + alpha * v for x, v in zip(s.x, p)]
        r = [v - alpha * w for v, w in zip(r, q)]
        if callback is not None:
            callback(s.array())
    return s.array(), s.limit


def bicgstab(
    A,
    b,
    x0=None,
    *,
    rtol=1.0e-5,
    atol=0.0,
    maxiter=None,
    M=None,
    callback=None,
):
    """Solve a general system by stabilized biconjugate gradients."""
    s = _System(A, b, x0, rtol, atol, maxiter, M)
    r = shadow = s.residual()
    state = None
    for _ in range(s.limit):
        if s.norm(r) <= s.tol:
            r = shadow = s.verified_residual()
            if s.norm(r) <= s.tol:
                return s.array(), 0
            state = None
        rho = s.dot(shadow, r)
        if not rho:
            return s.array(), -10
        if state is None:
            p = r
        else:
            previous, alpha, omega, p, v = state
            if not omega:
                return s.array(), -11
            beta = (rho / previous) * (alpha / omega)
            p = [a + beta * (u - omega * w) for a, u, w in zip(r, p, v)]
        phat = s.pre(p)
        v = s.mv(phat)
        denom = s.dot(shadow, v)
        if not denom:
            return s.array(), -11
        alpha = rho / denom
        mid = [a - alpha * w for a, w in zip(r, v)]
        if s.norm(mid) <= s.tol:
            s.x = [x + alpha * u for x, u in zip(s.x, phat)]
            r = shadow = s.verified_residual()
            if s.norm(r) <= s.tol:
                return s.array(), 0
            state = None
            if callback is not None:
                callback(s.array())
            continue
        shat = s.pre(mid)
        t = s.mv(shat)
        square = s.dot(t, t)
        if not square:
            return s.array(), -11
        omega = s.dot(t, mid) / square
        state = rho, alpha, omega, p, v
        s.x = [x + alpha * u + omega * w for x, u, w in zip(s.x, phat, shat)]
        r = [a - omega * w for a, w in zip(mid, t)]
        if callback is not None:
            callback(s.array())
    return s.array(), s.limit
