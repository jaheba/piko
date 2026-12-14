"""Golub-Kahan bidiagonalization for rectangular least squares."""

import math
import operator
import sys

from piko.np._array import _result
from piko.science.sparse._krylov import _norm, _real_norm, _values, _vector
from piko.science.sparse._operator import aslinearoperator, kernel

from piko import np


def _unit(values, norm):
    length = norm(values)
    if not length:
        return values, 0.0
    return [v / length for v in values], length


def _stop(rnorm, optimality, bnorm, anorm, acond, xnorm, atol, btol, conlim):
    # Test the original residual and the normal-equation residual separately.
    # The normal-equation test is already relative to anorm * rnorm.
    scale = anorm * xnorm
    if rnorm <= btol * bnorm + atol * scale:
        return 1
    if optimality <= atol:
        return 2
    if conlim > 0 and acond >= conlim:
        return 3
    eps = sys.float_info.epsilon / 2
    if rnorm <= eps * (bnorm + scale):
        return 4
    if optimality <= eps:
        return 5
    return 6 if acond * eps >= 1.0 else 0


def lsqr(
    A,
    b,
    damp=0.0,
    atol=1.0e-6,
    btol=1.0e-6,
    conlim=1.0e8,
    iter_lim=None,
    show=False,
    calc_var=False,
    x0=None,
):
    """Solve a least-squares problem, optionally damping the change from x0."""
    # Paige and Saunders, LSQR (1982), https://web.stanford.edu/group/SOL/software/lsqr/
    if show:
        raise NotImplementedError("Iteration logging is not supported")
    op = aslinearoperator(A)
    m, n = op.shape
    b = _vector(b, m)
    if x0 is not None:
        x0 = _vector(x0, n)
    is_complex = any(
        a is not None and a.dtype.kind == "c" for a in (op, b, x0)
    )
    dtype = np.dtype(complex if is_complex else float)
    norm = _norm if is_complex else _real_norm
    forward = kernel(op, dtype)
    adjoint = kernel(op, dtype, adjoint=True)
    limit = 2 * n if iter_lim is None else operator.index(iter_lim)
    damp = abs(float(damp))
    if limit < 0 or min(atol, btol) < 0:
        raise ValueError("Iteration limit and tolerances must be nonnegative")
    rhs = _values(b, dtype)
    bnorm = norm(rhs)
    base = None if x0 is None else _values(x0, dtype)
    if base is not None:
        rhs = [v - w for v, w in zip(rhs, forward(base))]
    delta = [0.0] * n
    variance = [0.0] * n
    u, beta = _unit(rhs, norm)
    v, alpha = _unit(adjoint(u), norm) if beta else ([0.0] * n, 0.0)
    w = v
    phibar = beta
    rhobar = alpha
    rnorm = r1norm = beta
    arnorm = alpha * beta
    anorm = acond = xnorm = inv_norm = penalty = 0.0
    status = iterations = 0

    # The product can underflow even when both factors are nonzero.
    if alpha and beta:
        for iterations in range(1, limit + 1):
            # Extend the bidiagonalization using one product in each direction.
            u, beta = _unit(
                [x - alpha * y for x, y in zip(forward(v), u)], norm
            )
            anorm = math.hypot(anorm, alpha, beta, damp)
            if beta:
                v, alpha = _unit(
                    [x - beta * y for x, y in zip(adjoint(u), v)], norm
                )
            else:
                alpha = 0.0
            # Eliminate the damping row, then the new subdiagonal. Carry
            # only the trailing pivot and right-hand side into the next step.
            if damp:
                radius = math.hypot(rhobar, damp)
                penalty = math.hypot(penalty, (damp / radius) * phibar)
                phibar *= rhobar / radius
                rhobar = radius
            rho = math.hypot(rhobar, beta)
            if not rho:
                status = 2
                break
            c, s = rhobar / rho, beta / rho
            theta = s * alpha
            rhobar = -c * alpha
            phi = c * phibar
            phibar *= s
            direction = [x / rho for x in w]
            inv_norm = math.hypot(inv_norm, norm(direction))
            delta = [x + phi * y for x, y in zip(delta, direction)]
            w = [x - theta * y for x, y in zip(v, direction)]
            if calc_var:
                for i, x in enumerate(direction):
                    variance[i] += x * x
            xnorm = norm(delta)
            acond = anorm * inv_norm
            projection = abs(s * phi)
            arnorm = alpha * projection
            rnorm = math.hypot(phibar, penalty)
            # Normalize each factor separately. Forming either product
            # first can turn a relative test into 0 <= 0 or inf <= inf.
            optimality = (
                (alpha / anorm) * (projection / rnorm) if rnorm else 0.0
            )
            r1norm = rnorm
            if damp and rnorm:
                ratio = damp * xnorm / rnorm
                r1norm = rnorm * math.sqrt(
                    max(0.0, (1.0 - ratio) * (1.0 + ratio))
                )
            status = _stop(
                rnorm,
                optimality,
                bnorm,
                anorm,
                acond,
                xnorm,
                atol,
                btol,
                conlim,
            )
            if status:
                break
        if not status and iterations:
            status = 7
    if base is not None:
        delta = [x + y for x, y in zip(delta, base)]
    x = _result(delta, (n,), dtype)
    var = _result(variance, (n,), dtype if calc_var else "float64")
    return (
        x,
        status,
        iterations,
        r1norm,
        rnorm,
        anorm,
        acond,
        arnorm,
        xnorm,
        var,
    )
