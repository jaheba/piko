"""Restarted left-preconditioned GMRES with incremental QR updates."""

import math
import operator
import warnings

from piko.science.sparse._krylov import _System


def _rotation(a, b):
    # The subdiagonal b is an Arnoldi vector norm and therefore real.
    # Choose c real and use the phase of a for the unitary rotation.
    radius = math.hypot(abs(a), b)
    if not b:
        return 1.0, 0.0, a
    phase = a / abs(a) if a else 1.0
    return abs(a) / radius, phase * (b / radius), phase * radius


def _arnoldi(s, basis):
    w = s.pre(s.mv(basis[-1]))
    length = s.norm(w)
    column = []
    for v in basis:
        dot = s.dot(v, w)
        column.append(dot)
        w = [x - dot * y for x, y in zip(w, v)]
    beta = s.norm(w)
    # Loss of orthogonality matters most if projection removes almost all
    # of the candidate direction. One extra pass then stabilizes the basis.
    if beta < 0.5 * length:
        for i, v in enumerate(basis):
            dot = s.dot(v, w)
            column[i] += dot
            w = [x - dot * y for x, y in zip(w, v)]
        beta = s.norm(w)
    if beta <= 2.22e-16 * length:
        return column, 0.0
    basis.append([x / beta for x in w])
    return column, beta


def _update(x, basis, columns, g):
    # R is stored by columns so back-substitution uses contiguous prefixes.
    for i in reversed(range(len(columns))):
        col = columns[i]
        t = g[i] / col[i] if col[i] else 0.0
        for j in range(i):
            g[j] -= t * col[j]
        if t:
            for j, v in enumerate(basis[i]):
                x[j] += t * v


def gmres(
    A,
    b,
    x0=None,
    *,
    rtol=1.0e-5,
    atol=0.0,
    restart=None,
    maxiter=None,
    M=None,
    callback=None,
    callback_type=None,
):
    """Solve a general system using restarted generalized minimum residuals."""
    if callback_type is None and callback is not None:
        warnings.warn(
            "Specify callback_type to select GMRES iteration semantics",
            DeprecationWarning,
            stacklevel=2,
        )
        callback_type = "legacy"
    if callback_type not in (None, "x", "pr_norm", "legacy"):
        raise ValueError("Invalid GMRES callback_type")
    if callback is None:
        callback_type = None
    s = _System(A, b, x0, rtol, atol, maxiter, M)
    restart = 20 if restart is None else operator.index(restart)
    if restart < 1:
        raise ValueError("restart must be positive")
    r = s.verified_residual()
    if s.norm(r) <= s.tol:
        return s.array(), 0
    restart = min(restart, len(r))
    target = s.norm(s.pre(s.b)) * (s.tol / s.bnorm)
    steps = 0
    for _ in range(s.limit):
        z = s.pre(r)
        length = s.norm(z)
        if not length:
            break
        basis = [[x / length for x in z]]
        rotations, columns = [], []
        g = [length]
        for j in range(restart):
            col, beta = _arnoldi(s, basis)
            for i, (c, t) in enumerate(rotations):
                a, bottom = col[i], col[i + 1]
                col[i] = c * a + t * bottom
                col[i + 1] = c * bottom - t.conjugate() * a
            c, t, col[j] = _rotation(col[j], beta)
            rotations.append((c, t))
            columns.append(col)
            g.append(-t.conjugate() * g[j])
            g[j] *= c
            steps += 1
            estimate = abs(g[-1])
            if callback_type in ("legacy", "pr_norm"):
                callback(estimate / s.bnorm)
            if (
                not beta
                or estimate <= target
                or (callback_type == "legacy" and steps == s.limit)
            ):
                break
        _update(s.x, basis, columns, g)
        r = s.residual()
        norm = s.norm(r)
        # Retain full precision between restarts. At convergence check
        # the rounded solution that the caller will actually receive.
        if norm <= s.tol and (
            s.dtype.name in ("float32", "complex64") or s.scale != 1.0
        ):
            r = s.verified_residual()
            norm = s.norm(r)
        if callback_type == "x":
            callback(s.array())
        if norm <= s.tol:
            return s.array(), 0
        if not beta or (callback_type == "legacy" and steps == s.limit):
            break
        # The minimized norm is preconditioned, but the termination criterion
        # uses the original system. Adapt the inner target between restarts.
        target = estimate * min(1.0, s.tol / norm)
    return s.array(), s.limit
