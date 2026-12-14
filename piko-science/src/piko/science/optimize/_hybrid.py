"""Powell hybrid iteration for square nonlinear systems."""

import math

from piko.science._axis import floats
from piko.science._optimize_result import OptimizeResult
from piko.science.linalg._matrix import array, transpose
from piko.science.linalg._qr import factor_columns, orthogonal_columns
from piko.science.linalg._qr_update import rank_one
from piko.science.optimize._objective import point
from piko.science.optimize._quadratic import _boundary
from piko.science.optimize._system import BudgetReached, System, scaling

_MESSAGES = {
    1: "The solution converged.",
    2: "The function evaluation limit was reached.",
    3: "The step is too small to improve the solution.",
    4: "Insufficient progress after refreshing the Jacobian.",
    5: "The iteration is not making good progress.",
}


def _scaled(x, scale):
    return [v * s for v, s in zip(x, scale)]


def _dogleg(r, qtf, scale, radius):
    # Solve R p = -Q^T f, perturbing singular pivots only for the trial
    # step. The stored triangular factor is left unchanged.
    n = len(qtf)
    newton = [0.0] * n
    for i in range(n - 1, -1, -1):
        row = r[i]
        pivot = row[i]
        if not pivot:
            pivot = math.ulp(1.0) * (max(abs(v[i]) for v in r[: i + 1]) or 1.0)
        newton[i] = (
            -qtf[i] - math.sumprod(row[i + 1 :], newton[i + 1 :])
        ) / pivot
    target = _scaled(newton, scale)
    norm = math.hypot(*target)
    if norm <= radius:
        return newton
    # Work in scaled variables. The first dogleg segment follows
    # steepest descent, the second heads to the unconstrained step.
    gradient = [-math.sumprod(col, qtf) / s for col, s in zip(zip(*r), scale)]
    length = math.hypot(*gradient)
    if not length:
        return [v * (radius / norm) for v in newton]
    unit = [v / length for v in gradient]
    direction = [v / s for v, s in zip(unit, scale)]
    image = math.hypot(*(math.sumprod(row, direction) for row in r))
    distance = length / image / image if image else math.inf
    if distance >= radius:
        return [radius * v for v in direction]
    cauchy = [distance * v for v in unit]
    delta = [a - b for a, b in zip(target, cauchy)]
    _, alpha = _boundary(cauchy, delta, radius)
    return [(v + alpha * d) / s for v, d, s in zip(cauchy, delta, scale)]


class _Model:
    """Maintain the unscaled Jacobian QR with scaled Broyden corrections."""

    def __init__(self, columns):
        n = len(columns)
        tau, _ = factor_columns(columns, n, False)
        self.qt = orthogonal_columns(columns, tau, n, n)
        self.r = transpose(columns)
        for i, row in enumerate(self.r):
            row[:i] = [0.0] * i

    def project(self, f):
        return [math.sumprod(row, f) for row in self.qt]

    def step(self, f, scale, radius, maximum):
        qtf = self.project(f)
        step = _dogleg(self.r, qtf, scale, radius)
        # A nearly flat column can amplify the proposed change even
        # inside the scaled trust region. Limit growth in unscaled
        # variables too, unless the caller supplied a metric.
        length = math.hypot(*step)
        if length > maximum:
            step = [v * (maximum / length) for v in step]
        prediction = [
            b + math.sumprod(row, step) for b, row in zip(qtf, self.r)
        ]
        return step, prediction

    def update(self, trial, prediction, scaled, scale, length):
        # J' = J + (f_trial-f-Jp) (D^2 p)^T / ||D p||^2. The residual
        # discrepancy is already available in the orthogonal basis.
        z = [(v - y) / length for v, y in zip(self.project(trial), prediction)]
        v = [s * (u / length) for s, u in zip(scale, scaled)]
        rank_one(self.qt, self.r, z, v)


def hybrid(
    fun,
    x,
    args,
    jac,
    *,
    col_deriv=False,
    xtol=1.49012e-8,
    maxfev=0,
    band=None,
    eps=None,
    factor=100,
    diag=None,
):
    if not 0 < factor < math.inf or not 0 <= xtol < math.inf:
        raise ValueError("Expected positive factor and nonnegative xtol")
    n = len(x)
    scale = scaling(diag, n)
    problem = System(fun, args, jac, n, maxfev, col_deriv, eps, band)
    f = problem.residual(x)
    norm = math.hypot(*f)
    initial = norm
    model = None
    radius = None
    refresh = True
    stale = failures = slow = 0
    status = 5
    try:
        while math.isfinite(norm):
            if refresh:
                columns = problem.columns(x, f)
                if not all(all(map(math.isfinite, c)) for c in columns):
                    break
                if diag is None:
                    lengths = [math.hypot(*c) or 1.0 for c in columns]
                    scale = (
                        lengths
                        if scale is None
                        else list(map(max, scale, lengths))
                    )
                if radius is None:
                    radius = factor * (math.hypot(*_scaled(x, scale)) or 1.0)
                model = _Model(columns)
                failures = 0
                stale += 1
                refresh = False
            if norm == 0:
                status = 1
                break
            maximum = max(1.0, math.hypot(*x)) if diag is None else math.inf
            step, prediction = model.step(f, scale, radius, maximum)
            scaled = _scaled(step, scale)
            length = math.hypot(*scaled)
            if not length or not math.isfinite(length):
                break
            trial = [v + p for v, p in zip(x, step)]
            values = problem.residual(trial)
            new_norm = math.hypot(*values)
            predicted = math.hypot(*prediction)
            actual = 1 - (new_norm / norm) ** 2 if new_norm < norm else -1.0
            gain = 1 - (predicted / norm) ** 2 if predicted < norm else 0.0
            ratio = actual / gain if gain > 0 else 0.0
            if ratio < 0.1:
                radius = 0.5 * min(radius, length)
                failures += 1
            else:
                failures = 0
                if ratio >= 0.5:
                    radius = 2 * length

            accepted = ratio >= 1.0e-4
            if accepted:
                x, f, norm = trial, values, new_norm
            xnorm = math.hypot(*_scaled(x, scale))
            # A small step can indicate a nearly stationary residual
            # minimum. Require progress in the residual as well.
            roundoff = 4 * math.ulp(1.0) * min(xnorm, initial)
            if norm == 0 or (
                length <= max(xtol, math.ulp(1.0)) * xnorm
                and (
                    norm <= roundoff
                    or (accepted and norm <= xtol * min(initial, 1.0))
                )
            ):
                status = 1
                break
            if radius <= math.ulp(1.0) * xnorm:
                status = 3
                break
            slow = 0 if actual >= 1.0e-3 or ratio >= 0.5 else slow + 1
            if actual >= 0.1 or ratio >= 0.5:
                stale = 0
            if stale >= 5:
                status = 4
                break
            if slow >= 10:
                break
            if (
                failures >= 2
                or not math.isfinite(new_norm)
                or (accepted and ratio < 0.25)
                or (ratio < 0 and new_norm > 4 * norm)
            ):
                refresh = True
            else:
                model.update(values, prediction, scaled, scale, length)
    except BudgetReached:
        status = 2

    result = OptimizeResult(
        x=point(x),
        fun=point(f),
        method="hybr",
        nfev=problem.nfev,
        status=status,
        success=status == 1,
        message=_MESSAGES[status],
    )
    if jac:
        result.njev = problem.njev
    if model is not None:
        result.fjac = array(model.qt, (n, n), "float64")
        result.r = floats(
            [v for i, row in enumerate(model.r) for v in row[i:]],
            (n * (n + 1) // 2,),
        )
        result.qtf = point(model.project(f))
    return result
