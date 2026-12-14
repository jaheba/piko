"""Initial-value integration, continuous solutions and zero crossings."""

import sys
from bisect import bisect_left
from itertools import pairwise

from piko.science._axis import floats, real_array
from piko.science._optimize_result import OptimizeResult
from piko.science.integrate._rk import RK23, RK45, _evaluate, _solution, _state


class _OdeSolution:
    """Piecewise continuous solution supporting either integration direction."""

    def __init__(self, solver, knots, pieces):
        self.ts = floats(knots, (len(knots),))
        self.t_min, self.t_max = sorted((knots[0], knots[-1]))
        self.n_segments = len(pieces)
        self._direction = solver.direction
        self._knots = [self._direction * v for v in knots]
        self._pieces = pieces
        self._n = solver.n
        self._dtype = solver.y.dtype

    def _at(self, t):
        i = bisect_left(self._knots, self._direction * t) - 1
        return self._pieces[max(0, min(i, self.n_segments - 1))].at(t)

    def __call__(self, t):
        """Evaluate the piecewise interpolant at one or more times."""
        return _evaluate(t, self._n, self._dtype, self._at)


class _Event:
    def __init__(self, event, args, solver):
        self._function = event
        self._args = args
        terminal = getattr(event, "terminal", False) or 0
        if terminal < 0 or int(terminal) != terminal:
            raise ValueError(
                "An event terminal count must be a nonnegative integer"
            )
        self.limit = terminal
        self.direction = getattr(event, "direction", 0)
        self.times = []
        self.states = []
        self._last = self(solver.t, solver.y)

    def __call__(self, t, y):
        return float(self._function(t, y, *self._args))

    def crossed(self, t, y):
        old = self._last
        new = self(t, y)
        self._last = new
        return (old <= 0 <= new and self.direction >= 0) or (
            old >= 0 >= new and self.direction <= 0
        )

    def locate(self, step):
        from piko.science.optimize import brentq

        tol = 4 * sys.float_info.epsilon
        return brentq(
            lambda t: self(t, step(t)),
            step.t_min,
            step.t_max,
            xtol=tol,
            rtol=tol,
        )


def _events(active, step, direction):
    # When several events cross in one step, a terminal event suppresses
    # later roots in the direction of integration, including backward runs.
    roots = [(event.locate(step), event) for event in active]
    roots.sort(key=lambda pair: direction * pair[0])
    for time, event in roots:
        event.times.append(time)
        state = step.at(time)
        event.states.append(state)
        if len(event.times) == event.limit:
            return time, state
    return None


def _grid(t_eval, start, stop):
    if t_eval is None:
        return None
    t = real_array(t_eval)
    if t.ndim != 1:
        raise ValueError("t_eval must be a vector")
    values = list(map(float, t._flat()))
    lo, hi = sorted((start, stop))
    if not all(lo <= v <= hi for v in values):
        raise ValueError("t_eval must lie within t_span")
    direction = 1 if stop >= start else -1
    if any((v - u) * direction <= 0 for u, v in pairwise(values)):
        raise ValueError(
            "t_eval must be strictly ordered in the integration direction"
        )
    return values


def solve_ivp(
    fun,
    t_span,
    y0,
    method="RK45",
    t_eval=None,
    dense_output=False,
    events=None,
    vectorized=False,
    args=None,
    **options,
):
    """Integrate a first-order system using adaptive RK23 or RK45 steps."""
    methods = {"RK23": RK23, "RK45": RK45}
    if method in methods:
        method = methods[method]
    if method not in (RK23, RK45):
        raise ValueError("Expected RK23 or RK45")
    start, stop = map(float, t_span)
    grid = _grid(t_eval, start, stop)
    args = () if args is None else tuple(args)
    solver = method(
        lambda t, y: fun(t, y, *args),
        start,
        y0,
        stop,
        vectorized=vectorized,
        **options,
    )
    dtype = solver.y.dtype
    monitors = []
    if events is not None:
        functions = [events] if callable(events) else events
        monitors = [_Event(event, args, solver) for event in functions]

    knots, pieces = [start], []
    times, states = (
        ([start], [solver.y.tolist()]) if grid is None else ([], [])
    )
    status = 0
    message = (
        "The solver successfully reached the end of the integration interval."
    )
    while solver.status == "running":
        failure = solver.step()
        if failure:
            status, message = -1, failure
            break
        t = solver.t
        state = solver.y
        active = [event for event in monitors if event.crossed(t, state)]
        step = solver.dense_output() if active or dense_output else None
        if active:
            hit = _events(active, step, solver.direction)
            if hit is not None:
                t, values = hit
                state = _state(values, dtype)
                status, message = 1, "A termination event occurred."

        if grid is None:
            times.append(t)
            states.append(state.tolist())
        elif start != stop:
            while (
                len(times) < len(grid)
                and (grid[len(times)] - t) * solver.direction <= 0
            ):
                if step is None:
                    step = solver.dense_output()
                query = grid[len(times)]
                times.append(query)
                states.append(step.at(query))
        if dense_output:
            knots.append(t)
            pieces.append(step)
        if status:
            break

    t_events = y_events = None
    if events is not None:
        t_events = [
            floats(event.times, (len(event.times),)) for event in monitors
        ]
        y_events = [
            _solution(event.states, solver.n, dtype).T
            if event.states
            else _state([], dtype)
            for event in monitors
        ]
    return OptimizeResult(
        t=floats(times, (len(times),)) if times else [],
        y=_solution(states, solver.n, dtype) if times else [],
        sol=_OdeSolution(solver, knots, pieces) if pieces else None,
        t_events=t_events,
        y_events=y_events,
        nfev=solver.nfev,
        njev=solver.njev,
        nlu=solver.nlu,
        status=status,
        message=message,
        success=status >= 0,
    )
