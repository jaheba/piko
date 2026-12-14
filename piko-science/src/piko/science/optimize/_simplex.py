"""Derivative-free simplex minimization."""

import math
import operator

from piko.science._axis import floats, real_array
from piko.science._optimize_result import OptimizeResult
from piko.science.linalg._matrix import rows
from piko.science.optimize._objective import point

_MESSAGES = {
    0: "Optimization terminated successfully.",
    1: "Maximum number of function evaluations has been exceeded.",
    2: "Maximum number of iterations has been exceeded.",
    99: "`callback` raised `StopIteration`.",
}


def _initial(x, initial, low, high):
    n = len(x)
    if initial is None:
        vertices = [x.copy() for _ in range(n + 1)]
        for i, v in enumerate(x):
            vertices[i + 1][i] = v * 1.05 if v else 0.00025
    else:
        a = real_array(initial)
        if a.shape != (n + 1, n):
            raise ValueError("Expected initial_simplex of shape (n+1, n)")
        vertices = rows(a)
    for vertex in vertices:
        for i, (v, a, b) in enumerate(zip(vertex, low, high)):
            # Reflect first to avoid collapsing vertices at an upper bound.
            vertex[i] = min(b, max(a, 2 * b - v if v > b else v))
    return vertices


def _limit(value):
    return (
        math.inf
        if value is None or value == math.inf
        else operator.index(value)
    )


def nelder_mead(problem, x, observe, options):
    n = len(x)
    high, low = problem.high, problem.low
    xatol, fatol = options.get("xatol", 1e-4), options.get("fatol", 1e-4)
    if options.get("adaptive"):
        expansion, contraction, shrink = 1 + 2 / n, 0.75 - 0.5 / n, 1 - 1 / n
    else:
        expansion, contraction, shrink = 2.0, 0.5, 0.5
    iterations = _limit(options.get("maxiter"))
    evaluations = _limit(options.get("maxfev"))
    if iterations == evaluations == math.inf:
        iterations = evaluations = n * 200

    def evaluate(vertex):
        if problem.nfev >= evaluations:
            return math.inf, vertex
        return problem.value(vertex), vertex

    vertices = _initial(x, options.get("initial_simplex"), low, high)
    simplex = [evaluate(v) for v in vertices]
    simplex.sort(key=operator.itemgetter(0))
    nit, status = 1, 0
    while problem.nfev < evaluations and nit < iterations:
        minimum, best = simplex[0]
        maximum, worst = simplex[-1]
        if maximum - minimum <= fatol and all(
            abs(a - b) <= xatol
            for _, vertex in simplex[1:]
            for a, b in zip(vertex, best)
        ):
            break
        center = [sum(col) / n for col in zip(*(v for _, v in simplex[:-1]))]

        def move(scale, origin=center, other=worst):
            return evaluate(
                [
                    min(b, max(a, (1 + scale) * v - scale * w))
                    for v, w, a, b in zip(origin, other, low, high)
                ]
            )

        reflected = move(1.0)
        if reflected[0] < minimum:
            expanded = move(expansion)
            simplex[-1] = expanded if expanded[0] < reflected[0] else reflected
        elif reflected[0] < simplex[-2][0]:
            simplex[-1] = reflected
        else:
            outside = reflected[0] < maximum
            contracted = move(contraction if outside else -contraction)
            if (outside and contracted[0] <= reflected[0]) or (
                not outside and contracted[0] < maximum
            ):
                simplex[-1] = contracted
            else:
                for i in range(1, n + 1):
                    if problem.nfev >= evaluations:
                        break
                    simplex[i] = move(-shrink, best, simplex[i][1])
        simplex.sort(key=operator.itemgetter(0))
        nit += 1
        if observe(simplex[0][1], simplex[0][0]):
            status = 99
            break

    if not status:
        if problem.nfev >= evaluations:
            status = 1
        elif nit >= iterations:
            status = 2
    costs = [f for f, _ in simplex]
    data = [v for _, vertex in simplex for v in vertex]
    return OptimizeResult(
        x=point(simplex[0][1]),
        fun=costs[0],
        nit=nit,
        nfev=problem.nfev,
        status=status,
        success=status == 0,
        message=_MESSAGES[status],
        final_simplex=(floats(data, (n + 1, n)), floats(costs, (n + 1,))),
    )
