"""Derivative-free direction set minimization against SciPy."""

import numpy as np
import pytest
from piko.science import optimize as opt
from scipy import optimize as ref


@pytest.mark.parametrize(
    "start", [[-1.2, 1.0], [2.0, 2.0], [1.2, 0.7, 0.5], [1.0, 1.0]]
)
def test_valley(start):
    kw = {"method": "Powell", "tol": 1.0e-8}
    a = opt.minimize(opt.rosen, start, **kw)
    b = ref.minimize(ref.rosen, start, **kw)
    assert a.success and b.success
    np.testing.assert_allclose(a.x.tolist(), b.x, atol=2.0e-7)
    assert a.fun < 1.0e-14
    assert a.direc.shape == (len(start), len(start))


@pytest.mark.parametrize(
    "bounds",
    [
        [(0.0, 1.0), (-5.0, 3.0)],
        [(None, 1.0), (0.0, None)],
        [(0.0, None), (None, None)],
        [(2.0, 2.0), (None, None)],
        [(1.0, 1.0), (-1.0, -1.0)],
    ],
)
def test_bounded(bounds):
    history = []

    def objective(x, a, b):
        for v, (lo, hi) in zip(x, bounds):
            assert (lo is None or v >= lo) and (hi is None or v <= hi)
        history.append(x.tolist())
        return (x[0] - a) ** 2 + 2 * (x[1] - b) ** 2

    x = [lower if lower is not None else 0.0 for lower, upper in bounds]
    result = opt.minimize(
        objective,
        x,
        args=(1.5, -1.0),
        method="powell",
        bounds=bounds,
        tol=1.0e-9,
    )
    assert result.nfev == len(history)
    assert result.success
    np.testing.assert_allclose(
        result.x.tolist(),
        [
            max(
                lo if lo is not None else -np.inf,
                min(t, hi if hi is not None else np.inf),
            )
            for t, (lo, hi) in zip((1.5, -1.0), bounds)
        ],
        atol=2.0e-7,
    )


def test_directions():
    result = opt.minimize(
        lambda x: abs(x[0] - x[1]) + abs(x[1] - 2.0),
        [-1.0, -1.0],
        method="powell",
        options={"direc": [[1.0, 1.0], [1.0, -1.0]], "return_all": True},
        tol=1.0e-9,
    )
    assert result.success and result.fun < 1.0e-7
    assert len(result.allvecs) == result.nit + 1
    with pytest.warns(opt.OptimizeWarning):
        opt.minimize(
            lambda x: x[0] ** 2,
            [1.0, 1.0],
            method="powell",
            options={"direc": [[1.0, 1.0], [1.0, 1.0]]},
        )
    with pytest.raises(ValueError):
        opt.minimize(
            opt.rosen,
            [0.0, 1.0],
            method="powell",
            options={"direc": [1.0, 1.0]},
        )


def test_box_face_descent():
    # A rotated search direction can be blocked at x[1] = 1 while
    # either of the other coordinates still reduces the residual.
    a = np.array(
        [
            [3, -1, -2],
            [3, 1, -1],
            [1, 0, 3],
            [-2, 3, 3],
            [-2, -2, 0],
            [-3, -1, 0],
        ]
    )
    b = np.array([3, 3, -2, 3, -3, 2])

    def objective(x):
        residual = a @ x.tolist() - b
        return float(residual @ residual)

    fit = opt.minimize(
        objective,
        [0.0] * 3,
        method="Powell",
        bounds=[(-1, 1), (-1, 1), (-1, None)],
        tol=1.0e-9,
    )
    target = ref.lsq_linear(
        a.astype(float), b, bounds=([-1.0] * 3, [1.0, 1.0, np.inf])
    )
    assert fit.success
    assert fit.fun == pytest.approx(2 * target.cost, abs=1.0e-8)


def test_stopping():
    def stop(intermediate_result):
        assert intermediate_result.fun == pytest.approx(
            opt.rosen(intermediate_result.x)
        )
        raise StopIteration

    for callback, options, status in [
        (stop, {}, 99),
        (None, {"maxfev": 3}, 1),
        (None, {"maxiter": 1}, 2),
    ]:
        result = opt.minimize(
            opt.rosen,
            [-1.2, 1.0],
            method="Powell",
            options=options,
            callback=callback,
        )
        assert not result.success and result.status == status
        if status == 1:
            assert result.nfev == 3
    assert not opt.minimize(lambda x: np.nan, [1.0], method="powell").success
    assert opt.minimize(lambda x: 1.0, [1.0], method="powell").success
