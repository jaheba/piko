"""Analytic derivatives, finite differences and line-search conditions."""

import numpy
import pytest
from piko.science import optimize
from scipy import optimize as reference

from piko import np


@pytest.mark.parametrize("shape", [(2,), (5,), (10, 3), (2, 3, 4)])
@pytest.mark.parametrize("dtype", ["float64", "float32", "int32"])
def test_rosen(shape, dtype):
    values = (numpy.random.default_rng(42).normal(size=shape) * 3).astype(
        dtype
    )
    x = np.array(values.tolist(), dtype=dtype)
    numpy.testing.assert_allclose(
        optimize.rosen(x).tolist(), reference.rosen(values), rtol=2e-6
    )
    numpy.testing.assert_allclose(
        optimize.rosen_der(x).tolist(), reference.rosen_der(values), rtol=2e-6
    )
    if len(shape) == 1:
        p = values[::-1]
        numpy.testing.assert_allclose(
            optimize.rosen_hess(x).tolist(),
            reference.rosen_hess(values),
            rtol=2e-6,
        )
        numpy.testing.assert_allclose(
            optimize.rosen_hess_prod(x, x[::-1]).tolist(),
            reference.rosen_hess_prod(values, p),
            rtol=2e-6,
        )


@pytest.mark.parametrize("eps", [1e-6, -1e-6, [1e-5, 1e-7]])
def test_derivative(eps):
    def f(x, weight):
        a, b = x.tolist()
        return [a * b, weight * b * b, a + b]

    def grad(x, weight):
        a, b = x.tolist()
        return [[b, a], [0, 2 * weight * b], [1, 1]]

    x = [0.2, -3.0]
    y = optimize.approx_fprime(x, f, eps, 5.0)
    numpy.testing.assert_allclose(
        y.tolist(), reference.approx_fprime(x, f, eps, 5.0)
    )
    error = optimize.check_grad(f, grad, x, 5.0, epsilon=eps)
    assert error == pytest.approx(
        reference.check_grad(f, grad, x, 5.0, epsilon=eps), abs=1e-9
    )
    assert optimize.check_grad(optimize.rosen, optimize.rosen_der, x) < 1e-4


@pytest.mark.parametrize("scale", [0.03, 1.0, 3.0, 100.0])
def test_wolfe(scale):
    x = numpy.array([-1.2, 1.0, 0.6])
    g = reference.rosen_der(x)
    p = -scale * g
    old = reference.rosen(x)
    step, fc, gc, new, previous, slope = optimize.line_search(
        optimize.rosen,
        optimize.rosen_der,
        x.tolist(),
        p.tolist(),
        gfk=g.tolist(),
        old_fval=old,
        c2=0.4,
    )
    assert fc >= gc >= 1
    assert previous == old
    trial = x + step * p
    assert new == pytest.approx(reference.rosen(trial))
    numpy.testing.assert_allclose(slope.tolist(), reference.rosen_der(trial))
    assert new <= old + 1e-4 * step * (g @ p)
    assert abs(p @ slope.tolist()) <= 0.4 * abs(p @ g)


def test_quadratic_search():
    def function(x, scale):
        return scale * (x[0] ** 2 + x[1] ** 2)

    def gradient(x, scale):
        return 2 * scale * x

    x = [1.0, 2.0]
    p = [-1.0, -2.0]
    actual = optimize.line_search(function, gradient, x, p, args=(2.0,))
    expected = reference.line_search(
        function, gradient, numpy.array(x), numpy.array(p), args=(2.0,)
    )
    assert actual[:5] == expected[:5]
    assert actual[5].tolist() == [0.0, 0.0]
    assert (
        optimize.line_search(function, gradient, x, p, args=(2.0,), amax=0.4)[
            0
        ]
        == 0.4
    )
    accepted = []

    def condition(step, new_x, value, grad):
        accepted.append((step, new_x.tolist(), value, grad.tolist()))
        return True

    assert (
        optimize.line_search(
            function, gradient, x, p, args=(2.0,), extra_condition=condition
        )[0]
        == 1.0
    )
    assert accepted == [(1.0, [0.0, 0.0], 0.0, [0.0, 0.0])]
    with pytest.warns(RuntimeWarning):
        assert (
            optimize.line_search(function, gradient, x, x, args=(1.0,))[0]
            is None
        )


def test_bad_inputs():
    with pytest.raises(ValueError):
        optimize.approx_fprime([1], lambda x: [1] if x[0] == 1 else [1, 2])
    with pytest.raises(ValueError):
        optimize.rosen_hess_prod([1, 2], [1])
    with pytest.raises(ValueError):
        optimize.line_search(
            optimize.rosen, optimize.rosen_der, [1.0, 2.0], [1, 2], c1=0.91
        )
    with pytest.raises(ValueError):
        optimize.check_grad(optimize.rosen, lambda x: [0], [1, 2])
