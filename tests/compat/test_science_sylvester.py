"""Linear matrix equation residuals and reference solutions."""

import numpy
import pytest
from piko.science import linalg
from scipy import linalg as reference


def sample(m, n, complex_input, rng):
    a = rng.normal(size=(m, n))
    if complex_input:
        a = a + 1j * rng.normal(size=(m, n))
    return a


@pytest.mark.parametrize("m,n", [(1, 1), (3, 7), (9, 2), (4, 4)])
@pytest.mark.parametrize(
    "ac,bc,qc",
    [
        (False, False, False),
        (True, True, True),
        (False, True, False),
        (False, False, True),
    ],
)
def test_sylvester(m, n, ac, bc, qc):
    rng = numpy.random.default_rng(42)
    a = sample(m, m, ac, rng)
    b = sample(n, n, bc, rng)
    q = sample(m, n, qc, rng)
    x = numpy.asarray(linalg.solve_sylvester(a, b, q).tolist())
    numpy.testing.assert_allclose(a @ x + x @ b, q, atol=2e-12)
    # Mixed types can route real Schur blocks to a complex triangular
    # solver in SciPy 1.18. Promote before computing the reference.
    dtype = numpy.result_type(a, b, q)
    numpy.testing.assert_allclose(
        x,
        reference.solve_sylvester(
            a.astype(dtype), b.astype(dtype), q.astype(dtype)
        ),
        atol=2e-12,
    )


@pytest.mark.parametrize("n", [1, 2, 5, 12])
@pytest.mark.parametrize("complex_input", [False, True])
def test_lyapunov(n, complex_input):
    rng = numpy.random.default_rng(13)
    a = sample(n, n, complex_input, rng) / (3 * n**0.5)
    q = sample(n, n, complex_input, rng)
    t = a - numpy.eye(n)
    x = numpy.asarray(linalg.solve_continuous_lyapunov(t, q).tolist())
    numpy.testing.assert_allclose(t @ x + x @ t.T.conj(), q, atol=2e-12)
    for method in (None, "direct", "bilinear"):
        x = numpy.asarray(
            linalg.solve_discrete_lyapunov(a, q, method=method).tolist()
        )
        numpy.testing.assert_allclose(x - a @ x @ a.T.conj(), q, atol=2e-12)
        numpy.testing.assert_allclose(
            x, reference.solve_discrete_lyapunov(a, q), atol=2e-12
        )


def test_matrix_equation_edges():
    assert linalg.solve_sylvester(
        numpy.empty((0, 0)), [[1]], numpy.empty((0, 1))
    ).shape == (0, 1)
    assert linalg.solve_continuous_lyapunov(
        numpy.empty((0, 0)), numpy.empty((0, 0))
    ).shape == (0, 0)
    with pytest.warns(linalg.LinAlgWarning):
        linalg.solve_sylvester([[1]], [[-1]], [[2]])
    with pytest.raises(linalg.LinAlgError):
        linalg.solve_discrete_lyapunov([[-1]], [[2]], method="bilinear")
    with pytest.raises(ValueError):
        linalg.solve_discrete_lyapunov([[1]], [[2]], method="unknown")
    with pytest.raises(ValueError):
        linalg.solve_sylvester([[1]], [[1]], [[2, 3]])
    with pytest.raises(ValueError):
        linalg.solve_continuous_lyapunov([[1]], numpy.eye(2))
