"""Real zeta functions and logarithmic derivatives of gamma."""

import numpy as np
import pytest
from piko.science import special as s
from scipy import special as ref

from piko import np as p


@pytest.mark.parametrize(
    "name", ["digamma", "loggamma", "rgamma", "psi", "zeta", "zetac"]
)
def test_real(name):
    x = np.array(
        [
            -np.inf,
            -100.0,
            -72.25,
            -11,
            -4.5,
            -1.5,
            -1,
            -0.75,
            -0.001,
            -1e-22,
            -0.0,
            0.0,
            1e-19,
            0.1,
            0.76,
            1.0,
            1.02,
            1.4616321449683622,
            2.0,
            5.0,
            15.0,
            55.0,
            91.0,
            170.0,
            200.0,
            300.0,
            np.inf,
            np.nan,
        ]
    )
    out = p.empty(len(x))
    assert getattr(s, name)(x.tolist(), out=out) is out
    np.testing.assert_allclose(
        out.tolist(), getattr(ref, name)(x), rtol=5.0e-13, atol=2.0e-15
    )
    assert getattr(s, name)(0.5) == pytest.approx(getattr(ref, name)(0.5))


def test_precise_tails():
    # Independent references evaluated to 70 digits. SciPy truncates
    # zetac to zero once x exceeds about 127.
    assert s.psi(0) == -np.inf
    assert s.zeta(-143.99994691542858) == pytest.approx(
        1.6993426846802183e130, rel=1.0e-13
    )
    assert s.zeta(11, -2.5) == pytest.approx(
        1.1096486555426022e-6, rel=1.0e-14, abs=0.0
    )
    assert s.zeta(25.531257224392522, 13.864576933499796) == pytest.approx(
        8.480262008309648e-30, rel=1.0e-13, abs=0.0
    )


def test_root():
    x = 1.4616321449683622
    for v in (np.nextafter(x, 0).item(), x, np.nextafter(x, 2).item()):
        np.testing.assert_allclose(s.psi(v), ref.psi(v), rtol=5e-15)
    assert s.psi is s.digamma


@pytest.mark.parametrize("name", ["zeta", "zetac"])
def test_riemann(name):
    x = np.r_[
        np.linspace(-150, 0, 500),
        np.linspace(0.001, 2, 100),
        np.geomspace(2, 126, 500),
    ]
    np.testing.assert_allclose(
        getattr(s, name)(x.tolist()).tolist(),
        getattr(ref, name)(x),
        rtol=7e-13,
        atol=1.0e-310,
    )


@pytest.mark.parametrize(
    "power", [0.1, 1, 1.01, 1.5, 2, 3, 5, 11, 30, 51, 100]
)
def test_shift(power):
    x = np.r_[
        -5.0,
        -2.5,
        -1.3,
        -1,
        -0.002,
        0.0,
        np.geomspace(0.01, 1e9, 200),
        np.inf,
        np.nan,
    ]
    with np.errstate(all="ignore"):
        expected = ref.zeta(power, x)
        if power in (3, 5, 11, 51):
            # At negative half-integers exact opposite terms cancel.
            expected[1] = ref.zeta(power, 3.5)
    np.testing.assert_allclose(
        s.zeta(power, x.tolist()).tolist(),
        expected,
        rtol=5.0e-13,
        atol=2.0e-15,
    )


def test_polygamma():
    n = np.arange(9)[:, None]
    x = np.geomspace(0.01, 1.0e5, 100)
    np.testing.assert_allclose(
        s.polygamma(n.tolist(), x.tolist()).tolist(),
        ref.polygamma(n, x),
        rtol=5.0e-13,
    )
    assert s.zeta(3, -1_000_000.5) == pytest.approx(
        s.zeta(3, 1_000_001.5), rel=2.0e-15, abs=0.0
    )
    assert s.zetac(1000) == pytest.approx(2.0**-1000, rel=1.0e-15, abs=0.0)


@pytest.mark.parametrize("d", [1, 2, 7, 10])
def test_multivariate(d):
    x = np.arange(12.0).reshape(3, 4) + d
    np.testing.assert_allclose(
        s.multigammaln(x.tolist(), d).tolist(), ref.multigammaln(x, d)
    )
    assert s.multigammaln(d, d) == pytest.approx(ref.multigammaln(d, d))
    with pytest.raises(ValueError):
        s.multigammaln((d - 1) / 2, d)
    with pytest.raises(ValueError):
        s.multigammaln(3, d + 0.5)
