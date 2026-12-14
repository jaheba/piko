"""Sampled integration, quadrature and initial-value problems."""

from piko.science.integrate._ivp import solve_ivp
from piko.science.integrate._nested import dblquad, nquad, tplquad
from piko.science.integrate._quad_vec import quad_vec
from piko.science.integrate._quadrature import IntegrationWarning, quad
from piko.science.integrate._rk import RK23, RK45
from piko.science.integrate._sampled import (
    cumulative_simpson,
    cumulative_trapezoid,
    fixed_quad,
    romb,
    simpson,
    trapezoid,
)

__all__ = [
    "RK23",
    "RK45",
    "IntegrationWarning",
    "cumulative_simpson",
    "cumulative_trapezoid",
    "dblquad",
    "fixed_quad",
    "nquad",
    "quad",
    "quad_vec",
    "romb",
    "simpson",
    "solve_ivp",
    "tplquad",
    "trapezoid",
]
