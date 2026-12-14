"""Root finding and optimization for real functions."""

from piko.science._optimize_result import OptimizeResult, RootResults
from piko.science.optimize._assignment import (
    linear_sum_assignment,
)
from piko.science.optimize._bounded import (
    lsq_linear,
)
from piko.science.optimize._curve import (
    OptimizeWarning,
    curve_fit,
)
from piko.science.optimize._inverse import (
    LbfgsInvHessProduct,
)
from piko.science.optimize._least_squares import (
    least_squares,
)
from piko.science.optimize._levenberg import (
    leastsq,
)
from piko.science.optimize._linear import (
    nnls,
)
from piko.science.optimize._minimize import (
    minimize,
)
from piko.science.optimize._objective import (
    approx_fprime,
    check_grad,
)
from piko.science.optimize._roots import (
    bisect,
    brentq,
    newton,
    ridder,
    root_scalar,
)
from piko.science.optimize._rosen import (
    rosen,
    rosen_der,
    rosen_hess,
    rosen_hess_prod,
)
from piko.science.optimize._scalar import (
    bracket,
    brent,
    fminbound,
    golden,
    minimize_scalar,
)
from piko.science.optimize._search import (
    line_search,
)
from piko.science.optimize._solve import (
    fsolve,
    root,
)

__all__ = [
    "LbfgsInvHessProduct",
    "OptimizeResult",
    "OptimizeWarning",
    "RootResults",
    "approx_fprime",
    "bisect",
    "bracket",
    "brent",
    "brentq",
    "check_grad",
    "curve_fit",
    "fminbound",
    "fsolve",
    "golden",
    "least_squares",
    "leastsq",
    "line_search",
    "linear_sum_assignment",
    "lsq_linear",
    "minimize",
    "minimize_scalar",
    "newton",
    "nnls",
    "ridder",
    "root",
    "root_scalar",
    "rosen",
    "rosen_der",
    "rosen_hess",
    "rosen_hess_prod",
]
