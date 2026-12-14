"""Differential entropy of gamma-family distributions."""

import math

from piko.science._zeta import digamma

_NORMAL = (1 + math.log(math.tau)) / 2


def log_gamma_entropy(a):
    """Entropy of log X for a unit-scale gamma variable X of shape a."""
    if a < 12:
        return math.lgamma(a) + a * (1 - digamma(a))
    # Combine the log-gamma and digamma expansions (DLMF 5.11) first.
    # This leaves terms B_2k / ((2k-1) a^(2k-1)) after cancellation.
    r = 1.0 / a
    t = r * r
    series = 1 / 6 + t * (
        -1 / 90
        + t * (1 / 210 + t * (-1 / 210 + t * (5 / 594 - t * 691 / 30030)))
    )
    return _NORMAL - 0.5 * math.log(a) + r * series


def gamma(a):
    return log_gamma_entropy(a) + digamma(a)


def beta(a, b):
    # The Jacobian of the logit transform contributes E[log X(1-X)].
    return (
        log_gamma_entropy(a)
        + log_gamma_entropy(b)
        - log_gamma_entropy(a + b)
        + digamma(a)
        + digamma(b)
        - 2 * digamma(a + b)
    )


def fisher(a, b):
    # The log odds of Beta(a,b) has the same entropy as log F(2a,2b).
    return (
        log_gamma_entropy(a)
        + log_gamma_entropy(b)
        - log_gamma_entropy(a + b)
        + (digamma(a) - math.log(a))
        - (digamma(b) - math.log(b))
    )


def student(df):
    if df == math.inf:
        return _NORMAL
    a = df / 2
    return (
        0.5 * (math.log(df) + math.log(math.pi) + 1 - digamma(a))
        + log_gamma_entropy(a)
        - log_gamma_entropy(a + 0.5)
    )
