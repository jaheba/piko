"""Finite two-sided Kolmogorov-Smirnov distribution.

Methods and crossover regions follow Simard and L'Ecuyer (2011),
Computing the Two-Sided Kolmogorov-Smirnov Distribution, JSS 39(11).
https://doi.org/10.18637/jss.v039.i11
"""

import math

from piko.science._kolmogorov import smirnov
from piko.science._tails import _stirling


def _durbin(n, d):
    # Durbin's transition matrix accounts for the two fractional end
    # intervals. We need only the central entry of its nth power.
    k = math.ceil(n * d)
    h = k - n * d
    m = 2 * k - 1
    reciprocal = [1.0]
    for j in range(1, m + 1):
        reciprocal.append(reciprocal[-1] / j)
    matrix = []
    for i in range(m):
        row = [reciprocal[i - j + 1] if j <= i + 1 else 0.0 for j in range(m)]
        row[0] *= 1 - h ** (i + 1)
        matrix.append(row)
    for j in range(m):
        matrix[-1][j] -= h ** (m - j) * reciprocal[m - j]
    if h > 0.5:
        matrix[-1][0] += (2 * h - 1) ** m * reciprocal[m]
    # Incorporate e**(-n) into the power, leaving a final scale of
    # approximately sqrt(2*pi*n) instead of the underflowing n!/n**n.
    matrix = [[x / math.e for x in row] for row in matrix]
    v = [0.0] * m
    v[k - 1] = 1.0
    exponent = n
    while exponent:
        if exponent & 1:
            v = [math.sumprod(row, v) for row in matrix]
        exponent >>= 1
        if exponent:
            columns = list(zip(*matrix))
            matrix = [
                [math.sumprod(row, col) for col in columns] for row in matrix
            ]
    if n < 20:
        factor = math.factorial(n) * (math.e / n) ** n
    else:
        factor = math.sqrt(math.tau * n) * math.exp(_stirling(n))
    return v[k - 1] * factor


def _pelz_good(n, z):
    # Equation (6), combined in powers of 1/sqrt(n) before summing.
    # Both series are even. Only positive integer and half-integer
    # indices are needed. Here z <= sqrt(2.2).
    t = z * z
    r = 1 / math.sqrt(n)
    terms = []
    for k in range(1, 7):
        a = (math.pi * (k - 0.5)) ** 2
        k1 = (a - t) / (6 * z**3)
        k2 = (
            6 * t**3 + 2 * t * t + a * t * (2 * t - 5) + a * a * (1 - 2 * t)
        ) / (72 * t**3)
        k3 = (
            a**3 * (5 - 30 * t)
            + a * a * t * (212 * t - 60)
            + a * t * t * (135 - 96 * t)
            - t**3 * (30 + 90 * t)
        ) / (6480 * z**9)
        terms.append(
            math.exp(-a / (2 * t)) * (1 + r * (k1 + r * (k2 + r * k3)))
        )
        b = (math.pi * k) ** 2
        terms.append(
            math.exp(-b / (2 * t))
            * r
            * r
            * b
            * (-1 / (36 * t) + r * (3 * t - b) / (216 * z**5))
        )
    return math.sqrt(math.tau) / z * sum(terms)


def two_sided(n, d):
    if d >= 1:
        return 0.0
    if d <= 0.5 / n:
        return 1.0
    if d >= 0.5:
        return min(1.0, 2 * smirnov(n, d))
    w = n * d * d
    if w < 0.01:
        return 1.0
    if w >= (4.0 if n <= 140 else 2.2):
        return min(1.0, 2 * smirnov(n, d))
    if n <= 140 or (n <= 100000 and n * d**1.5 < 1.4):
        cdf = _durbin(n, d)
    else:
        cdf = _pelz_good(n, math.sqrt(w))
    return min(1.0, max(0.0, 1.0 - cdf))
