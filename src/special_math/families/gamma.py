"""
special_math/families/gamma.py
Family 3: Gamma, Beta, digamma, and incomplete functions.

Functions:
- log_gamma(z), gamma(z)              Lanczos + reflection; log-space to dodge the
                                      float64 overflow at z >~ 171.6
- digamma(z)                          recurrence to large z + Bernoulli asymptotics,
                                      reflection for z < 1
- gammainc_lower(s, x)                gamma(s, x)
- gammainc_upper(s, x)                Gamma(s, x), with gamma + Gamma = Gamma(s)
- gammainc_p / gammainc_q             regularized P(s,x), Q(s,x)
- log_beta(a, b), beta(a, b)
- betainc(a, b, x)                    regularized I_x(a, b)
- betainc_raw(a, b, x)                B(x; a, b)

Regime partitioning (monograph):
- incomplete gamma: convergent power series for x < s + 1, Lentz continued fraction
  for x >= s + 1 (the CF is only reliable once x exceeds s, which is why s + 1 is the
  switch);
- incomplete beta: symmetry I_x(a,b) = 1 - I_{1-x}(b,a) applied when
  x < (a+1)/(a+b+2), so the continued fraction is always evaluated on the side where
  it converges fastest; log-space for the B(a,b) normalisation (Gamma(a+b) overflows
  for a+b >~ 171.6 even though the ratio does not).
"""
from __future__ import annotations

import math

import numpy as np

from .._scaling import EPS
from ..core.fractions import modified_lentz

# Gamma overflows float64 once Gamma(z) > DBL_MAX, i.e. z >~ 171.624.
_GAMMA_OVERFLOW = 171.624

# Lanczos g=6, n=13 (double-precision coefficients).  These follow from the same
# interpolation condition at z = 0..12 that reproduces the previous g=7, n=9 set at
# z = 0..8, solved at 60 digits and rounded once to double.  The approximation error
# drops from ~1e-15 to ~1e-17: gamma(2.5) and the gammainc_p/q value there round to
# the exact double, and the [0, 10) worst drops from 8.8e-15 to 5.6e-15 (the
# remaining error is the rounded float evaluation of the log-Gamma formula).
_LANCZOS = (
    1.0,
    228.93440304041488,
    -342.81041278908236,
    151.38431069649843,
    -20.011749158381487,
    0.46190341429239595,
    -0.00012063159929395523,
    -3.121246794415422e-06,
    3.1038601541661656e-06,
    -1.7889885878995858e-06,
    7.374643573811941e-07,
    -1.9390496002303287e-07,
    2.4006595178060283e-08,
)
_LANCZOS_G = 6.0

# Bernoulli numbers B_2k for the digamma asymptotic series.
_BERN = (1.0 / 6.0, -1.0 / 30.0, 1.0 / 42.0, -1.0 / 30.0, 5.0 / 66.0,
         -691.0 / 2730.0, 7.0 / 6.0)

__all__ = [
    "log_gamma",
    "gamma",
    "digamma",
    "gammainc_lower",
    "gammainc_upper",
    "gammainc_p",
    "gammainc_q",
    "log_beta",
    "beta",
    "betainc",
    "betainc_raw",
]


# ---------------------------------------------------------------------------
# Gamma
# ---------------------------------------------------------------------------

def _stirling_log_gamma(z: float) -> float:
    """
    log Gamma(z) via Stirling's series + Bernoulli corrections, for z >= 10.

    The Lanczos form is accurate to ~1e-15 in absolute terms on (0, 10]; at z ~ 100
    its absolute error is comparable to log Gamma but its *relative* error grows,
    so the asymptotic form (whose first omitted term is ~B_16/(16 z^15)) is used
    beyond 10.
    """
    s = (z - 0.5) * math.log(z) - z + 0.5 * math.log(2.0 * math.pi)
    inv = 1.0 / z
    inv2 = inv * inv
    power = inv                     # z^{-(2k-1)} for k = 1
    for k, b in enumerate(_BERN, start=1):
        s += b / (2.0 * k * (2.0 * k - 1.0)) * power
        power *= inv2
    return s


def _lanczos_log_gamma_positive(z: float) -> float:
    """log Gamma(z) for z > 0 via the Lanczos series (g = 6, n = 13)."""
    z -= 1.0
    x = _LANCZOS[0]
    for i in range(1, 13):
        x += _LANCZOS[i] / (z + i)
    t = z + _LANCZOS_G + 0.5
    return 0.5 * math.log(2.0 * math.pi) + (z + 0.5) * math.log(t) - t + math.log(x)


def log_gamma(z: float) -> np.float64:
    """
    log Gamma(z), real z (poles at z = 0, -1, -2, ...).

    Uses the Lanczos series for z > 0 and the reflection
    Gamma(z)Gamma(1-z) = pi/sin(pi z) for z < 1, so the logarithm never has to
    represent Gamma itself -- which is what lets z > 171.6 work.
    """
    z = float(z)

    if z <= 0.0 and z == math.floor(z):
        return np.float64(float("inf"))   # simple pole

    if z < 0.5:
        # Reflection: log|Gamma(z)| = log(pi) - log|sin(pi z)| - log|Gamma(1-z)|
        sin_pz = abs(math.sin(math.pi * z))
        return np.float64(math.log(math.pi) - math.log(sin_pz)
                          - float(log_gamma(1.0 - z)))

    # Exact integers: log Gamma(n) = log((n-1)!), summed with compensated addition so
    # that log Gamma(1) = log Gamma(2) = 0 exactly (the Lanczos series leaves a
    # ~9e-16 residue there, which would poison log_beta(1,1)).
    if z == math.floor(z) and z <= 171.0:
        n = int(z)
        if n <= 2:
            return np.float64(0.0)
        return np.float64(math.fsum(math.log(k) for k in range(1, n)))

    if z >= 10.0:
        return np.float64(_stirling_log_gamma(z))
    return np.float64(_lanczos_log_gamma_positive(z))


def gamma(z: float) -> np.float64:
    """Gamma(z) for real z, +inf at the poles and past the float64 overflow bound."""
    z = float(z)

    if z <= 0.0 and z == math.floor(z):
        return np.float64(float("inf"))

    # Exact small integers keep their exact float64 values.
    if z == math.floor(z) and 0.0 < z <= 23.0:
        return np.float64(float(math.factorial(int(z) - 1)))

    if z < 0.5:
        # Reflection keeps the sign: Gamma(z) = pi/(sin(pi z) Gamma(1-z)).  Taking
        # exp(log|Gamma|) instead would silently discard the sign for negative z.
        return np.float64(math.pi / (math.sin(math.pi * z) * float(gamma(1.0 - z))))

    if z > _GAMMA_OVERFLOW:
        return np.float64(float("inf"))

    lg = float(log_gamma(z))
    if lg > math.log(np.finfo(np.float64).max):
        return np.float64(float("inf"))
    return np.float64(math.exp(lg))


# ---------------------------------------------------------------------------
# Digamma
# ---------------------------------------------------------------------------

def digamma(z: float) -> np.float64:
    """
    psi(z) = d/dz log Gamma(z).

    Recurrence psi(z+1) = psi(z) + 1/z lifts the argument to z >= 10, where the
    Bernoulli asymptotic series converges to float64 precision; the reflection
    psi(1-z) - psi(z) = pi cot(pi z) handles z < 1.
    """
    z = float(z)

    if z <= 0.0 and z == math.floor(z):
        return np.float64(float("nan"))    # poles

    if z < 0.0:
        # Reflection maps z < 0 to 1 - z > 1, so this recursion always terminates.
        # (Using it for 0 < z < 1 would map into itself and loop forever; that band is
        # instead lifted by the recurrence below.)
        return np.float64(float(digamma(1.0 - z)) - math.pi / math.tan(math.pi * z))

    # Recurrence up to 20.  The 1/z corrections are accumulated with fsum: naive
    # sequential addition of ~18 terms costs ~18 ulp, which showed up as a ~70 ulp
    # error in psi(1.5).
    shifts = []
    while z < 20.0:
        shifts.append(-1.0 / z)
        z += 1.0
    acc = math.fsum(shifts) if shifts else 0.0

    inv = 1.0 / z
    inv2 = inv * inv
    # psi(z) ~ ln z - 1/(2z) - sum_k B_2k / (2k z^{2k})
    series = math.log(z) - 0.5 * inv
    power = inv2
    for k, b in enumerate(_BERN, start=1):
        series -= b / (2.0 * k) * power
        power *= inv2
    return np.float64(acc + series)


# ---------------------------------------------------------------------------
# Incomplete gamma
# ---------------------------------------------------------------------------

def _gammainc_lower_series(s: float, x: float) -> float:
    """
    gamma(s, x) = x^s e^{-x} sum_{n>=0} x^n / (s (s+1) ... (s+n))

    Converges quickly for x < s + 1 (the monograph's switch).
    """
    term = 1.0 / s
    total = term
    n = 1
    while True:
        term *= x / (s + n)
        total += term
        if abs(term) <= EPS * abs(total):
            break
        n += 1
        if n > 100000:
            break
    return math.exp(s * math.log(x) - x) * total


def _gammainc_upper_cf(s: float, x: float) -> float:
    """
    Gamma(s, x) = e^{-x} x^s * 1/(x + 1 - s + 1(1-s)/(x + 3 - s + 2(2-s)/(x + 5 - s + ...)))

    Legendre's continued fraction, evaluated with modified Lentz.  Reliable for
    x >= s + 1.
    """
    def a(k, xv):
        # Legendre's CF has numerator -k(k-s) (the sign matters: without it the
        # fraction converges to the wrong value, badly so for larger s).
        return -k * (k - s)

    def b(k, xv):
        if k == 0:
            return xv + 1.0 - s
        return xv + 2.0 * k + 1.0 - s

    denom = float(modified_lentz(a, b, np.float64(x), tol=float(EPS)))
    return math.exp(s * math.log(x) - x) / denom


def gammainc_lower(s: float, x: float) -> np.float64:
    """Lower incomplete gamma gamma(s, x) for s > 0, x >= 0."""
    s = float(s)
    x = float(x)

    if s <= 0.0:
        raise ValueError("gammainc_lower requires s > 0")
    if x < 0.0:
        raise ValueError("gammainc_lower requires x >= 0")
    if x == 0.0:
        return np.float64(0.0)

    if x < s + 1.0:
        return np.float64(_gammainc_lower_series(s, x))

    # Above the switch, compute the upper function and subtract from Gamma(s).
    return np.float64(float(gamma(s)) - float(gammainc_upper(s, x)))


def gammainc_upper(s: float, x: float) -> np.float64:
    """Upper incomplete gamma Gamma(s, x) for s > 0, x >= 0."""
    s = float(s)
    x = float(x)

    if s <= 0.0:
        raise ValueError("gammainc_upper requires s > 0")
    if x < 0.0:
        raise ValueError("gammainc_upper requires x >= 0")
    if x == 0.0:
        return np.float64(float(gamma(s)))

    if x >= s + 1.0:
        return np.float64(_gammainc_upper_cf(s, x))

    return np.float64(float(gamma(s)) - float(gammainc_lower(s, x)))


def gammainc_p(s: float, x: float) -> np.float64:
    """Regularized lower incomplete gamma P(s, x) = gamma(s, x)/Gamma(s)."""
    return np.float64(gammainc_lower(s, x) / gamma(s))


def gammainc_q(s: float, x: float) -> np.float64:
    """Regularized upper incomplete gamma Q(s, x) = Gamma(s, x)/Gamma(s)."""
    return np.float64(gammainc_upper(s, x) / gamma(s))


# ---------------------------------------------------------------------------
# Beta
# ---------------------------------------------------------------------------

def log_beta(a: float, b: float) -> np.float64:
    """log B(a, b) = lnGamma(a) + lnGamma(b) - lnGamma(a+b), evaluated in log-space."""
    a = float(a)
    b = float(b)
    if a <= 0.0 or b <= 0.0:
        raise ValueError("log_beta requires a > 0 and b > 0")
    return np.float64(float(log_gamma(a)) + float(log_gamma(b)) - float(log_gamma(a + b)))


def beta(a: float, b: float) -> np.float64:
    """B(a, b) = Gamma(a)Gamma(b)/Gamma(a+b)."""
    lb = float(log_beta(a, b))
    if lb > math.log(np.finfo(np.float64).max):
        return np.float64(float("inf"))
    return np.float64(math.exp(lb))


def _betacf(a: float, b: float, x: float) -> float:
    """
    Lentz continued fraction for the incomplete beta function:

        I_x(a,b) = x^a (1-x)^b / (a B(a,b)) * 1/(1 + d_1/(1 + d_2/(1 + ...)))

    with d_{2m+1} = -(a+m)(a+b+m) x / ((a+2m)(a+2m+1)),
         d_{2m}   =  m(b-m) x / ((a+2m-1)(a+2m)).
    """
    def a_k(k, xv):
        # Odd indices are d_{2m+1} with m = (k-1)/2 (so d_1 = -(a+b)x/(a+1));
        # even indices are d_{2m} with m = k/2.
        if k % 2 == 1:
            m = (k - 1) // 2
            return -(a + m) * (a + b + m) * xv / ((a + 2.0 * m) * (a + 2.0 * m + 1.0))
        m = k // 2
        return m * (b - m) * xv / ((a + 2.0 * m - 1.0) * (a + 2.0 * m))

    def b_k(k, xv):
        return 1.0

    return float(modified_lentz(a_k, b_k, np.float64(x), tol=float(EPS)))


def betainc(a: float, b: float, x: float) -> np.float64:
    """
    Regularized incomplete beta I_x(a, b), a, b > 0, 0 <= x <= 1.

    Symmetry I_x(a,b) = 1 - I_{1-x}(b,a) is applied across the monograph's
    crossover x = (a+1)/(a+b+2), so the continued fraction always runs on the side
    where it converges fastest.
    """
    a = float(a)
    b = float(b)
    x = float(x)

    if a <= 0.0 or b <= 0.0:
        raise ValueError("betainc requires a > 0 and b > 0")
    if x < 0.0 or x > 1.0:
        raise ValueError("betainc requires 0 <= x <= 1")

    if x == 0.0:
        return np.float64(0.0)
    if x == 1.0:
        return np.float64(1.0)

    if x < (a + 1.0) / (a + b + 2.0):
        # Direct branch.
        front = math.exp(
            a * math.log(x) + b * math.log1p(-x) - float(log_beta(a, b))
        )
        # The Lentz value is the continued-fraction DENOMINATOR
        # 1 + d_1/(1 + d_2/(...)), so it divides the prefactor.
        return np.float64(front / _betacf(a, b, x) / a)

    # Reflected branch: I_x(a,b) = 1 - I_{1-x}(b,a)
    front = math.exp(
        b * math.log1p(-x) + a * math.log(x) - float(log_beta(a, b))
    )
    return np.float64(1.0 - front / _betacf(b, a, 1.0 - x) / b)


def betainc_raw(a: float, b: float, x: float) -> np.float64:
    """Incomplete beta B(x; a, b) = int_0^x t^{a-1}(1-t)^{b-1} dt."""
    return np.float64(betainc(a, b, x) * beta(a, b))
