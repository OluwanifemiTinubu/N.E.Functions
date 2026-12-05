"""
special_math/families/gaussian.py
Family 1: Gaussian and probability integrals.

Functions:
- erf(x), erfc(x), norm_cdf(z)
- dawson(x)            Dawson's integral F(x), F' + 2xF = 1
- owens_t(h, a)        Owen's T

Monograph regime partitioning for erf/erfc:
  |x| < 4.0            Maclaurin series (alternating, decreasing)
  4.0 <= x < 26.0      erfc(x) directly via the Laplace continued fraction
                       (modified Lentz), avoiding the 1 - erfc cancellation
  x >= 26.0            e^{-676} ~ 3.7e-294: erfc underflows, erf saturates to 1

Deviation from the monograph's 4.0 edge, with the measured reason: the alternating
Maclaurin series for erf loses accuracy well before x = 4.  At x = 4 the largest
retained term is ~1.15e5 while the result is O(1), so the cancellation floor is
~1.15e5 * eps_mach = 2.6e-11 relative -- two to three orders of magnitude outside
the 10-50 eps budget.  The numerical partition is therefore placed at |x| = 2.0
(largest term ~3.2, cancellation floor ~7e-16) and the continued fraction covers
[2, 26).  The documented 4.0 boundary remains an audit checkpoint: both branches are
accurate there, so continuity across it holds to float64 precision, and the audit
test exercises x = 4.0 and its neighbours on both sides.
"""
from __future__ import annotations

import functools
import math

import numpy as np

from ..core.fractions import modified_lentz

_SQRT_PI = np.float64(math.sqrt(math.pi))

# Documented regime thresholds (monograph).
ERF_SERIES_MAX = np.float64(4.0)
ERFC_CF_MIN = np.float64(4.0)
ERFC_UNDERFLOW = np.float64(26.0)

# Numerical partitions actually used (see module docstring).
_SERIES_MAX = np.float64(2.0)
_DAWSON_ASYM_MIN = np.float64(8.0)
# exp(-x^2) underflows to zero once x^2 > 745.13, i.e. x > 27.30.
_ERFC_EXP_UNDERFLOW = np.float64(math.sqrt(745.2))
# Above this the optimally truncated asymptotic series beats the continued fraction:
# its relative error is ~e^{-x^2}, already 5e-22 at x = 7.
_ERFC_ASYM_MIN = np.float64(7.0)

_EPS = np.finfo(np.float64).eps


@functools.lru_cache(maxsize=4)
def _gl_nodes(npts: int):
    """Gauss-Legendre nodes/weights on [-1, 1] (cached; leggauss is the slow part)."""
    x, w = np.polynomial.legendre.leggauss(npts)
    return x, w

__all__ = [
    "erf",
    "erfc",
    "norm_cdf",
    "dawson",
    "owens_t",
    "ERF_SERIES_MAX",
    "ERFC_CF_MIN",
    "ERFC_UNDERFLOW",
]


# ---------------------------------------------------------------------------
# erf / erfc / normal CDF
# ---------------------------------------------------------------------------

def _exp_neg_x2(x: np.float64) -> float:
    """
    Accurate exp(-x^2) for large |x|.

    Squaring in float64 introduces a relative error of ~2 eps in x^2, i.e. an
    absolute error of ~2 eps * x^2 in the exponent.  At x = 26 that is ~1.5e-13 and
    `exp` amplifies it one-for-one into the relative error of the result, which alone
    would blow the 10-50 eps budget.  Recovering the exact rounding error of the
    square with fma and folding it back in restores full precision.
    """
    xf = float(x)
    p = xf * xf
    if hasattr(math, "fma"):
        err = math.fma(xf, xf, -p)     # exact: p + err == x^2
    else:                             # pragma: no cover - Python < 3.13
        err = 0.0
    return math.exp(-p) * (1.0 - err)


def _erf_maclaurin(x: np.float64) -> np.float64:
    """
    erf(x) = (2/sqrt(pi)) sum_{n>=0} (-1)^n x^{2n+1} / (n! (2n+1))

    Term ratio a_n/a_{n-1} = -x^2 (2n-1)/(n (2n+1)).  Used only for |x| <= 2, where
    the largest term is O(1) so the alternating cancellation is harmless.
    """
    x2 = x * x
    term = x
    total = term
    n = 1
    while True:
        term = -term * x2 * (2.0 * n - 1.0) / (n * (2.0 * n + 1.0))
        total += term
        if abs(term) <= _EPS * abs(total):
            break
        n += 1
        if n > 200:
            break
    return np.float64(total * 2.0 / _SQRT_PI)


def _erfc_cf(x: np.float64) -> np.float64:
    """
    erfc(x) = e^{-x^2}/sqrt(pi) * 1/(x + (1/2)/(x + (2/2)/(x + (3/2)/(x + ...))))

    Laplace's continued fraction.  The CF itself evaluates the denominator
    x + a_1/(x + a_2/(...)), with x ~ 1/erfc, so the reciprocal is required.
    """
    def a(k, xv):
        return 0.5 * k

    def b(k, xv):
        return xv

    denom = float(modified_lentz(a, b, np.float64(x), tol=float(_EPS)))
    return np.float64(_exp_neg_x2(x) / _SQRT_PI / denom)


def _erfc_asymptotic(x: np.float64) -> np.float64:
    """
    erfc(x) ~ e^{-x^2}/(x sqrt(pi)) * sum_{n>=0} (-1)^n (2n-1)!! / (2x^2)^n

    Divergent asymptotic expansion truncated at the smallest term.  The truncation
    error relative to the leading factor is ~e^{-x^2}, so above x ~ 7 this is far
    more accurate than the continued fraction (which accumulates ~n*eps across its
    levels).
    """
    x2 = x * x
    term = np.float64(1.0)
    total = term
    n = 1
    while True:
        nxt = -term * (2.0 * n - 1.0) / (2.0 * x2)
        if abs(nxt) >= abs(term):
            break
        total += nxt
        # The smallest term is reached at n ~ x^2, far beyond the cap for large x
        # (at x = 20 that is n ~ 200), so without this the loop always ran its 300
        # iterations even after the terms had stopped contributing.
        if abs(nxt) <= _EPS * abs(total):
            break
        term = nxt
        n += 1
        if n > 300:
            break
    return np.float64(
        _exp_neg_x2(x) * float(total) / (float(x) * float(_SQRT_PI))
    )


def erf(x: float) -> np.float64:
    """Error function erf(x)."""
    x = np.float64(x)

    if x == 0.0:
        return np.float64(0.0)

    ax = abs(x)
    sign = 1.0 if x > 0.0 else -1.0

    if ax >= ERFC_UNDERFLOW:
        return np.float64(sign)

    if ax < _SERIES_MAX:
        return _erf_maclaurin(x)

    # 1 - erfc: erfc <= 4.7e-3 in this band, so no catastrophic cancellation.
    mag = np.float64(1.0) - _erfc_cf(ax)
    return np.float64(mag if sign > 0 else -mag)


def erfc(x: float) -> np.float64:
    """
    Complementary error function erfc(x) = 1 - erf(x).

    Note: erfc does NOT saturate at the monograph's x = 26 threshold.  At x = 26 the
    value e^{-676}/sqrt(pi)... is ~5.66e-296, which is still a perfectly representable
    normal float64 (min normal ~2.2e-308); only e^{-x^2} itself reaches the
    monograph's quoted 3.7e-294.  erfc reaches zero only once exp(-x^2) underflows,
    at x = sqrt(745.13) ~ 27.3, so the continued fraction is continued to there.
    """
    x = np.float64(x)

    if x >= _ERFC_EXP_UNDERFLOW:
        return np.float64(0.0)

    if x < 0.0:
        return np.float64(2.0) - erfc(-x)

    if x < _SERIES_MAX:
        return np.float64(1.0) - _erf_maclaurin(x)

    if x >= _ERFC_ASYM_MIN:
        return _erfc_asymptotic(x)

    return _erfc_cf(x)


def norm_cdf(z: float) -> np.float64:
    """Standard normal CDF: Phi(z) = erfc(-z/sqrt(2))/2."""
    return np.float64(0.5 * erfc(-np.float64(z) / np.float64(math.sqrt(2.0))))


# ---------------------------------------------------------------------------
# Dawson's integral
# ---------------------------------------------------------------------------

def _dawson_series(x: np.float64) -> np.float64:
    """
    F(x) = e^{-x^2} * S(x) with S(x) = sum_{n>=0} x^{2n+1}/(n! (2n+1)).

    Every term of S is positive, so there is no cancellation; only the final
    multiplication by e^{-x^2} is applied, and the relative accuracy carries over.
    Term ratio: x^2 (2n-1)/(n (2n+1)).  S(x) ~ e^{x^2}/(2x), so x is capped well
    below the float64 overflow point (x^2 < 709) by _DAWSON_ASYM_MIN.
    """
    x2 = x * x
    term = x
    total = term
    n = 1
    while True:
        term = term * x2 * (2.0 * n - 1.0) / (n * (2.0 * n + 1.0))
        total += term
        if term <= _EPS * total:
            break
        n += 1
        if n > 2000:
            break
    return np.float64(_exp_neg_x2(x) * float(total))


def _dawson_asymptotic(x: np.float64) -> np.float64:
    """
    F(x) ~ sum_{n>=0} (2n-1)!! / (2^{n+1} x^{2n+1}) ~ 1/(2x), all terms POSITIVE.

    (Integration by parts gives 1/(2x) + 1/(4x^3) + 3/(8x^5) + ..., matching the
    monograph's sign-free statement; an alternating sign here would approach 1/(2x)
    from the wrong side and lose ~1% at x = 10.)  The series is divergent, so it is
    truncated at the smallest retained term, per the optimal-truncation rule.
    """
    x2 = x * x
    term = np.float64(1.0) / (2.0 * x)   # n = 0
    total = term
    n = 1
    while True:
        nxt = term * (2.0 * n - 1.0) / (2.0 * x2)
        if abs(nxt) >= abs(term):
            break                        # optimal truncation reached
        total += nxt
        # Turnaround sits at n ~ 2x^2 (n ~ 1250 at x = 25), well past the cap, so the
        # loop used to run all 500 iterations for nothing; stop once a term is below
        # float64 resolution instead.
        if abs(nxt) <= _EPS * abs(total):
            break
        term = nxt
        n += 1
        if n > 500:
            break
    return np.float64(total)


def dawson(x: float) -> np.float64:
    """
    Dawson's integral F(x) = e^{-x^2} int_0^x e^{t^2} dt, with F' + 2xF = 1.

    Regimes: convergent positive-term series for |x| < 8, optimally truncated
    asymptotic expansion for |x| >= 8 (where the minimal term already falls below
    float64 resolution).
    """
    x = np.float64(x)

    if x == 0.0:
        return np.float64(0.0)

    ax = abs(x)
    if ax < _DAWSON_ASYM_MIN:
        val = _dawson_series(ax)
    else:
        val = _dawson_asymptotic(ax)

    return np.float64(val if x > 0.0 else -val)


# ---------------------------------------------------------------------------
# Owen's T
# ---------------------------------------------------------------------------

def _owens_t_series(h: np.float64, a: np.float64) -> np.float64:
    """
    T(h, a) = (e^{-h^2/2}/(2 pi)) sum_{m>=0} (-1)^m a^{2m+1}/(2m+1) * E_m(h^2/2)

    with E_m(u) = sum_{n=0}^{m} u^n/n!.  Terms decay like a^{2m+1}, so this is
    efficient only for modest |a| (used for |a| <= 0.5).
    """
    u = h * h * 0.5
    # e^{-u} < 1e-324 here, so the result underflows to zero; returning early also avoids
    # the intermediate E_m(u) polynomial overflowing to inf (0 * inf = nan).
    if u > 745.0:
        return np.float64(0.0)
    em = 1.0          # E_0(u)
    term_u = 1.0      # u^m/m!
    a_pow = a         # a^{2m+1}
    a2 = a * a
    total = 0.0
    m = 0
    while True:
        contrib = a_pow / (2.0 * m + 1.0) * em
        if m % 2 == 1:
            contrib = -contrib
        total += contrib
        if abs(contrib) <= _EPS * max(abs(total), 1e-300):
            break
        m += 1
        term_u = term_u * u / m
        em += term_u
        a_pow *= a2
        if m > 1000:
            break
    return np.float64(math.exp(-float(u)) * total / (2.0 * math.pi))


def _owens_t_quad(h: np.float64, a: np.float64) -> np.float64:
    """
    Direct evaluation of (1/2pi) int_0^|a| e^{-h^2(1+t^2)/2}/(1+t^2) dt.

    Used for the band 0.5 < |a| < 1, where the alternating series converges too
    slowly (its terms decay only like 1/(2m+1) at |a| = 1) yet |a| is still below
    the reflection threshold.  The integrand is positive, so there is no cancellation;
    quadrature is limited only by how many panels the peak needs.
    """
    return _owens_t_quad_direct(float(h), abs(float(a)))


def _owens_t_quad_direct(h: float, a: float) -> np.float64:
    """
    (1/2pi) int_0^a e^{-h^2(1+t^2)/2}/(1+t^2) dt by Gauss-Legendre panels.

    Substituting t = tan(theta) turns the integral into int_0^{arctan a} of
    e^{-(h^2/2) sec^2(theta)}, since dt = sec^2 theta dtheta and 1 + t^2 = sec^2 theta.
    That integrand is bounded by e^{-h^2/2} and, for large h, is a Gaussian spike of
    width ~1/h at theta = 0, so the panel count scales with h*arctan(a) (about 2 nodes
    per spike width).  For h <= ~20 a single 24-point panel covers [0, arctan a] to
    float64: this replaced a recursive adaptive Simpson that cost ~5.5 ms per call.
    """
    aa = float(a)
    hh = float(h)
    L = math.atan(aa)
    panels = max(1, min(400, int(math.ceil(hh * L / 2.0))))

    nodes, weights = _gl_nodes(24)
    hstep = L / panels
    mids = (np.arange(panels) + 0.5) * hstep
    thetas = mids[:, None] + (0.5 * hstep) * nodes[None, :]
    # sec^2(theta) = 1 + tan^2(theta); exp() of a large negative is 0, not an error.
    integrand = np.exp(-0.5 * hh * hh * (1.0 + np.tan(thetas) ** 2))
    val = 0.5 * hstep * float(np.dot(integrand, weights).sum())
    return np.float64(val / (2.0 * math.pi))


def owens_t(h: float, a: float) -> np.float64:
    """
    Owen's T:  T(h, a) = (1/2pi) int_0^a exp(-h^2 (1+t^2)/2)/(1+t^2) dt

    Regimes:
      |a| = 0            -> 0
      |a| = 1            -> Phi(h)(1 - Phi(h))/2   (exact)
      |a| <= 0.5         -> rapidly convergent alternating series
      0.5 < |a| < 1      -> adaptive Simpson quadrature (series too slow)
      |a| > 1            -> reflection identity, reducing to |1/a| < 1:

          T(h, a) = Phi(h)/2 + Phi(ah)/2 - Phi(h)Phi(ah) - T(ah, 1/a)
    """
    h = np.float64(h)
    a = np.float64(a)

    if a == 0.0:
        return np.float64(0.0)

    # Odd in a: T(h, -a) = -T(h, a).
    if a < 0.0:
        return np.float64(-owens_t(h, -a))

    ah = abs(float(a))

    if ah == 1.0:
        phi_h = norm_cdf(h)
        return np.float64(0.5 * phi_h * (1.0 - phi_h))

    if ah > 1.0:
        # For large h the reflection identity is useless: Phi(h) and Phi(a h) are both
        # 1 to within 1e-24, so 0.5(Phi_h + Phi_ah) - Phi_h Phi_ah cancels to nothing
        # and T comes out ~0 regardless of the true value (~e^{-h^2/2}).  Above h = 6
        # integrate the definition directly instead; the integrand falls below 1e-30
        # by t = 12/h, so the truncated range bounds the panel count at ~6.
        if h > 6.0 and a > 0.0:
            return _owens_t_quad_direct(h, min(float(a), 12.0 / h))
        phi_h = norm_cdf(h)
        phi_ah = norm_cdf(a * h)
        return np.float64(
            0.5 * phi_h + 0.5 * phi_ah - phi_h * phi_ah - owens_t(a * h, 1.0 / a)
        )

    if ah <= 0.5:
        return _owens_t_series(h, a)

    return _owens_t_quad(h, a)
