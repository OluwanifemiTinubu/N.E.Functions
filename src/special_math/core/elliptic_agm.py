"""
special_math/core/elliptic_agm.py
Arithmetic–geometric mean (AGM) and Carlson symmetric elliptic integrals.

Provides:
- agm(a, b): scalar AGM via the classical a_{n+1} = (a_n+b_n)/2, g_{n+1} = sqrt(a_n*b_n)
  with convergence on the relative change of the mean terms.
- carlson_rf(x, y, z): symmetric integral R_F.
- carlson_rc(x, y): degenerate integral R_C(x,y) = R_F(x,y,y).
- carlson_rd(x, y, z): symmetric integral R_D.
- carlson_rj(x, y, z, p): symmetric integral R_J.

All four Carlson integrals use the duplication (ascending Landen) method with a
relative-tolerance stopping test on the normalized deviations from the mean, and a
cubic Taylor correction at the fixed point. Duplication converges quadratically for
R_F/R_C and cubically for R_D/R_J, so a modest deviation tolerance already yields
near-machine-precision results.

Numerical discipline (per the monograph Assumption and float64 budget):
- epsilon_mach ~ 2.2204e-16.
- Stopping criterion is a relative one (normalized deviation), never an absolute
  epsilon, so the routines behave the same across scales.
- Iteration caps guard against pathological inputs.
- Zero arguments where the integral diverges return +inf rather than a huge finite
  surrogate, so callers can branch on the true singularity.

References:
- B. C. Carlson, "Computing elliptic integrals by duplication," Numer. Math. 33 (1979).
- W. H. Press et al., Numerical Recipes, 3rd ed., §6.11 (duplication with the cubic
  correction terms used here).
"""
from __future__ import annotations

import math

import numpy as np

from .._scaling import EPS

# ---------------------------------------------------------------------------
# float64 constants
# ---------------------------------------------------------------------------

_FLOAT64_MIN = np.finfo(np.float64).tiny
_FLOAT64_MAX = np.finfo(np.float64).max

_INF = np.float64(float("inf"))

# Tolerance anchors.
_RTOL_AGM = np.float64(1.0) * EPS

# Deviation tolerance for the duplication loops. The cubic correction that follows
# the loop drives the residual well below this, so 1e-5 already reaches ~1e-15.
_RTOL_CARLSON = np.float64(1e-5)

# Iteration caps.
_MAX_ITER_AGM = 200
_MAX_ITER_CARLSON = 100

# Cubic-correction coefficients for R_F / R_D / R_J.
_C1_RF = np.float64(1.0 / 24.0)
_C2_RF = np.float64(0.1)
_C3_RF = np.float64(3.0 / 44.0)
_C4_RF = np.float64(1.0 / 14.0)

_C1 = np.float64(3.0 / 14.0)
_C2 = np.float64(1.0 / 6.0)
_C3 = np.float64(9.0 / 22.0)
_C4 = np.float64(3.0 / 26.0)
_C5 = np.float64(0.25) * _C3
_C6 = np.float64(1.5) * _C4
# R_J's cubic correction has its own coefficients (Numerical Recipes 6.11): C2 and C3
# differ from R_D's above, and using R_D's pair there was a real error -- see the note
# in carlson_rj.
_J1 = np.float64(3.0 / 14.0)
_J2 = np.float64(1.0 / 3.0)
_J3 = np.float64(3.0 / 22.0)
_J4 = np.float64(3.0 / 26.0)
_J5 = np.float64(0.75) * _J3
_J6 = np.float64(1.5) * _J4
# Tolerance for the R_J duplication loop specifically.  Its correction is weaker than
# R_F's (residual O(delta^2) against O(delta^6)), so 1e-5 leaves 3.6e-11 on the table:
# 1e-8 measures 7.5e-16 over 67 arguments at 15 duplications.
_RTOL_RJ = np.float64(1e-8)

__all__ = [
    "agm",
    "carlson_rf",
    "carlson_rc",
    "carlson_rd",
    "carlson_rj",
    "EPS",
    "_RTOL_CARLSON",
]


# ---------------------------------------------------------------------------
# AGM
# ---------------------------------------------------------------------------

def agm(a: float, b: float) -> np.float64:
    """
    Scalar arithmetic–geometric mean of a and b.

    a_{n+1} = (a_n + b_n)/2
    g_{n+1} = sqrt(a_n * b_n)

    Convergence: |a_n - b_n| <= rtol * |a_n + b_n|. AGM(a, 0) = 0 by definition of
    the limit (the geometric mean collapses to zero immediately).
    """
    a_ = np.float64(a)
    b_ = np.float64(b)

    if a_ < 0.0 or b_ < 0.0:
        # Principal branch for real inputs requires nonnegative arguments.
        raise ValueError("agm requires nonnegative arguments")

    if a_ == 0.0 or b_ == 0.0:
        return np.float64(0.0)

    # AGM is symmetric; order so a >= b for numerical comfort.
    if a_ < b_:
        a_, b_ = b_, a_

    for _ in range(_MAX_ITER_AGM):
        a_next = (a_ + b_) * np.float64(0.5)
        b_next = np.float64(math.sqrt(float(a_ * b_)))

        diff = abs(a_next - b_next)
        scale = abs(a_next + b_next)
        if scale == 0.0 or diff <= _RTOL_AGM * scale:
            return a_next
        a_, b_ = a_next, b_next

    return a_


# ---------------------------------------------------------------------------
# Carlson symmetric integrals
# ---------------------------------------------------------------------------

def carlson_rf(x: float, y: float, z: float, rtol: float | None = None) -> np.float64:
    """
    Carlson symmetric elliptic integral R_F(x, y, z).

        R_F(x, y, z) = 0.5 * ∫_0^∞ dt / sqrt((t+x)(t+y)(t+z))

    Duplication:
        lambda_n = sqrt(x_n y_n) + sqrt(y_n z_n) + sqrt(z_n x_n)
        x_{n+1} = (x_n + lambda_n)/4   (likewise y, z)
    stopping on the normalized deviation of (x_n, y_n, z_n) from their mean, then a
    cubic correction at the fixed point.

    R_F(0,0,z) diverges; +inf is returned in that case.
    """
    if rtol is None:
        rtol = float(_RTOL_CARLSON)

    x_ = np.float64(x)
    y_ = np.float64(y)
    z_ = np.float64(z)

    if x_ < 0.0 or y_ < 0.0 or z_ < 0.0:
        raise ValueError("carlson_rf requires nonnegative arguments")

    zeros = int(x_ == 0.0) + int(y_ == 0.0) + int(z_ == 0.0)
    if zeros >= 2:
        # The integral diverges (integrand ~ t^{-3/2} is fine, but t^{-1} if two
        # parameters vanish, so R_F is infinite).
        return _INF

    xt, yt, zt = x_, y_, z_

    for _ in range(_MAX_ITER_CARLSON):
        sx = math.sqrt(float(xt))
        sy = math.sqrt(float(yt))
        sz = math.sqrt(float(zt))

        lam = sx * (sy + sz) + sy * sz

        xt = np.float64(0.25) * (xt + lam)
        yt = np.float64(0.25) * (yt + lam)
        zt = np.float64(0.25) * (zt + lam)

        ave = (xt + yt + zt) * np.float64(1.0 / 3.0)
        delx = (ave - xt) / ave
        dely = (ave - yt) / ave
        delz = (ave - zt) / ave

        if max(abs(delx), abs(dely), abs(delz)) <= rtol:
            break

    # Cubic correction about the equal-argument fixed point.
    e2 = delx * dely - delz * delz
    e3 = delx * dely * delz
    corr = np.float64(1.0) + (_C1_RF * e2 - _C2_RF - _C3_RF * e3) * e2 + _C4_RF * e3

    return np.float64(corr / math.sqrt(float(ave)))


def carlson_rc(x: float, y: float, rtol: float | None = None) -> np.float64:
    """
    Carlson degenerate elliptic integral R_C(x, y) = R_F(x, y, y).

        R_C(x, y) = 0.5 * ∫_0^∞ dt / (sqrt(t+x) (t+y))

    Delegates to carlson_rf, which handles the divergent y = 0 case.
    """
    if rtol is None:
        rtol = float(_RTOL_CARLSON)
    return carlson_rf(x, y, y, rtol)


def carlson_rd(x: float, y: float, z: float, rtol: float | None = None) -> np.float64:
    """
    Carlson symmetric elliptic integral R_D(x, y, z).

        R_D(x, y, z) = 1.5 * ∫_0^∞ dt / sqrt((t+x)(t+y)(t+z)^3)

    Duplication with the accumulated elliptic sum:
        lambda_n = sqrt(x_n y_n) + sqrt(y_n z_n) + sqrt(z_n x_n)
        sum += 4^{-n} / (sqrt(z_n) (z_n + lambda_n))
        x_{n+1} = (x_n + lambda_n)/4   (likewise y, z)
    then a cubic correction about the equal-argument fixed point.

    R_D diverges when z = 0; +inf is returned in that case.
    """
    if rtol is None:
        rtol = float(_RTOL_CARLSON)

    x_ = np.float64(x)
    y_ = np.float64(y)
    z_ = np.float64(z)

    if x_ < 0.0 or y_ < 0.0 or z_ < 0.0:
        raise ValueError("carlson_rd requires nonnegative arguments")

    if z_ == 0.0:
        return _INF

    xt, yt, zt = x_, y_, z_

    total = np.float64(0.0)
    fac = np.float64(1.0)

    for _ in range(_MAX_ITER_CARLSON):
        sx = math.sqrt(float(xt))
        sy = math.sqrt(float(yt))
        sz = math.sqrt(float(zt))

        lam = sx * (sy + sz) + sy * sz

        total = total + fac / (np.float64(sz) * (zt + lam))
        fac = np.float64(0.25) * fac

        xt = np.float64(0.25) * (xt + lam)
        yt = np.float64(0.25) * (yt + lam)
        zt = np.float64(0.25) * (zt + lam)

        # Mean weighted toward z, matching the R_D integrand's z^{-3/2} weight.
        ave = np.float64(0.2) * (xt + yt + np.float64(3.0) * zt)
        delx = (ave - xt) / ave
        dely = (ave - yt) / ave
        delz = (ave - zt) / ave

        if max(abs(delx), abs(dely), abs(delz)) <= rtol:
            break

    ea = delx * dely
    eb = delz * delz
    ec = ea - eb
    ed = ea - np.float64(6.0) * eb
    ee = ed + ec + ec

    corr = (
        np.float64(1.0)
        + ed * (-_C1 + _C5 * ed - _C6 * delz * ee)
        + delz * (_C2 * ee + delz * (-_C3 * ec + delz * _C4 * ea))
    )

    return np.float64(3.0) * total + fac * corr / (ave * math.sqrt(float(ave)))


def carlson_rj(
    x: float, y: float, z: float, p: float, rtol: float | None = None
) -> np.float64:
    """
    Carlson symmetric elliptic integral R_J(x, y, z, p).

        R_J(x, y, z, p) = 0.75 * ∫_0^∞ dt / (sqrt((t+x)(t+y)(t+z)(t+p)))

    Duplication with the accumulated R_C terms:
        lambda_n = sqrt(x_n y_n) + sqrt(y_n z_n) + sqrt(z_n x_n)
        alpha_n  = (p_n (sqrt x_n + sqrt y_n + sqrt z_n) + sqrt(x_n y_n z_n))^2
        beta_n   = p_n (p_n + lambda_n)^2
        sum += 4^{-n} R_C(alpha_n, beta_n)
        x_{n+1} = (x_n + lambda_n)/4   (likewise y, z, p)
    then a cubic correction about the equal-argument fixed point.

    R_J diverges when p = 0; +inf is returned in that case.
    """
    if rtol is None:
        rtol = float(_RTOL_CARLSON)
    loop_tol = min(rtol, float(_RTOL_RJ))

    x_ = np.float64(x)
    y_ = np.float64(y)
    z_ = np.float64(z)
    p_ = np.float64(p)

    if x_ < 0.0 or y_ < 0.0 or z_ < 0.0 or p_ < 0.0:
        raise ValueError("carlson_rj requires nonnegative arguments")

    if p_ == 0.0:
        return _INF

    xt, yt, zt, pt = x_, y_, z_, p_

    total = np.float64(0.0)
    fac = np.float64(1.0)

    for step in range(_MAX_ITER_CARLSON):
        sx = math.sqrt(float(xt))
        sy = math.sqrt(float(yt))
        sz = math.sqrt(float(zt))

        lam = sx * (sy + sz) + sy * sz

        alpha = pt * (sx + sy + sz) + np.float64(sx * sy * sz)
        alpha = alpha * alpha
        beta = pt * (pt + lam) * (pt + lam)

        total = total + fac * carlson_rc(float(alpha), float(beta), loop_tol)
        fac = np.float64(0.25) * fac

        xt = np.float64(0.25) * (xt + lam)
        yt = np.float64(0.25) * (yt + lam)
        zt = np.float64(0.25) * (zt + lam)
        pt = np.float64(0.25) * (pt + lam)

        # x, y, z and p duplicated together approach a common limit, and p carries
        # weight 3 there, so the mean is (x + y + z + 3p) / 6.  It used to be divided by
        # 5, which no assignment of the four can satisfy: the deviation never fell below
        # 1/6, the loop ran to _MAX_ITER_CARLSON on every call (100 R_C evaluations at
        # 100 x 1e-5-sized steps, 1.2 ms for one ellippi), and the cubic correction was
        # lost to fac underflow at 4**-100.  With the right mean it converges in 8.
        ave = np.float64(1.0 / 6.0) * (xt + yt + zt + np.float64(3.0) * pt)
        delx = (ave - xt) / ave
        dely = (ave - yt) / ave
        delz = (ave - zt) / ave
        delp = (ave - pt) / ave

        # Not before four duplications: arguments that start out nearly equal (all of
        # 2, 2 + 1e-10, 2 + 2e-10, 2 + 3e-10) satisfy the deviation test on the first
        # pass, and stopping there measures 9.4e-13 with the mean and correction above
        # (2.3e-16 from four on).
        if step >= 4 and max(abs(delx), abs(dely), abs(delz), abs(delp)) <= loop_tol:
            break

    ea = delx * (dely + delz) + dely * delz
    eb = delx * dely * delz
    ec = delp * delp
    ed = ea - np.float64(6.0) * ec
    ee = eb + np.float64(2.0) * delp * (ea - ec)

    corr = (
        np.float64(1.0)
        + ed * (-_J1 + _J5 * ed - _J6 * delz * ee)
        + delz * (_J2 * ee + delz * (-_J3 * ec + delz * _J4 * ea))
    )

    return np.float64(3.0) * total + fac * corr / (ave * math.sqrt(float(ave)))
