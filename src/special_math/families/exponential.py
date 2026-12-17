"""
special_math/families/exponential.py
Family 2: Exponential, logarithmic, and trigonometric integrals.

Functions:
- ei(x), e1(x)          Ei(x) (Cauchy principal value) and E1(x) = -Ei(-x)
- li(x), Li(x)          logarithmic integral and its offset form
- si(x), ci(x)          sine and cosine integrals
- fresnel_s(x), fresnel_c(x)   UNNORMALISED Fresnel integrals
                                S(x) = int_0^x sin(t^2) dt, C(x) = int_0^x cos(t^2) dt
                                (note scipy.special.fresnel uses the normalised form
                                 with argument sqrt(2/pi) x and limit 1/2)

Regime strategy (monograph §Family 2 and the truncation regime):
- Ei: convergent series gamma + ln x + sum x^n/(n n!) for 0 < x <= 2; asymptotic
  e^x/x sum n!/x^n truncated near N*(x) = floor(x) beyond that, with a log-space
  guard past the float64 overflow bound ln(DBL_MAX) ~ 709.78.
- Si/Ci: Maclaurin series for small x; auxiliary-function asymptotics
  Si = pi/2 - f cos x - g sin x, Ci = f sin x - g cos x for large x, truncated near
  N*(x) = floor(x/2).
- Fresnel: series for small x; the same auxiliary structure with f ~ 1/(2x),
  g ~ 1/(4x^3) for large x.

Cancellation control.  The convergent series are alternating, and their largest term
grows like e^{x^2} (Fresnel) or e^x (Si/Ci, Ei).  In float64 that destroys the
result well before the asymptotic regime becomes usable, so for the intermediate
band the series are evaluated in Decimal arithmetic and rounded once at the
end.  This keeps a single mathematically-defined series (no fitted coefficients)
while making the cancellation harmless.  Si and Ci pick the working precision from
the argument (the digits lost grow like x/2), falling back to the full 45 digits
near a zero of the result.  The asymptotic branches take over exactly where their
optimal truncation error drops below the float64 resolution.
"""
from __future__ import annotations

import math
from decimal import Decimal, localcontext

import numpy as np

from .._scaling import EPS, EULER_GAMMA, LN_DBL_MAX
from .._types import as_decimal

_HALF_SQRT_PI_2 = np.float64(0.5 * math.sqrt(math.pi / 2.0))   # sqrt(pi/8)
_HALF_PI = np.float64(0.5 * math.pi)

# Maximum number of decimal digits used for the cancellation-limited series bands.
# In practice the worst case is Si/Ci just below the x = 45 switch, which lose ~21
# digits; 45 leaves ~24, more than the 17 a double needs.  The 80-digit context
# gave the same rounded doubles and was about 2x slower.  Si/Ci choose a smaller
# precision for smaller arguments (see _si_ci_prec).
_DEC_PREC = 45

# Regime switch points where the optimally truncated asymptotic series overtakes the
# (decimal-guarded) convergent series.  See module docstring.
# Si/Ci: optimal-truncation error is ~e^{-x}, so x ~ 45 is needed for 1e-15.
# Fresnel: optimal-truncation error is ~e^{-x^2}: measured relative error 1.6e-12 at
# x = 5, 2e-16 at x = 6 and 1.8e-16 at x = 7.  The old switch at x = 18 left a band
# (about x = 13..18) where the series' e^{x^2} largest term (e^{169} ~ 1e73 at x = 13)
# overran the 80-digit working precision and returned values wrong by 1e-10 .. 1e+56.
# The switch is therefore at 7, where the asymptotics are already exact.
_EI_ASYM_MIN = np.float64(50.0)
# Below _E1_CF_MIN the convergent series is both fast and exact; above it the fraction
# is.  The float64 copy of that series is exact to double rounding below _E1_FLOAT_MAX
# and loses a digit per halving of x after it, so the Decimal one covers [0.5, 5).
_E1_CF_MIN = np.float64(5.0)
_E1_FLOAT_MAX = np.float64(0.5)
_OSC_ASYM_MIN = np.float64(45.0)
_FRESNEL_ASYM_MIN = np.float64(7.0)
# The Fresnel series now runs only for x < 7, where the largest term is e^49 ~ 1e21.
# 40 digits with a 1e-30 stopping tolerance leaves ~19 digits there and measures
# bit-identical to mpmath over [0.1, 6.99]; it is about 2x cheaper than 80 digits.
_FRESNEL_DEC_PREC = 40

__all__ = [
    "ei",
    "e1",
    "li",
    "Li",
    "si",
    "ci",
    "fresnel_s",
    "fresnel_c",
    "EULER_GAMMA",
]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _to_float(d: Decimal) -> float:
    return float(d)


_LN10 = math.log(10.0)


def _si_ci_prec(x: float) -> int:
    """Working digits for Si/Ci: measured digit loss is at most ~x/2 (18 at x=44.9)."""
    return min(_DEC_PREC, 22 + int(math.ceil(x / 2.0)))


# ---------------------------------------------------------------------------
# Ei / E1 / li / Li
# ---------------------------------------------------------------------------

def _ei_series(x: float) -> float:
    """Ei(x) = gamma + ln x + sum_{n>=1} x^n/(n n!), in Decimal arithmetic."""
    with localcontext() as ctx:
        ctx.prec = _DEC_PREC
        xd = as_decimal(x)
        term = xd
        total = xd
        n = 1
        eps = Decimal(10) ** (-(_DEC_PREC - 5))
        while True:
            n += 1
            term = term * xd / n
            add = term / n
            total += add
            if abs(add) <= eps * abs(total):
                break
            if n > 100000:
                break
        g = Decimal("0.57721566490153286060651209008240243104215933593992359880576723488486772677766467")
        return _to_float(g + xd.ln() + total)


def _ei_asymptotic(x: float) -> float:
    """Ei(x) ~ e^x/x * sum_{n>=0} n!/x^n, optimally truncated near n ~ x."""
    term = np.float64(1.0)
    total = term
    n = 1
    while True:
        nxt = term * n / np.float64(x)
        if nxt >= term:          # all-positive series: stop at the minimum term
            break
        total += nxt
        term = nxt
        n += 1
        if n > 2000:
            break
    if x > LN_DBL_MAX:
        # e^x itself overflows; the value is not representable in float64.
        return float("inf")
    return float(math.exp(float(x)) * float(total) / float(x))


def ei(x: float) -> np.float64:
    """
    Exponential integral Ei(x) (Cauchy principal value for x > 0).

    x < 0   -> Ei(x) = -E1(-x)
    x = 0   -> -inf
    0 < x <= 2   -> gamma + ln x + sum x^n/(n n!)
    x > 2   -> e^x/x sum n!/x^n truncated near n ~ x (monograph N*(x) = floor(x)),
               with the log-space overflow guard past x = 709.78
    """
    x = np.float64(x)

    if x == 0.0:
        return np.float64(float("-inf"))
    if x < 0.0:
        return np.float64(-e1(-x))

    if x > LN_DBL_MAX:
        return np.float64(float("inf"))

    if x > _EI_ASYM_MIN:
        return np.float64(_ei_asymptotic(x))

    # Convergent series; decimal-guarded for the band where cancellation matters.
    # The series is all-positive for x > 0, so float64 is enough everywhere except
    # near the zero at x ~ 0.3725, where the O(1) terms cancel: there only, recover
    # the relative digits with the Decimal series.  Measured worst relative error of
    # the float path over 0 < x <= 50 (0.1 steps) is 1.5e-15; near the zero the
    # float path reached 1.6e-12 relative (4.7e-17 absolute), which the fallback keeps
    # at the old 0.
    val = _ei_series_float(x)
    if abs(val) < 0.1:
        return np.float64(_ei_series(x))
    return np.float64(val)


def _e1_series(x: float) -> float:
    """E1(x) = -gamma - ln x - sum_{n>=1} (-x)^n/(n n!), Decimal arithmetic."""
    # Over [0.5, 5) the terms reach only ~4e3 times the answer, so 30 digits leave
    # 25 digits after the cancellation: the result rounds to the exact double.  The
    # 80-digit context was 3x slower for no gain (measured worst 0.0 over a 0.025
    # sweep against mpmath at 60 digits, and ~300 us down to ~110 us at x = 3).
    with localcontext() as ctx:
        ctx.prec = 30
        xd = as_decimal(x)
        # sum_{n>=1} (-x)^n/(n n!): the n=1 term is -x, so seed with -x.
        term = -xd
        total = -xd
        n = 1
        eps = Decimal(10) ** -25
        while True:
            n += 1
            term = term * (-xd) / n
            add = term / n
            total += add
            if abs(add) <= eps * abs(total):
                break
            if n > 100000:
                break
        g = Decimal("0.57721566490153286060651209008240243104215933593992359880576723488486772677766467")
        return _to_float(-g - xd.ln() - total)


def _ei_series_float(x: float) -> float:
    """
    The convergent Ei series in float64, for x > 0.

    Every term is positive, so there is no cancellation except close to the zero of
    Ei at x ~ 0.3725; `ei` sends that small band to the Decimal series.
    """
    term = x
    total = x
    n = 1
    while True:
        n += 1
        term = term * x / n
        add = term / n
        total += add
        if abs(add) <= abs(total) * 1e-18 or n > 10000:
            break
    return EULER_GAMMA + math.log(x) + total


def _e1_series_float(x: float) -> float:
    """
    The same convergent series in float64, for x < 0.5.

    Below 0.5 the largest term is O(1) against an answer of O(0.5), so there is no
    cancellation to absorb and 60-digit arithmetic buys nothing: measured worst 2.5e-16
    over (0, 0.5] (0.002-step sweep), which is double rounding, against 280 us for the
    Decimal loop.  At 0.68 it is already 7e-16 and at 1.44 6e-15, hence the edge here.
    """
    term = -x
    total = -x
    n = 1
    while True:
        n += 1
        term = term * (-x) / n
        add = term / n
        total += add
        if abs(add) <= abs(total) * 1e-18 or n > 10000:
            break
    return -EULER_GAMMA - math.log(x) - total


def _e1_contfrac(x: float) -> float:
    """
    E1(x) = e^{-x} / (x + 1 - 1/(x + 3 - 4/(x + 5 - 9/(x + 7 - ...)))), by modified Lentz.

    The convergent series above needs ~15·x terms, and each of them carries eps of its
    own size against an answer that has already lost e^x/x to cancellation: at x = 20
    that is 300 sixty-digit terms and 480 us.  The continued fraction converges in 11
    terms there and measures 1.5e-16; over [5, 50] its worst is 9.8e-16 at x = 6.25
    (0.25-step sweep, mpmath at 50 digits).  It is NOT used below 5, where the series is
    exact and the fraction dips to 4.5e-15 (x = 3.5).
    """
    tiny = 1e-300
    b = x + 1.0
    f = C = b
    D = 0.0
    k = 1
    while True:
        a = -float(k * k)
        b = x + 2.0 * k + 1.0
        D = b + a * D
        if D == 0.0:
            D = tiny
        C = b + a / C
        if C == 0.0:
            C = tiny
        D = 1.0 / D
        delta = C * D
        f *= delta
        k += 1
        if abs(delta - 1.0) < 1e-18 or k > 500:
            break
    return math.exp(-x) / f


def _e1_asymptotic(x: float) -> float:
    """E1(x) ~ e^{-x}/x * sum_{n>=0} (-1)^n n!/x^n, optimally truncated near n ~ x."""
    term = np.float64(1.0)
    total = term
    n = 1
    while True:
        nxt = -term * n / np.float64(x)
        if abs(nxt) >= abs(term):
            break
        total += nxt
        term = nxt
        n += 1
        if n > 2000:
            break
    # NOTE: E1 carries e^{-x} (not e^{-x^2}); at x = 60 that is 8.8e-27, and using
    # the squared exponent would underflow the whole result to zero.
    return float(math.exp(-float(x)) * float(total) / float(x))


def e1(x: float) -> np.float64:
    """
    Exponential integral E1(x) = int_x^inf e^{-t}/t dt for x > 0.

    x <= 0 is a domain error (the integral diverges / is complex).
    """
    x = np.float64(x)

    if x <= 0.0:
        raise ValueError("e1 requires x > 0")

    if x > _EI_ASYM_MIN:
        return np.float64(_e1_asymptotic(x))
    if x >= _E1_CF_MIN:
        return np.float64(_e1_contfrac(float(x)))
    if x <= _E1_FLOAT_MAX:
        return np.float64(_e1_series_float(float(x)))

    return np.float64(_e1_series(x))


def li(x: float) -> np.float64:
    """
    Logarithmic integral li(x) = int_0^x dt/ln t, with li(x) = Ei(ln x).

    Real for x > 0 except the singularity at x = 1 (where Ei's argument is 0).
    For 0 < x < 1 the result is the real Cauchy principal value, i.e. Ei(ln x) with
    ln x < 0, which is -E1(-ln x).
    """
    x = np.float64(x)
    if x <= 0.0:
        raise ValueError("li requires x > 0")
    if x == 1.0:
        return np.float64(float("-inf"))
    return np.float64(ei(math.log(float(x))))


def Li(x: float) -> np.float64:
    """Offset logarithmic integral Li(x) = li(x) - li(2)."""
    return np.float64(li(x) - li(2.0))


# ---------------------------------------------------------------------------
# Sine and cosine integrals
# ---------------------------------------------------------------------------

def _si_series(x: float) -> float:
    """Si(x) = sum_{n>=0} (-1)^n x^{2n+1}/((2n+1)! (2n+1)), Decimal arithmetic."""
    xd = as_decimal(x)
    prec = _si_ci_prec(x)
    while True:
        with localcontext() as ctx:
            ctx.prec = prec
            x2 = xd * xd
            term = xd              # a_0 = x
            total = term
            n = 1
            eps = Decimal(10) ** (-(prec - 5))
            while True:
                # a_n/a_{n-1} = -x^2 (2n-1) / ((2n)(2n+1)(2n+1))
                term = -term * x2 * (2 * n - 1) / ((2 * n) * (2 * n + 1) * (2 * n + 1))
                total += term
                if abs(term) <= eps * abs(total):
                    break
                n += 1
                if n > 100000:
                    break
            val = total
        # Near a zero of Si only x = 0; the scale there is x, so compare with x.
        if prec >= _DEC_PREC or abs(val) >= Decimal("1e-6") * min(Decimal(1), abs(xd)):
            return _to_float(val)
        prec = _DEC_PREC


def _ci_series(x: float) -> float:
    """Ci(x) = gamma + ln x + sum_{n>=1} (-1)^n x^{2n}/((2n)! 2n)."""
    xd = as_decimal(x)
    prec = _si_ci_prec(x)
    g = Decimal("0.57721566490153286060651209008240243104215933593992359880576723488486772677766467")
    while True:
        with localcontext() as ctx:
            ctx.prec = prec
            x2 = xd * xd
            term = -x2 / Decimal(4)     # n = 1 term
            total = term
            n = 1
            eps = Decimal(10) ** (-(prec - 5))
            while True:
                n += 1
                # b_n/b_{n-1} = -x^2 (n-1) / ((2n-1)(2n) n)
                term = term * (-x2) * (n - 1) / ((2 * n - 1) * (2 * n) * n)
                total += term
                if abs(term) <= eps * abs(total):
                    break
                if n > 100000:
                    break
            val = g + xd.ln() + total
        if prec >= _DEC_PREC or abs(val) >= Decimal("1e-4"):
            return _to_float(val)
        prec = _DEC_PREC


def _si_ci_asymptotic(x: float):
    """
    Si(x) = pi/2 - f cos x - g sin x,  Ci(x) = f sin x - g cos x,
    with f = (1/x) sum (-1)^n (2n)!/x^{2n}, g = (1/x^2) sum (-1)^n (2n+1)!/x^{2n},
    truncated near n ~ x/2 (optimal truncation).
    """
    xf = float(x)
    # f series
    f_term = np.float64(1.0)
    f_total = f_term
    n = 1
    while True:
        nxt = -f_term * (2.0 * n) * (2.0 * n - 1.0) / (xf * xf)
        if abs(nxt) >= abs(f_term):
            break
        f_total += nxt
        f_term = nxt
        n += 1
        if n > 2000:
            break
    f = f_total / xf

    # g series
    g_term = np.float64(1.0)
    g_total = g_term
    n = 1
    while True:
        nxt = -g_term * (2.0 * n + 1.0) * (2.0 * n) / (xf * xf)
        if abs(nxt) >= abs(g_term):
            break
        g_total += nxt
        g_term = nxt
        n += 1
        if n > 2000:
            break
    g = g_total / (xf * xf)

    cos_x = math.cos(xf)
    sin_x = math.sin(xf)
    si_v = float(_HALF_PI) - float(f) * cos_x - float(g) * sin_x
    ci_v = float(f) * sin_x - float(g) * cos_x
    return si_v, ci_v


def si(x: float) -> np.float64:
    """Sine integral Si(x) = int_0^x sin t/t dt, Si(0)=0, Si(inf)=pi/2."""
    x = np.float64(x)
    if x == 0.0:
        return np.float64(0.0)
    if x < 0.0:
        return np.float64(-si(-x))
    if x >= _OSC_ASYM_MIN:
        return np.float64(_si_ci_asymptotic(x)[0])
    return np.float64(_si_series(x))


def ci(x: float) -> np.float64:
    """Cosine integral Ci(x) = -int_x^inf cos t/t dt, with a log singularity at 0+."""
    x = np.float64(x)
    if x <= 0.0:
        raise ValueError("ci requires x > 0")
    if x >= _OSC_ASYM_MIN:
        return np.float64(_si_ci_asymptotic(x)[1])
    return np.float64(_ci_series(x))


# ---------------------------------------------------------------------------
# Fresnel integrals (unnormalised)
# ---------------------------------------------------------------------------

def _fresnel_c_series(x: float) -> float:
    """C(x) = sum_{n>=0} (-1)^n x^{4n+1}/((2n)! (4n+1))."""
    with localcontext() as ctx:
        ctx.prec = _FRESNEL_DEC_PREC
        xd = as_decimal(x)
        x2 = xd * xd
        x4 = x2 * x2
        term = xd
        total = term
        n = 1
        eps = Decimal(10) ** (-(_FRESNEL_DEC_PREC - 10))
        while True:
            term = term * (-x4) * (4 * n - 3) / ((2 * n - 1) * (2 * n) * (4 * n + 1))
            total += term
            if abs(term) <= eps * abs(total):
                break
            n += 1
            if n > 100000:
                break
        return _to_float(total)


def _fresnel_s_series(x: float) -> float:
    """S(x) = sum_{n>=0} (-1)^n x^{4n+3}/((2n+1)! (4n+3))."""
    with localcontext() as ctx:
        ctx.prec = _FRESNEL_DEC_PREC
        xd = as_decimal(x)
        x2 = xd * xd
        x4 = x2 * x2
        term = x2 * xd / 3      # n = 0
        total = term
        n = 1
        eps = Decimal(10) ** (-(_FRESNEL_DEC_PREC - 10))
        while True:
            term = term * (-x4) * (4 * n - 1) / ((2 * n) * (2 * n + 1) * (4 * n + 3))
            total += term
            if abs(term) <= eps * abs(total):
                break
            n += 1
            if n > 100000:
                break
        return _to_float(total)


def _fresnel_aux(x: float):
    """
    Auxiliary functions f, g for the unnormalised Fresnel integrals, derived from

        C(x) = sqrt(pi/8) + f sin(x^2) - g cos(x^2)
        S(x) = sqrt(pi/8) - f cos(x^2) - g sin(x^2)

    Requiring C' = cos(x^2) and S' = sin(x^2) gives

        2x f - g' = 1,      f' + 2x g = 0,

    whose power-series solution is a_0 = 1/2, b_n = (2n+1) a_n / 2,
    a_n = -(2n-1) b_{n-2} / 2, i.e.

        f = 1/(2x) - 3/(8x^5) + 105/(32x^9) - ...
        g = 1/(4x^3) - 15/(16x^7) + 945/(64x^11) - ...

    All terms are positive for the leading orders; the series is divergent, so it is
    truncated at its smallest term.
    """
    xf = float(x)

    # Coefficients: a_0 = 1/2, b_n = (2n+1) a_n / 2, a_n = -(2n-1) b_{n-2} / 2.
    a = [0.5]
    b = [0.25]

    f = 0.0
    g = 0.0
    prev_tf = float("inf")
    prev_tg = float("inf")

    # Powers are advanced multiplicatively: xf ** (2n+3) overflows for large x.
    invx2 = 1.0 / (xf * xf)
    p1 = 1.0 / xf           # x^{-(2n+1)} at n = 0
    p3 = p1 * invx2         # x^{-(2n+3)} at n = 0

    # The minimal term sits near n ~ x^2/2, so the cap must exceed that for x ~ 50.
    for n in range(0, 4000):
        if n > 0 and len(a) <= n:
            # a_n = -(2n-1) b_{n-2}/2, with b_{-1} = b_{-2} = 0 (n = 1 gives a_1 = 0).
            an = 0.0 if n < 2 else -(2 * n - 1) * b[n - 2] / 2.0
            a.append(an)
            b.append((2 * n + 1) * an / 2.0)

        if not math.isfinite(a[n]) or not math.isfinite(b[n]):
            break                     # coefficient overflow: stop before inf * 0 = nan

        tf = a[n] * p1
        tg = b[n] * p3
        if abs(tf) > prev_tf or abs(tg) > prev_tg:
            break                     # optimal truncation: terms no longer shrink
        # Terms already below the resolution of the running sum: stop here, well
        # before the factorial coefficients overflow (n ~ 150 at x = 20).
        if n > 4 and tf != 0.0 and tg != 0.0 \
                and abs(tf) <= EPS * abs(f) and abs(tg) <= EPS * abs(g):
            break
        f += tf
        g += tg
        # Only nonzero terms may update the "previous magnitude": the odd
        # coefficients vanish (a_1 = b_1 = 0), and comparing the next term against a
        # zero would falsely look like growth and truncate the series immediately.
        if tf != 0.0:
            prev_tf = abs(tf)
        if tg != 0.0:
            prev_tg = abs(tg)
        p1 *= invx2
        p3 *= invx2
        if prev_tf == 0.0 and prev_tg == 0.0:
            break

    return f, g


def fresnel_s(x: float) -> np.float64:
    """Unnormalised Fresnel sine integral S(x) = int_0^x sin(t^2) dt."""
    x = np.float64(x)
    if x == 0.0:
        return np.float64(0.0)
    if x < 0.0:
        return np.float64(-fresnel_s(-x))
    if x >= _FRESNEL_ASYM_MIN:
        f, g = _fresnel_aux(x)
        xf = float(x)
        return np.float64(float(_HALF_SQRT_PI_2) - f * math.cos(xf * xf) - g * math.sin(xf * xf))
    return np.float64(_fresnel_s_series(x))


def fresnel_c(x: float) -> np.float64:
    """Unnormalised Fresnel cosine integral C(x) = int_0^x cos(t^2) dt."""
    x = np.float64(x)
    if x == 0.0:
        return np.float64(0.0)
    if x < 0.0:
        return np.float64(-fresnel_c(-x))
    if x >= _FRESNEL_ASYM_MIN:
        f, g = _fresnel_aux(x)
        xf = float(x)
        return np.float64(float(_HALF_SQRT_PI_2) + f * math.sin(xf * xf) - g * math.cos(xf * xf))
    return np.float64(_fresnel_c_series(x))
