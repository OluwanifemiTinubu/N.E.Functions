"""
special_math/families/bessel.py
Family 5: Bessel, modified Bessel, Airy, and Struve functions.

    bessel_j0, bessel_j1, bessel_jn      J_nu(x)   (integer order)
    bessel_y0, bessel_y1, bessel_yn      Y_nu(x)
    bessel_i0, bessel_i1, bessel_in      I_nu(x)   (scaled variants: *e)
    bessel_k0, bessel_k1, bessel_kn      K_nu(x)   (scaled variants: *e)
    airy_ai, airy_bi                     Ai(x), Bi(x)
    struve_h0, struve_h1, struve_hv      H_nu(x)

Regime partitioning
-------------------
J, Y (oscillatory)
    x <= 18        Frobenius/Maclaurin series.  J0 = sum (-1)^k (x/2)^{2k}/(k!)^2.
    x >  18        Hankel asymptotics with optimal truncation (minimum-term rule),
                   sqrt(2/(pi x)) [ P cos(w) - Q sin(w) ] and the sin/cos partner.
    n >= 2, small x Miller backward recurrence down to J0, J1, normalized with
                   J0 + 2 sum_k J_{2k} = 1 exactly as the monograph prescribes.
    Y_n (n >= 2)   upward recurrence from Y0, Y1, which is stable because Y_n grows
                   with n (it is the dominant solution in that direction).

I, K
    I is a sum of positive terms, so it needs no cancellation control; the series is
    used below x = 12 and the asymptotic above, with e^{-x} factored out for the
    scaled forms so I_nu(700) does not overflow before scaling.
    K0, K1 use the ascending series of DLMF 10.31.1, which subtracts terms of size
    e^x * ln(x/2) to produce a result of size e^{-x}; that is ~2x/ln(10) digits of
    cancellation, so the series is evaluated in Decimal arithmetic for x <= 20 and the
    asymptotic (already excellent there) above.

Airy
    Maclaurin series from c1 f(x) - c2 g(x) for |x| < 10 (decimal-guarded: the
    intermediate terms reach e^{2 zeta} with zeta = (2/3)|x|^{3/2}), then the
    exponential/oscillatory asymptotics with phase zeta = (2/3)|x|^{3/2}.

Struve
    Ascending series (decimal-guarded) for x <= 40; for larger x the
    function is Y_nu(x) plus an asymptotic series of Gamma ratios, whose terms carry
    the alternating sign of Gamma(nu + 1/2 - m).  Measured error: ~2e-14 at x = 30,
    ~2e-15 at x = 50 and ~1e-15 out to x = 1e4, where the phase below is what
    limits it.

Every branch switch is placed where the discarded branch's truncation error has
already fallen below float64 resolution at the crossover point, and
validation/test_bessel.py measures the overlap on both sides.
"""
from __future__ import annotations

import math
from decimal import Decimal, getcontext, localcontext

import numpy as np

from .._scaling import EPS
from .._types import as_decimal
from .gamma import log_gamma

_PI = math.pi
# Maximum digits for the cancellation-limited series bands.  The worst condition in
# every branch is K0/K1 at x = 20 (~19 digits lost) and Si/Ci just below 45 (~21
# digits lost), so 45 digits leave over 20 digits of guard against the 17 a double
# needs.  Each series below chooses the smallest precision that still leaves that
# guard for its argument, and falls back to this cap near a zero of the result.
_DEC_PREC = 45

# J, Y: series below, Hankel asymptotics above.  Measured absolute error of the
# asymptotics over x in [18, 25] for nu = 0..3 is at most 8.3e-17 (under half an ulp
# of the amplitude), so 18 is safe while 16-17 still shows 1e-15 level error.
_OSC_ASYM_MIN = 18.0

# pi/2 split into 33-bit pieces, so q*(pi/2) can be subtracted from x exactly for
# |q| < 2^20 (x < 1.6e6) and the phase keeps full precision.  Forming
# x - (nu/2 + 1/4)pi directly costs one ulp of the argument, ~1.5e-11 at x = 1e5,
# which lands in J and Y at their full amplitude: that was a 4e-12 relative error.
_HALFPI_1 = 1.57079632673412561417e+00
_HALFPI_2 = 6.07710050630396597660e-11
_HALFPI_3 = 2.02226624871116645580e-21
_TWO_OVER_PI = 0.63661977236758134308
# The J/Y series are alternating with largest term ~e^{x}/sqrt(x), so float64
# summation would lose digits; they are evaluated in Decimal arithmetic up to the
# crossover, where the Hankel asymptotics are already below a float64 ulp.
_I_SERIES_MAX = 50.0     # I: series below, asymptotic above (the series has only
# positive terms, so it needs no cancellation guard and stays exact far out; 50 keeps
# the asymptotic away from its x ~ 12 truncation floor of ~1e-12)
_K_ASYM_MIN = 20.0       # K: decimal ascending series below, asymptotic above
_AIRY_ASYM_MIN = 10.0    # Airy: Maclaurin below |x| = 10, asymptotics above
# Struve: the ascending series is exact given enough digits (its terms reach ~e^x), and
# the Y_nu-plus-asymptotic form needs x large enough that the minimum term is tiny.
# Measured: the asymptotic is ~2e-14 at x = 30, ~2e-15 at x = 50, ~1e-15 at x = 200.
# The crossover is put at 40, where the decimal series still has its adaptive
# precision capped at 45 digits (e^40 ~ 1.7e17).
_STRUVE_ASYM_MIN = 40.0

_C1_AIRY = 0.35502805388781723926      # Ai(0) = 3^{-2/3}/Gamma(2/3)
_C2_AIRY = 0.25881940379280679840      # -Ai'(0) = 3^{-1/3}/Gamma(1/3)

# Full-precision copies: in the Maclaurin branch these multiply f, g ~ e^{zeta} ~ 1e9,
# so 20 digits would leave a ~1e-11 absolute error in Ai -- i.e. 1e-1 relative at
# x = 10, where Ai is already ~1e-10.
_C1_AIRY_DEC = Decimal(
    "0.355028053887817239260063186004183176397979174199177240583326510300810042450127"
)
_C2_AIRY_DEC = Decimal(
    "0.258819403792806798405183560189203963479091138354934582210001813856102772676790"
)

__all__ = [
    "bessel_j0", "bessel_j1", "bessel_jn",
    "bessel_y0", "bessel_y1", "bessel_yn",
    "bessel_i0", "bessel_i1", "bessel_in", "bessel_i0e", "bessel_i1e",
    "bessel_k0", "bessel_k1", "bessel_kn", "bessel_k0e", "bessel_k1e",
    "airy_ai", "airy_bi",
    "struve_h0", "struve_h1", "struve_hv",
]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

_LN10 = math.log(10.0)
_ZERO_RETRY = Decimal("1e-4")


def _eps_dec(guard: int = 5) -> Decimal:
    """Stopping tolerance for the active Decimal context (see localcontext)."""
    return Decimal(10) ** (-(getcontext().prec - guard))


def _jy_prec(x: float) -> int:
    """Working digits for J0/J1/Y0/Y1: largest term ~e^x, so ~x/ln10 digits lost."""
    return min(_DEC_PREC, 22 + int(math.ceil(x / _LN10)))


def _k_prec(x: float) -> int:
    """Working digits for K0/K1: ~2x/ln10 digits lost (see module docstring)."""
    return min(_DEC_PREC, 22 + int(math.ceil(2.0 * x / _LN10)))


def _airy_prec(x: float) -> int:
    """Working digits for the Airy Maclaurin pair: terms reach e^{2 zeta}."""
    return min(_DEC_PREC, 22 + int(math.ceil(
        (4.0 / 3.0) * abs(x) ** 1.5 / _LN10)))


def _struve_prec(x: float) -> int:
    """Working digits for the Struve series: terms reach ~e^x."""
    return min(_DEC_PREC, 22 + int(math.ceil(x / _LN10)))


def _asym_coeffs(nu: float, nterms: int):
    """a_k for the Hankel asymptotics: a_0 = 1, a_k = a_{k-1}(4nu^2-(2k-1)^2)/(8k)."""
    a = [1.0]
    for k in range(1, nterms + 1):
        a.append(a[-1] * (4.0 * nu * nu - (2.0 * k - 1.0) ** 2) / (8.0 * k))
    return a


def _hankel_series(nu: float, x: float):
    """
    P = sum (-1)^j a_{2j} x^{-2j},  Q = sum (-1)^j a_{2j+1} x^{-2j-1}

    Truncated at the minimum term (optimal truncation), so |last kept term| bounds the
    error.
    """
    a = _asym_coeffs(nu, 80)

    def _sum(idx0):
        total = 0.0
        last = None
        for j in range(0, 40):
            k = idx0 + 2 * j
            t = a[k] / x ** k
            if j % 2:
                t = -t
            if last is not None and abs(t) > abs(last):
                break        # minimum-term truncation: this term would grow again
            total += t
            last = t
            if abs(t) <= EPS * abs(total):
                break
        return total

    return _sum(0), _sum(1)


def _phase_cos_sin(nu: float, x: float):
    """
    (cos w, sin w) for the Hankel phase w = x - (nu/2 + 1/4) pi, to float64 resolution.

    x is first reduced mod pi/2 by an integer q in three Cody-Waite steps, which keeps
    the reduced argument exact rather than rounding it to an ulp of x; the quarter
    turn (q - nu) pi/2 is then applied as a sign swap instead of being added to the
    angle, so nothing in the phase is ever larger than 3 pi/4.
    """
    q = int(math.floor(x * _TWO_OVER_PI + 0.5))
    r = ((x - q * _HALFPI_1) - q * _HALFPI_2) - q * _HALFPI_3
    n = int(round(nu))
    u = r - 0.25 * _PI - (nu - n) * 0.5 * _PI
    c = math.cos(u)
    s = math.sin(u)
    quadrant = (q - n) & 3
    if quadrant == 0:
        return c, s
    if quadrant == 1:
        return -s, c
    if quadrant == 2:
        return -c, -s
    return s, -c


def _large_x_jy(nu: float, x: float):
    """Asymptotic pair (J_nu, Y_nu) for x > _OSC_ASYM_MIN."""
    P, Q = _hankel_series(nu, x)
    c, s = _phase_cos_sin(nu, x)
    amp = math.sqrt(2.0 / (_PI * x))
    j = amp * (P * c - Q * s)
    y = amp * (P * s + Q * c)
    return j, y


# ---------------------------------------------------------------------------
# J0, J1 (series)
# ---------------------------------------------------------------------------

_PI_DEC = Decimal(
    "3.141592653589793238462643383279502884197169399375105820974944592307816406286209"
)
_GAMMA_DEC = Decimal(
    "0.57721566490153286060651209008240243104215933593992359880576723488486772677766467"
)


def _j0_series_dec(xd: Decimal) -> Decimal:
    total = Decimal(1)
    term = Decimal(1)
    x2 = xd * xd
    eps = _eps_dec()
    for k in range(1, 4000):
        term = -term * x2 / (4 * k * k)
        total += term
        if abs(term) <= eps * abs(total):
            break
    return total


def _j1_series_dec(xd: Decimal) -> Decimal:
    total = xd / 2
    term = xd / 2
    x2 = xd * xd
    eps = _eps_dec()
    for k in range(1, 4000):
        term = -term * x2 / (4 * k * (k + 1))
        total += term
        if abs(term) <= eps * abs(total):
            break
    return total


def _j0_series(x: float) -> float:
    xd = as_decimal(x)
    with localcontext() as ctx:
        ctx.prec = _jy_prec(abs(x))
        val = _j0_series_dec(xd)
    if abs(val) < _ZERO_RETRY:
        with localcontext() as ctx:
            ctx.prec = _DEC_PREC
            val = _j0_series_dec(xd)
    return float(val)


def _j1_series(x: float) -> float:
    xd = as_decimal(x)
    with localcontext() as ctx:
        ctx.prec = _jy_prec(abs(x))
        val = _j1_series_dec(xd)
    # Near a zero of J1 the absolute error of the low-precision pass would show up
    # as a relative error; rerun at the full precision there.
    if abs(val) < _ZERO_RETRY * abs(xd):
        with localcontext() as ctx:
            ctx.prec = _DEC_PREC
            val = _j1_series_dec(xd)
    return float(val)


def bessel_j0(x: float) -> np.float64:
    """Bessel function J_0(x)."""
    x = float(x)
    ax = abs(x)
    if ax <= _OSC_ASYM_MIN:
        return np.float64(_j0_series(x))          # even function
    j, _ = _large_x_jy(0.0, ax)
    return np.float64(j)


def bessel_j1(x: float) -> np.float64:
    """Bessel function J_1(x) (odd)."""
    x = float(x)
    ax = abs(x)
    if ax <= _OSC_ASYM_MIN:
        return np.float64(_j1_series(x))
    j, _ = _large_x_jy(1.0, ax)
    return np.float64(j if x > 0 else -j)


# ---------------------------------------------------------------------------
# Y0, Y1
# ---------------------------------------------------------------------------

def _y0_series_dec(xd: Decimal) -> Decimal:
    lnx = (xd / 2).ln() + _GAMMA_DEC
    x2 = xd * xd
    total = Decimal(0)
    term = Decimal(1)
    H = Decimal(0)
    eps = _eps_dec()
    for k in range(1, 4000):
        term = term * x2 / (4 * k * k)
        H += Decimal(1) / k
        add = (Decimal(-1) if k % 2 == 0 else Decimal(1)) * term * H
        total += add
        if abs(add) <= eps * max(abs(total), Decimal(10) ** -40) and k > 2:
            break
    return (2 / _PI_DEC) * (lnx * _j0_series_dec(xd) + total)


def _y0_series(x: float) -> float:
    """
    Y0(x) = (2/pi)[ (ln(x/2)+gamma) J0(x) + sum_{k>=1} (-1)^{k+1} H_k (x/2)^{2k}/(k!)^2 ]
    """
    xd = as_decimal(x)
    with localcontext() as ctx:
        ctx.prec = _jy_prec(x)
        val = _y0_series_dec(xd)
    if abs(val) < _ZERO_RETRY:
        with localcontext() as ctx:
            ctx.prec = _DEC_PREC
            val = _y0_series_dec(xd)
    return float(val)


def _y1_series_dec(xd: Decimal) -> Decimal:
    lnx = (xd / 2).ln() + _GAMMA_DEC
    x2 = xd * xd
    term = xd / 2          # (x/2)^{2k+1}/(k!(k+1)!) at k = 0
    total = Decimal(0)
    H = Decimal(0)
    eps = _eps_dec()
    for k in range(0, 4000):
        if k > 0:
            term = term * x2 / (4 * k * (k + 1))
            H += Decimal(1) / k
        coeff = 2 * H + Decimal(1) / (k + 1)
        add = (Decimal(-1) if k % 2 else Decimal(1)) * coeff * term
        total += add
        if abs(add) <= eps * max(abs(total), Decimal(10) ** -40) and k > 2:
            break
    return ((2 / _PI_DEC) * lnx * _j1_series_dec(xd) - 2 / (_PI_DEC * xd)
            - total / _PI_DEC)


def _y1_series(x: float) -> float:
    """
    Y1(x) = (2/pi)(ln(x/2)+gamma) J1(x) - 2/(pi x)
            - (1/pi) sum_{k>=0} (-1)^k [2 H_k + 1/(k+1)] (x/2)^{2k+1}/(k!(k+1)!)

    (DLMF 10.8.1 with psi(k+1)+psi(k+2) = 2H_k + 1/(k+1) - 2 gamma; the gamma part is
    what turns ln(x/2) into ln(x/2)+gamma and leaves the 1/pi weight on the sum.)
    """
    xd = as_decimal(x)
    with localcontext() as ctx:
        ctx.prec = _jy_prec(x)
        val = _y1_series_dec(xd)
    if abs(val) < _ZERO_RETRY:
        with localcontext() as ctx:
            ctx.prec = _DEC_PREC
            val = _y1_series_dec(xd)
    return float(val)


def bessel_y0(x: float) -> np.float64:
    """Bessel function Y_0(x), x > 0 (logarithmic singularity at 0+)."""
    x = float(x)
    if x <= 0.0:
        raise ValueError("bessel_y0 requires x > 0")
    if x <= _OSC_ASYM_MIN:
        return np.float64(_y0_series(x))
    _, y = _large_x_jy(0.0, x)
    return np.float64(y)


def bessel_y1(x: float) -> np.float64:
    """Bessel function Y_1(x), x > 0."""
    x = float(x)
    if x <= 0.0:
        raise ValueError("bessel_y1 requires x > 0")
    if x <= _OSC_ASYM_MIN:
        return np.float64(_y1_series(x))
    _, y = _large_x_jy(1.0, x)
    return np.float64(y)


# ---------------------------------------------------------------------------
# integer-order Jn, Yn
# ---------------------------------------------------------------------------

def bessel_jn(n: int, x: float) -> np.float64:
    """
    J_n(x) for integer n >= 0.

    n <= 1 uses the closed forms; otherwise Miller's backward recurrence, started high
    enough that the downward sweep has converged, and normalized with the exact
    identity J_0(x) + 2 sum_{k>=1} J_{2k}(x) = 1.
    """
    n = int(n)
    x = float(x)
    if n < 0:
        raise ValueError("bessel_jn requires n >= 0")
    if n == 0:
        return bessel_j0(x)
    if n == 1:
        return bessel_j1(x)

    ax = abs(x)
    if ax == 0.0:
        return np.float64(0.0)
    # Large argument: asymptotics are accurate for any fixed n once x >> n^2.
    if ax > _OSC_ASYM_MIN and ax > 2.0 * n * n:
        j, _ = _large_x_jy(float(n), ax)
        return np.float64(j if (x > 0 or n % 2 == 0) else -j)

    # Miller backward recurrence.  The start order must exceed x (so that J_N ~ 0);
    # the 4 x^{1/3} margin is the standard extra cushion for the turning-point region.
    N = max(n, int(ax) + 1) + int(20 + 4.0 * max(ax, 1.0) ** (1.0 / 3.0)) + 30
    # After the swap inside the loop, j holds J_{k-1} and jp1 holds J_k, so all the
    # bookkeeping below is in terms of idx = k - 1 (the index of j).
    jp1 = 0.0
    j = 1e-30
    norm = 0.0
    result = 0.0
    for k in range(N, 0, -1):
        jm1 = (2.0 * k / ax) * j - jp1
        jp1, j = j, jm1
        idx = k - 1
        if idx == n:
            result = j
        if idx >= 2 and idx % 2 == 0:
            norm += 2.0 * j
    # The loop leaves j = J_0; the normalization identity is
    # J_0 + 2 sum_{k>=1} J_{2k}(x) = 1.
    norm += j
    val = result / norm
    if x < 0 and n % 2 == 1:
        val = -val
    return np.float64(val)


def bessel_yn(n: int, x: float) -> np.float64:
    """Y_n(x) for integer n >= 0, x > 0 (upward recurrence from Y0, Y1)."""
    n = int(n)
    x = float(x)
    if n < 0:
        raise ValueError("bessel_yn requires n >= 0")
    if x <= 0.0:
        raise ValueError("bessel_yn requires x > 0")
    if n == 0:
        return bessel_y0(x)
    if n == 1:
        return bessel_y1(x)
    y0 = float(bessel_y0(x))
    y1 = float(bessel_y1(x))
    for k in range(1, n):
        y0, y1 = y1, (2.0 * k / x) * y1 - y0
    return np.float64(y1)


# ---------------------------------------------------------------------------
# I0, I1
# ---------------------------------------------------------------------------

def _i0_series(x: float) -> float:
    total = 0.0
    term = 1.0
    k = 0
    x2 = x * x
    while True:
        total += term
        k += 1
        term *= x2 / (4.0 * k * k)
        if term <= EPS * total:
            break
        if k > 2000 or total > 1e300:
            break
    return total


def _i1_series(x: float) -> float:
    total = 0.0
    term = 0.5 * x
    k = 0
    x2 = x * x
    while True:
        total += term
        k += 1
        term *= x2 / (4.0 * k * (k + 1))
        if term <= EPS * total:
            break
        if k > 2000 or total > 1e300:
            break
    return total


def _i_asym_scaled(nu: float, x: float) -> float:
    """e^{-x} I_nu(x) ~ 1/sqrt(2 pi x) sum (-1)^k a_k x^{-k}, minimum-term truncation."""
    a = _asym_coeffs(nu, 120)
    total = 0.0
    term = 1.0
    prev = math.inf
    for k in range(0, 120):
        if abs(term) > prev:
            break
        prev = abs(term)
        total += term
        # term_k / term_{k-1} = -a_k / (a_{k-1} x).  The a_{k-1} divisor matters: these
        # are not unit coefficients, so -a_k/x alone would be wrong from k = 2 on.
        term *= -a[k + 1] / (a[k] * x)
    return total / math.sqrt(2.0 * _PI * x)


def bessel_i0(x: float) -> np.float64:
    """Modified Bessel I_0(x): even, positive, overflows for x > ~709."""
    x = float(x)
    ax = abs(x)
    if ax <= _I_SERIES_MAX:
        return np.float64(_i0_series(ax))
    if ax > 709.0:
        return np.float64(math.inf)
    return np.float64(_i_asym_scaled(0.0, ax) * math.exp(ax))


def bessel_i1(x: float) -> np.float64:
    """Modified Bessel I_1(x): odd."""
    x = float(x)
    ax = abs(x)
    if ax <= _I_SERIES_MAX:
        return np.float64(_i1_series(ax) if x >= 0 else -_i1_series(ax))
    if ax > 709.0:
        return np.float64(math.inf if x > 0 else -math.inf)
    v = _i_asym_scaled(1.0, ax) * math.exp(ax)
    return np.float64(v if x > 0 else -v)


def bessel_i0e(x: float) -> np.float64:
    """e^{-|x|} I_0(x), the scaled form that never overflows."""
    x = float(x)
    ax = abs(x)
    if ax <= _I_SERIES_MAX:
        return np.float64(_i0_series(ax) * math.exp(-ax))
    return np.float64(_i_asym_scaled(0.0, ax))


def bessel_i1e(x: float) -> np.float64:
    """e^{-|x|} I_1(x) with the sign of x."""
    x = float(x)
    ax = abs(x)
    if ax <= _I_SERIES_MAX:
        v = _i1_series(ax) * math.exp(-ax)
        return np.float64(v if x >= 0 else -v)
    v = _i_asym_scaled(1.0, ax)
    return np.float64(v if x > 0 else -v)


def bessel_in(n: int, x: float) -> np.float64:
    """I_n(x) for integer n >= 0 via upward recurrence (stable for I_n)."""
    n = int(n)
    x = float(x)
    if n < 0:
        raise ValueError("bessel_in requires n >= 0")
    if n == 0:
        return bessel_i0(x)
    if n == 1:
        return bessel_i1(x)
    i0 = float(bessel_i0(x))
    i1 = float(bessel_i1(x))
    for k in range(1, n):
        i0, i1 = i1, i0 - (2.0 * k / x) * i1
    return np.float64(i1)


# ---------------------------------------------------------------------------
# K0, K1 (decimal ascending series, DLMF 10.31.1)
# ---------------------------------------------------------------------------

def _k0_series(x: float) -> float:
    """
    K0(x) = -(ln(x/2)+gamma) I0(x) + sum_{k>=1} H_k (x/2)^{2k}/(k!)^2
    evaluated in Decimal arithmetic: the two terms have size ~e^x ln(x/2).
    """
    with localcontext() as ctx:
        ctx.prec = _k_prec(x)
        xd = as_decimal(x)
        eps = _eps_dec()
        # I0 in decimal (positive series)
        x2 = xd * xd / 4
        term = Decimal(1)
        i0 = Decimal(1)
        k = 0
        while True:
            k += 1
            term = term * x2 / (k * k)
            i0 += term
            if term <= eps * i0 or k > 5000:
                break
        # gamma must be full precision here: it multiplies I0(x), which reaches 4e7
        # at x = 20, so a 16-digit float would put a 1e-9 absolute error into K0.
        lnx = (xd / 2).ln() + _GAMMA_DEC
        total = Decimal(0)
        term = Decimal(1)
        H = Decimal(0)
        for k in range(1, 5001):
            term = term * x2 / (k * k)
            H += Decimal(1) / k
            add = term * H
            total += add
            if add <= eps * abs(total):
                break
        val = total - lnx * i0
        return float(val)


def _k1_series(x: float) -> float:
    """
    K1(x) = 1/x + (ln(x/2)+gamma) I1(x)
            - (x/4) sum_{k>=0} (2 H_k + 1/(k+1)) (x/2)^{2k}/(k!(k+1)!)
    from DLMF 10.31.1 (n = 1), with psi(k+1)+psi(k+2) = 2H_k + 1/(k+1) - 2 gamma.
    """
    with localcontext() as ctx:
        ctx.prec = _k_prec(x)
        xd = as_decimal(x)
        eps = _eps_dec()
        x2 = xd * xd / 4
        # I1 in decimal
        term = xd / 2
        i1 = term
        k = 0
        while True:
            k += 1
            term = term * x2 / (k * (k + 1))
            i1 += term
            if term <= eps * i1 or k > 5000:
                break
        lnx = (xd / 2).ln() + _GAMMA_DEC

        total = Decimal(0)
        term = Decimal(1)          # (x/2)^{2k}/(k!(k+1)!) at k = 0
        H = Decimal(0)
        for k in range(0, 5001):
            if k > 0:
                term = term * x2 / (k * (k + 1))
                H += Decimal(1) / k
            coeff = 2 * H + Decimal(1) / (k + 1)
            add = coeff * term
            total += add
            if add <= eps * abs(total) and k > 2:
                break
        val = Decimal(1) / xd + lnx * i1 - (xd / 4) * total
        return float(val)


def _k_asym_scaled(nu: float, x: float) -> float:
    """e^x K_nu(x) ~ sqrt(pi/(2x)) sum a_k / x^k (positive terms)."""
    a = _asym_coeffs(nu, 120)
    total = 0.0
    term = 1.0
    for k in range(0, 120):
        total += term
        if k == 0:
            term *= a[1] / x
        else:
            term *= a[k + 1] / (a[k] * x)
        if abs(term) <= EPS * abs(total):
            break
    return math.sqrt(_PI / (2.0 * x)) * total


def bessel_k0(x: float) -> np.float64:
    """Modified Bessel K_0(x), x > 0 (logarithmic divergence at 0+)."""
    x = float(x)
    if x <= 0.0:
        raise ValueError("bessel_k0 requires x > 0")
    if x <= _K_ASYM_MIN:
        return np.float64(_k0_series(x))
    return np.float64(_k_asym_scaled(0.0, x) * math.exp(-x))


def bessel_k1(x: float) -> np.float64:
    """Modified Bessel K_1(x), x > 0 (~1/x at 0+)."""
    x = float(x)
    if x <= 0.0:
        raise ValueError("bessel_k1 requires x > 0")
    if x <= _K_ASYM_MIN:
        return np.float64(_k1_series(x))
    return np.float64(_k_asym_scaled(1.0, x) * math.exp(-x))


def bessel_k0e(x: float) -> np.float64:
    """e^x K_0(x), scaled so it decays instead of underflowing."""
    x = float(x)
    if x <= 0.0:
        raise ValueError("bessel_k0e requires x > 0")
    if x <= _K_ASYM_MIN:
        return np.float64(_k0_series(x) * math.exp(x))
    return np.float64(_k_asym_scaled(0.0, x))


def bessel_k1e(x: float) -> np.float64:
    """e^x K_1(x)."""
    x = float(x)
    if x <= 0.0:
        raise ValueError("bessel_k1e requires x > 0")
    if x <= _K_ASYM_MIN:
        return np.float64(_k1_series(x) * math.exp(x))
    return np.float64(_k_asym_scaled(1.0, x))


def bessel_kn(n: int, x: float) -> np.float64:
    """K_n(x) for integer n >= 0 via the stable upward recurrence."""
    n = int(n)
    x = float(x)
    if n < 0:
        raise ValueError("bessel_kn requires n >= 0")
    if n == 0:
        return bessel_k0(x)
    if n == 1:
        return bessel_k1(x)
    k0 = float(bessel_k0(x))
    k1 = float(bessel_k1(x))
    for k in range(1, n):
        k0, k1 = k1, k0 + (2.0 * k / x) * k1
    return np.float64(k1)


# ---------------------------------------------------------------------------
# Airy
# ---------------------------------------------------------------------------

def _airy_maclaurin_dec(xd: Decimal):
    eps = _eps_dec()
    # x^3 is hoisted out of both loops; in f the (3k-2) factor cancels exactly
    # (ratio x^3/((3k-1)(3k))), so no Decimal power or redundant division per term.
    x3 = xd * xd * xd
    # f
    f = Decimal(1)
    term = Decimal(1)
    for k in range(1, 2000):
        term = term * x3 / ((3 * k - 1) * (3 * k))
        # term currently = prod(3j+1) x^{3k}/(3k)!
        f += term
        if abs(term) <= eps * abs(f):
            break
    # g: term_k/term_{k-1} = x^3/((3k)(3k+1))
    g = xd
    term = xd
    for k in range(1, 2000):
        term = term * x3 / ((3 * k) * (3 * k + 1))
        g += term
        if abs(term) <= eps * abs(g):
            break
    c1 = _C1_AIRY_DEC
    c2 = _C2_AIRY_DEC
    ai = c1 * f - c2 * g
    bi = Decimal(3).sqrt() * (c1 * f + c2 * g)
    return ai, bi


def _airy_maclaurin(x: float):
    """
    Ai(x) = c1 f(x) - c2 g(x),  Bi(x) = sqrt(3) (c1 f(x) + c2 g(x)),
    f(x) = sum_k [prod_{j<k}(3j+1)] x^{3k}/(3k)!,
    g(x) = sum_k [prod_{j<k}(3j+2)] x^{3k+1}/(3k+1)!.
    Decimal-guarded: intermediate terms reach e^{2 zeta}.
    """
    xd = as_decimal(x)
    with localcontext() as ctx:
        ctx.prec = _airy_prec(x)
        ai, bi = _airy_maclaurin_dec(xd)
    if abs(ai) < _ZERO_RETRY or abs(bi) < _ZERO_RETRY:
        with localcontext() as ctx:
            ctx.prec = _DEC_PREC
            ai, bi = _airy_maclaurin_dec(xd)
    return float(ai), float(bi)


def _airy_c(coeffs: int, zeta: float):
    """
    The Airy asymptotic coefficients

        c_k = c_{k-1} (6k-5)(6k-3)(6k-1) / (216 k (2k-1)),   c_0 = 1,

    i.e. c_1 = 5/72, c_2 = 385/10368, c_3 = 85085/2239488, ...  (verified against
    mpmath: using the three-factor form without the (2k-1) divisor gives 0.1114
    instead of 0.0371335 at k = 2 and is visibly wrong.)  Truncated at the minimum
    term.
    """
    out = []
    c = 1.0
    out.append(c)
    for k in range(1, coeffs):
        c *= (6.0 * k - 5.0) * (6.0 * k - 3.0) * (6.0 * k - 1.0) / (
            216.0 * k * (2.0 * k - 1.0))
        out.append(c)
        if c <= EPS:
            break
    return out


def _airy_asym(x: float):
    """Asymptotics for |x| >= _AIRY_ASYM_MIN."""
    if x > 0.0:
        zeta = (2.0 / 3.0) * x ** 1.5
        c = _airy_c(60, zeta)
        u = 0.0
        term = 1.0
        prev = math.inf
        for k in range(0, len(c)):
            term = c[k] / zeta ** k
            if term > prev:
                break
            prev = term
            u += (-term if k % 2 else term)
            if term <= EPS * abs(u):
                break
        pref = 0.5 / math.sqrt(_PI) * x ** -0.25 * math.exp(-zeta)
        ai = pref * u
        # Bi uses the same magnitudes with all-positive signs.
        v = 0.0
        term = 1.0
        prev = math.inf
        for k in range(0, len(c)):
            term = c[k] / zeta ** k
            if term > prev:
                break
            prev = term
            v += term
            if term <= EPS * abs(v):
                break
        bi = (1.0 / math.sqrt(_PI)) * x ** -0.25 * math.exp(zeta) * v
        return ai, bi

    ax = -x
    zeta = (2.0 / 3.0) * ax ** 1.5
    c = _airy_c(60, zeta)
    # even and odd parts of sum_k (-1)^k c_k zeta^{-k}
    s_even = 0.0
    s_odd = 0.0
    prev = math.inf
    for k in range(0, len(c)):
        term = c[k] / zeta ** k
        if term > prev:
            break
        prev = term
        if k % 2 == 0:
            s_even += (-term if (k // 2) % 2 else term)
        else:
            s_odd += (-term if ((k - 1) // 2) % 2 else term)
    phase = zeta + 0.25 * _PI
    amp = 1.0 / (math.sqrt(_PI) * ax ** 0.25)
    cph = math.cos(phase)
    sph = math.sin(phase)
    ai = amp * (sph * s_even - cph * s_odd)
    bi = amp * (cph * s_even + sph * s_odd)
    return ai, bi


def airy_ai(x: float) -> np.float64:
    """Airy function Ai(x), y'' - x y = 0, Ai -> 0 as x -> +inf."""
    x = float(x)
    if abs(x) < _AIRY_ASYM_MIN:
        return np.float64(_airy_maclaurin(x)[0])
    return np.float64(_airy_asym(x)[0])


def airy_bi(x: float) -> np.float64:
    """Airy function Bi(x), which grows like e^{zeta} for x -> +inf."""
    x = float(x)
    if abs(x) < _AIRY_ASYM_MIN:
        return np.float64(_airy_maclaurin(x)[1])
    return np.float64(_airy_asym(x)[1])


# ---------------------------------------------------------------------------
# Struve
# ---------------------------------------------------------------------------

def _struve_series(nu: float, x: float) -> float:
    """H_nu(x) = sum_k (-1)^k (x/2)^{2k+nu+1} / (Gamma(k+3/2) Gamma(k+nu+3/2))."""
    with localcontext() as ctx:
        ctx.prec = _struve_prec(x)
        xd = as_decimal(x)
        eps = _eps_dec()
        # Only the k = 0 term needs Gamma; subsequent terms follow the exact ratio
        #   term_k / term_{k-1} = -(x/2)^2 / ((k+1/2)(k+nu+1/2)),
        # because Gamma(k+3/2)/Gamma(k+1/2) = k + 1/2.  (Evaluating log_gamma per
        # term in float would cap the whole sum at 1e-16 while the terms reach e^x.)
        # For nu = 0 and 1 the Gamma factors are powers of sqrt(pi), so form t0 in
        # Decimal: the float path put a 5e-16 relative error into H0 and H1.
        if nu == 0.0:
            t0 = 2 * xd / _PI_DEC
        elif nu == 1.0:
            t0 = 2 * xd * xd / (3 * _PI_DEC)
        else:
            t0 = Decimal(math.exp((nu + 1.0) * math.log(0.5 * x)
                                  - float(log_gamma(1.5)) - float(log_gamma(nu + 1.5))))
        total = t0
        term = t0
        x2 = xd * xd / 4
        for k in range(1, 5000):
            term = -term * x2 / ((Decimal(k) + Decimal("0.5"))
                                 * (Decimal(k) + Decimal(nu) + Decimal("0.5")))
            total += term
            if abs(term) <= eps * abs(total) and k > 2:
                break
        return float(total)


def _loggamma_signed(z: float):
    """(ln|Gamma(z)|, sign Gamma(z)) for real non-integer z."""
    lg = float(log_gamma(z))
    if z < 0.0 and z != math.floor(z):
        # Gamma < 0 on (-1,0), (-3,-2), (-5,-4), ... i.e. where floor(z) is odd.
        return lg, (-1.0 if int(math.floor(z)) % 2 == 1 else 1.0)
    return lg, 1.0


def _struve_asym(nu: float, x: float) -> float:
    """
    H_nu(x) = Y_nu(x) + (1/pi) sum_{m>=0} Gamma(m+1/2)/Gamma(nu+1/2-m) (x/2)^{nu-2m-1},
    truncated at the minimum term.

    The sign of each term is the product of the signs of the two Gamma factors -- the
    second alternates with m.  Dropping it leaves a ~2e-7 relative error at x = 1000,
    where the m = 1 term alone dominates the correction.
    """
    _, y = _large_x_jy(nu, x)     # only reached for x > _STRUVE_ASYM_MIN > 20
    s = 0.0
    prev = math.inf
    for m in range(0, 200):
        arg = nu + 0.5 - m
        if arg <= 0.0 and abs(arg - round(arg)) < 1e-12:
            break        # pole of Gamma: the series terminates here
        lg_num, sg_num = _loggamma_signed(m + 0.5)
        lg_den, sg_den = _loggamma_signed(arg)
        term = sg_num * sg_den * math.exp(lg_num - lg_den
                                          + (nu - 2 * m - 1) * math.log(0.5 * x))
        if abs(term) / _PI > prev:
            break
        prev = abs(term) / _PI
        s += term
        # For x >> 1 the terms shrink like (2/x)^(2m) and reach round-off after two or
        # three of them, long before the m < 200 cap; stopping at the cap made h0(200)
        # do 100 pointless iterations, each with two log-gamma evaluations.
        if abs(term) <= EPS * (abs(s) + abs(y)):
            break
    return y + s / _PI


def struve_hv(nu: float, x: float) -> np.float64:
    """Struve function H_nu(x) for real nu > -3/2 and x > 0."""
    nu = float(nu)
    x = float(x)
    if x < 0.0:
        raise ValueError("struve_hv requires x >= 0")
    if x == 0.0:
        return np.float64(0.0)
    # The Y_nu + asymptotic form needs x >> nu^2 as well as x > 40.
    if x <= _STRUVE_ASYM_MIN or x <= 4.0 * nu * nu:
        return np.float64(_struve_series(nu, x))
    return np.float64(_struve_asym(nu, x))


def struve_h0(x: float) -> np.float64:
    """Struve function H_0(x)."""
    return struve_hv(0.0, x)


def struve_h1(x: float) -> np.float64:
    """Struve function H_1(x)."""
    return struve_hv(1.0, x)
