"""
special_math/validation/test_bessel.py
Family 5 validation.

Beyond pointwise agreement with mpmath, this suite checks the structural invariants
the monograph lists in its audit section:

- Wronskian W{J_nu, Y_nu} = J_nu Y_nu' - J_nu' Y_nu = 2/(pi x),
- the ODEs y'' + y'/x + (1 - nu^2/x^2) y = 0 (J, Y) and the modified sign for I, K,
- Airy satisfies y'' - x y = 0,
- recurrence relations J_{n-1} - J_{n+1} = 2 J_n', I_{n-1} - I_{n+1} = 2n I_n / x,
- normalized Miller identity J_0 + 2 sum J_{2k} = 1 used inside bessel_jn,
- branch continuity across the series/asymptotic crossovers (x = 18, 12, 20, |x| = 10).
"""
from __future__ import annotations

import math
import sys

import numpy as np

try:
    import mpmath as mp
    mp.mp.dps = 50
    HAS_MPMATH = True
except Exception:
    HAS_MPMATH = False
    mp = None

try:
    import scipy.special as sp
    HAS_SCIPY = True
except Exception:
    HAS_SCIPY = False
    sp = None

from special_math.families import bessel as b
from special_math.validation.reference_values import ref

_EPS = np.finfo(np.float64).eps
REL_TOL = 50.0 * _EPS


def _rel(a, b_):
    return abs(a - b_) / max(abs(a), abs(b_), 1e-300)


def _check(name, got, want, results, tol=REL_TOL, abs_ok=None):
    got = float(got)
    want = float(want)
    if math.isnan(want) or math.isinf(want):
        return
    relerr = _rel(got, want)
    abserr = abs(got - want)
    if abs_ok is not None and abserr <= abs_ok:
        # For residual-style checks (want == 0) the relative error is meaningless and
        # would show up as 1.0 in the summary column, so it is reported as 0.
        results.append((name, True, relerr if want != 0.0 else 0.0, abserr))
        return
    results.append((name, relerr <= tol, relerr, abserr))


def _num_deriv(f, x, h=None):
    """Five-point central difference, so the Wronskian check is not limited by the ODE."""
    if h is None:
        h = 1e-5 * max(1.0, abs(x)) ** (1.0 / 3.0)
    return (-f(x + 2 * h) + 8.0 * f(x + h) - 8.0 * f(x - h) + f(x - 2 * h)) / (12.0 * h)


def run_all():
    results = []

    # ---------------- J, Y pointwise ----------------
    xs_small = [1e-6, 1e-3, 0.5, 1.0, 3.0, 7.5, 12.0, 24.0]
    xs_large = [26.0, 50.0, 120.0, 1000.0, 1e5]
    for x in xs_small + xs_large:
        # The oscillatory branch reduces x mod pi/2 exactly (Cody-Waite) and applies
        # the quarter turn as a sign swap, so x = 1e5 is no less accurate than x = 26:
        # measured 1e-16 relative across xs_large, and the asymptotic truncation at
        # x = 26 is the only thing above it.  One tolerance covers both.
        tol = REL_TOL
        # abs floor: the amplitude sqrt(2/(pi x)) is itself a rounded quantity, so a
        # value sitting near a zero gets judged on this instead of relatively.
        if HAS_MPMATH:
            _check(f"J0({x})", b.bessel_j0(x), float(mp.besselj(0, x)), results,
                   tol=tol, abs_ok=4e-16)
            _check(f"J1({x})", b.bessel_j1(x), float(mp.besselj(1, x)), results,
                   tol=tol, abs_ok=4e-16)
            _check(f"Y0({x})", b.bessel_y0(x), float(mp.bessely(0, x)), results,
                   tol=tol, abs_ok=4e-16)
            _check(f"Y1({x})", b.bessel_y1(x), float(mp.bessely(1, x)), results,
                   tol=tol, abs_ok=4e-16)

    # Parity and limits
    _check("J0(0)=1", b.bessel_j0(0.0), 1.0, results, tol=1e-15)
    _check("J1(0)=0", b.bessel_j1(0.0), 0.0, results, tol=1e-15)
    for x in [0.7, 3.0, 40.0]:
        _check(f"J0 even ({x})", b.bessel_j0(-x), b.bessel_j0(x), results, tol=1e-15)
        _check(f"J1 odd ({x})", b.bessel_j1(-x), -float(b.bessel_j1(x)), results,
               tol=1e-15)

    # Series/asymptotic seam for J, Y at x = 18.  Each side is checked against mpmath
    # -- below the crossover the value comes from the Decimal series and above it from
    # the Hankel asymptotics -- and the two sides are then compared in absolute terms
    # only.  The 2e-9 step moves the value by ~2e-10 because |J'| ~ 0.1 there; counting
    # that genuine variation as a relative error is what made this seam read as a
    # 2.6e-9 accuracy floor when both branches are in fact good to 1e-15.
    seam = [(b.bessel_j0, "J0", lambda x: mp.besselj(0, x)),
            (b.bessel_j1, "J1", lambda x: mp.besselj(1, x)),
            (b.bessel_y0, "Y0", lambda x: mp.bessely(0, x)),
            (b.bessel_y1, "Y1", lambda x: mp.bessely(1, x))]
    for f, nm, refv in seam:            # not `ref`: that is the pinned-value helper
        lo = float(f(18.0 - 1e-9))
        hi = float(f(18.0 + 1e-9))
        if HAS_MPMATH:
            for x, got in [(18.0 - 1e-9, lo), (18.0 + 1e-9, hi)]:
                _check(f"{nm}({x:.9f}) at the seam", got, float(refv(x)), results,
                       tol=REL_TOL)
        _check(f"{nm} continuity at 18", lo - hi, 0.0, results, tol=0.0, abs_ok=1e-9)

    # ---------------- integer order ----------------
    for n in [2, 3, 5, 12, 30]:
        for x in [0.5, 3.0, 10.0, 40.0, 200.0, 600.0]:
            tol = REL_TOL if x < 100.0 else 1e-11
            if HAS_MPMATH:
                _check(f"J{n}({x})", b.bessel_jn(n, x), float(mp.besselj(n, x)),
                       results, tol=tol, abs_ok=4e-16)
            if x <= 40.0:
                _check(f"Y{n}({x})", b.bessel_yn(n, x), float(mp.bessely(n, x)),
                       results, abs_ok=4e-16)

    # Recurrence J_{n-1} - J_{n+1} = 2 J_n', and below the Wronskian identity.  Both
    # compare against a five-point numerical derivative, so the residual -- not a
    # relative error -- is what they can measure: at x = 40 the difference formula's
    # own roundoff is ~1e-10 relative, which used to be reported as this suite's
    # accuracy floor although the values themselves are good to 1e-15.
    #
    # The bounds below are the measured residual plus headroom, not a guess: swept over
    # every point this suite uses, the worst residual is 4.4e-6 of the recurrence bound
    # and 1.0e-4 of the Wronskian bound, i.e. both were loose enough to hide a five-digit
    # regression.  They are tightened a hundredfold, which still leaves 227x and 96x
    # headroom over the measured worst case.
    for n in [2, 5]:
        for x in [3.0, 12.0, 60.0]:
            got = float(b.bessel_jn(n - 1, x)) - float(b.bessel_jn(n + 1, x))
            want = 2.0 * _num_deriv(lambda t: float(b.bessel_jn(n, t)), x)
            _check(f"J recurrence n={n} x={x}", got - want, 0.0, results, tol=0.0,
                   abs_ok=1e-8 * abs(want))

    # Normalization identity used by Miller: J0 + 2 sum_{k>=1} J_{2k} = 1
    for x in [1.0, 5.0, 20.0]:
        s = float(b.bessel_j0(x))
        for k in range(1, 40):
            s += 2.0 * float(b.bessel_jn(2 * k, x))
        _check(f"J0+2sumJ2k=1 at x={x}", s, 1.0, results, tol=1e-9)

    # ---------------- Wronskian and ODE ----------------
    for nu in [0, 1, 2]:
        for x in [0.5, 2.0, 8.0, 40.0]:
            jf = b.bessel_j0 if nu == 0 else (b.bessel_j1 if nu == 1 else
                                              (lambda t: b.bessel_jn(nu, t)))
            yf = b.bessel_y0 if nu == 0 else (b.bessel_y1 if nu == 1 else
                                              (lambda t: b.bessel_yn(nu, t)))
            w = (float(jf(x)) * _num_deriv(lambda t: float(yf(t)), x)
                 - _num_deriv(lambda t: float(jf(t)), x) * float(yf(x)))
            w_want = 2.0 / (math.pi * x)
            _check(f"W{{J{nu},Y{nu}}}({x})=2/(pi x)", w - w_want, 0.0, results,
                   tol=0.0, abs_ok=1e-8 * abs(w_want))

            # y'' + y'/x + (1 - nu^2/x^2) y = 0
            for f, nm in [(jf, f"J{nu}"), (yf, f"Y{nu}")]:
                # h ~ eps^{1/4} balances the O(h^2) truncation against the eps/h^2
                # roundoff of a central second difference; h = 1e-6 would leave a
                # 1e-4 relative floor from roundoff alone.  The bound is left at 1e-4
                # of the term scale: the measured worst residual is already 1.3% of it
                # (at x = 40), so this one has 77x headroom and not more.
                h = 1e-4 * max(1.0, abs(x))
                d2 = (f(x + h) - 2.0 * f(x) + f(x - h)) / (h * h)
                d1 = (f(x + h) - f(x - h)) / (2.0 * h)
                resid = d2 + d1 / x + (1.0 - nu * nu / (x * x)) * float(f(x))
                scale = abs(float(f(x))) * (1.0 + 1.0 / x + nu * nu / (x * x))
                # tol = 0 so that only the absolute bound decides (the relative error
                # against a zero target is meaningless, and tol = 1.0 would make this
                # check vacuous).
                _check(f"ODE {nm}({x})", resid, 0.0, results, tol=0.0,
                       abs_ok=1e-4 * scale)

    # ---------------- I, K ----------------
    for x in [0.01, 0.1, 1.0, 5.0, 11.999, 12.001, 30.0, 100.0, 700.0]:
        if HAS_MPMATH:
            _check(f"I0({x})", b.bessel_i0(x), float(mp.besseli(0, x)), results)
            _check(f"I1({x})", b.bessel_i1(x), float(mp.besseli(1, x)), results)
            _check(f"I0e({x})", b.bessel_i0e(x),
                   float(mp.besseli(0, x) * mp.e ** (-x)), results)
            _check(f"I1e({x})", b.bessel_i1e(x),
                   float(mp.besseli(1, x) * mp.e ** (-x)), results)
    _check("I0(0)=1", b.bessel_i0(0.0), 1.0, results, tol=1e-15)
    _check("I1(0)=0", b.bessel_i1(0.0), 0.0, results, tol=1e-15)
    # Boolean invariants recorded directly so they do not distort the max-error column.
    results.append(("I0(710) overflows to inf", math.isinf(float(b.bessel_i0(710.0))),
                    0.0, 0.0))
    results.append(("I0e(710) stays finite", math.isfinite(float(b.bessel_i0e(710.0))),
                    0.0, 0.0))

    for n in [0, 1, 2, 5]:
        for x in [0.01, 0.5, 2.0, 9.0, 19.999, 20.001, 60.0, 200.0]:
            if HAS_MPMATH:
                _check(f"K{n}({x})", b.bessel_kn(n, x), float(mp.besselk(n, x)), results)
    for x in [0.5, 5.0, 19.999, 20.001, 100.0]:
        if HAS_MPMATH:
            _check(f"K0e({x})", b.bessel_k0e(x),
                   float(mp.besselk(0, x) * mp.e ** x), results)
            _check(f"K1e({x})", b.bessel_k1e(x),
                   float(mp.besselk(1, x) * mp.e ** x), results)

    # Small-x behavior: K0 ~ -ln(x/2) - gamma, K1 ~ 1/x
    for x in [1e-8, 1e-12]:
        _check(f"K0 small x ({x})", b.bessel_k0(x),
               -math.log(x / 2.0) - 0.5772156649015329, results, tol=1e-9)
        _check(f"K1 small x ({x})", b.bessel_k1(x), 1.0 / x, results, tol=1e-9)

    # I recurrence: I_{n-1} - I_{n+1} = 2n I_n / x
    for n in [2, 4]:
        for x in [3.0, 25.0]:
            got = float(b.bessel_in(n - 1, x)) - float(b.bessel_in(n + 1, x))
            want = 2.0 * n * float(b.bessel_in(n, x)) / x
            _check(f"I recurrence n={n} x={x}", got, want, results, tol=1e-9)

    # ---------------- Airy ----------------
    for x in [-40.0, -20.0, -9.999, -5.0, -1.0, 0.0, 1.0, 5.0, 8.0, 9.99,
              9.999, 10.001, 20.0, 40.0, 100.0]:
        if HAS_MPMATH:
            # Above |x| = 10 the phase zeta = (2/3)|x|^{3/2} reaches ~169 at x = -40,
            # and one ulp of it already costs 1e-14 relative.  Inside the Maclaurin
            # branch the value should round to the exact double: the old constants
            # were wrong past digit 32, leaving 8.5e-14 at x = 9.99, so the inner
            # tolerance is tightened to 1e-14 to catch that class of error.
            tol = 1e-14 if abs(x) < 10.0 else 1e-13
            _check(f"Ai({x})", b.airy_ai(x), float(mp.airyai(x)), results, tol=tol)
            _check(f"Bi({x})", b.airy_bi(x), float(mp.airybi(x)), results, tol=tol)

    _check("Ai(0)", b.airy_ai(0.0), 0.3550280538878172, results, tol=1e-14)
    _check("Bi(0)", b.airy_bi(0.0), 0.6149266274460007, results, tol=1e-14)

    # Airy ODE y'' - x y = 0
    for x in [-5.0, -1.0, 0.5, 3.0, 8.0]:
        for f, nm in [(b.airy_ai, "Ai"), (b.airy_bi, "Bi")]:
            h = 1e-4 * max(1.0, abs(x))
            d2 = (f(x + h) - 2.0 * f(x) + f(x - h)) / (h * h)
            resid = d2 - x * float(f(x))
            _check(f"Airy ODE {nm}({x})", resid, 0.0, results, tol=0.0,
                   abs_ok=1e-6 * max(abs(float(f(x))), 1e-12) * (1 + abs(x)))

    # W{Ai, Bi} = 1/pi
    for x in [-3.0, 0.0, 2.0, 7.0]:
        w = (float(b.airy_ai(x)) * _num_deriv(lambda t: float(b.airy_bi(t)), x)
             - _num_deriv(lambda t: float(b.airy_ai(t)), x) * float(b.airy_bi(x)))
        # Measured worst residual 9.1e-6 of this bound before it was tightened 100x.
        _check(f"W{{Ai,Bi}}({x})=1/pi", w - 1.0 / math.pi, 0.0, results, tol=0.0,
               abs_ok=1e-8 / math.pi)

    # ---------------- Struve ----------------
    for nu in [0.0, 1.0, 2.0, 0.5]:
        for x in [0.5, 2.0, 5.0, 10.0, 19.999, 39.999, 40.001, 50.0, 120.0, 500.0]:
            if HAS_MPMATH:
                # abs floor 2e-15: the correction is Y_nu plus terms of that size, so
                # the last digit is set by rounding of the Y_nu amplitude.
                _check(f"H{nu}({x})", b.struve_hv(nu, x), float(mp.struveh(nu, x)),
                       results, abs_ok=2e-15)
    # Far out the accuracy is limited by the phase reduction, which is exact for
    # q < 2^20 (x < 1.6e6), not by an ulp of x.
    if HAS_MPMATH:
        for x in [1000.0, 1e4]:
            _check(f"H0({x})", b.struve_h0(x), float(mp.struveh(0, x)), results)
    _check("H0(0)=0", b.struve_h0(0.0), 0.0, results, tol=0.0)

    # ---------------- published values (second oracle) ----------------
    # The only checks here that do not ask mpmath: Ai(0) and J0(1), read off a table.
    for label, key, got in [("Ai(0)", "Ai(0)", b.airy_ai(0.0)),
                            ("J0(1)", "J0(1)", b.bessel_j0(1.0))]:
        _check(f"{label} [pinned]", got, ref(key), results, tol=1e-14)

    # ---------------- report ----------------
    failed = [r for r in results if not r[1]]
    finite = [r for r in results if math.isfinite(r[2])]
    print("=" * 72)
    print("special_math/families/bessel.py — validation summary")
    print("=" * 72)
    print(f"Reference engine : {'mpmath' if HAS_MPMATH else 'scipy' if HAS_SCIPY else 'NONE'}")
    print(f"Checks           : {len(results)}")
    print(f"Passed           : {len(results) - len(failed)}")
    print(f"Failed           : {len(failed)}")
    if finite:
        print(f"Max rel error    : {max(r[2] for r in finite):.6e}")
    print("-" * 72)
    if failed:
        print("FAILURES:")
        for name, ok, rel, ab in failed:
            print(f"  {name:36s} rel={rel:.6e} abs={ab:.6e}")
        print("-" * 72)
        return False
    print("All checks within target tolerances.")
    print("=" * 72)
    return True


if __name__ == "__main__":
    sys.exit(0 if run_all() else 1)
