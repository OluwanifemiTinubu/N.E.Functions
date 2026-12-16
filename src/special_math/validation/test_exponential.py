"""
special_math/validation/test_exponential.py
Family 2 validation against scipy / mpmath.

Covers the monograph regime switch points (x = 2.0 for Ei, the asymptotic
takeover points for Si/Ci and Fresnel), the exact identities
Ei(-x) = -E1(x), li(x) = Ei(ln x), and the limits Si(inf) = pi/2,
C(inf) = S(inf) = sqrt(pi/8).
"""
from __future__ import annotations

import math
import sys

import numpy as np

try:
    import scipy.special as sp
    HAS_SCIPY = True
except Exception:
    HAS_SCIPY = False
    sp = None

try:
    import mpmath as mp
    mp.mp.dps = 60
    HAS_MPMATH = True
except Exception:
    HAS_MPMATH = False
    mp = None

from special_math.families import exponential as ex
from special_math.validation.reference_values import ref

_EPS = np.finfo(np.float64).eps
REL_TOL = 50.0 * _EPS


def _rel(a, b):
    return abs(a - b) / max(abs(a), abs(b), 1e-300)


def _check(name, got, want, results, tol=REL_TOL, abs_ok=None):
    got = float(got)
    want = float(want)
    if math.isnan(want) or math.isinf(want):
        if math.isinf(want) and math.isinf(got):
            results.append((name, True, 0.0, 0.0))
        return
    abserr = abs(got - want)
    relerr = _rel(got, want)
    if abs_ok is not None and abserr <= abs_ok:
        results.append((name, True, relerr, abserr))
        return
    results.append((name, relerr <= tol, relerr, abserr))


def _mp_ei(x):
    return float(mp.ei(mp.mpf(x)))


def run_all():
    results = []

    # ---- Ei, both regimes and the x = 2.0 switch ----
    # 0.3725 and 0.373 sit on the zero of Ei, where the float series loses relative
    # digits and `ei` hands off to the Decimal series.
    ei_points = [0.01, 0.1, 0.3725, 0.373, 0.5, 1.0, 1.5, 1.999, 2.0, 2.001, 3.0,
                 5.0, 10.0, 20.0, 49.0, 50.0, 50.1, 100.0, 300.0, 700.0]
    for x in ei_points:
        if HAS_MPMATH:
            _check(f"ei({x})", ex.ei(x), _mp_ei(x), results)
        elif HAS_SCIPY:
            _check(f"ei({x})", ex.ei(x), float(sp.expi(x)), results)

    # Ei(0) = -inf and the negative-argument reflection
    results.append(("ei(0)=-inf", math.isinf(float(ex.ei(0.0))), 0.0, 0.0))
    for x in [0.5, 2.0, 10.0, 60.0]:
        _check(f"ei(-{x})=-e1({x})", ex.ei(-x), -ex.e1(x), results, tol=1e-15)

    # ---- E1 across its regimes ----
    # 0.25 probes the float64 series (x <= 0.5), 6.25 the continued fraction
    # (x >= 5, its worst point on a 0.25 sweep: 9.8e-16), 2.0 and 4.9 the Decimal
    # series that still covers [0.5, 5).
    for x in [0.01, 0.1, 0.25, 0.5, 1.0, 2.0, 4.9, 5.0, 6.25, 10.0, 40.0, 60.0, 200.0]:
        if HAS_MPMATH:
            _check(f"e1({x})", ex.e1(x), float(mp.e1(mp.mpf(x))), results)
        elif HAS_SCIPY:
            _check(f"e1({x})", ex.e1(x), float(sp.exp1(x)), results)

    # ---- li / Li ----
    for x in [0.5, 0.9, 1.5, 2.0, 10.0, 100.0, 1000.0]:
        if HAS_MPMATH:
            _check(f"li({x})", ex.li(x), float(mp.li(mp.mpf(x))), results)
    _check("Li(10)=li(10)-li(2)", ex.Li(10.0), ex.li(10.0) - ex.li(2.0), results, tol=0.0)

    # ---- Si / Ci ----
    si_points = [0.0, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 14.9, 15.0, 15.1,
                 20.0, 44.9, 45.0, 45.1, 50.0, 200.0]
    for x in si_points:
        if HAS_MPMATH:
            _check(f"si({x})", ex.si(x), float(mp.si(mp.mpf(x))), results)
        elif HAS_SCIPY:
            _check(f"si({x})", ex.si(x), float(sp.sici(x)[0]), results)

    for x in [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 14.9, 15.1, 20.0, 50.0, 200.0]:
        if HAS_MPMATH:
            _check(f"ci({x})", ex.ci(x), float(mp.ci(mp.mpf(x))), results)
        elif HAS_SCIPY:
            _check(f"ci({x})", ex.ci(x), float(sp.sici(x)[1]), results)

    # Si is odd, Ci even about the singularity (Ci is not odd; check Si only)
    for x in [0.7, 3.0, 20.0]:
        _check(f"si odd {x}", ex.si(-x), -ex.si(x), results, tol=0.0)

    # Si(x) -> pi/2 only as O(1/x), so a large-x value must be compared either to
    # the reference or against the 1/x envelope -- not to the bare limit.
    if HAS_MPMATH:
        _check("si(1e6)", ex.si(1e6), float(mp.si(mp.mpf(1e6))), results)
    else:
        # Envelope checks: the deviation is an absolute quantity, so it goes in the
        # absolute column (a value in the relative column would misstate max-rel).
        results.append(("si(1e6) near pi/2", abs(float(ex.si(1e6)) - math.pi / 2) < 1e-5,
                        0.0, abs(float(ex.si(1e6)) - math.pi / 2)))

    # ---- Fresnel (unnormalised) ----
    # scipy.special.fresnel is normalised: S_n(u) where u = sqrt(2/pi) x, and
    # S(x) = sqrt(pi/2) S_n(sqrt(2/pi) x).
    def ref_fresnel(x):
        u = x * math.sqrt(2.0 / math.pi)
        sn, cn = sp.fresnel(u)
        k = math.sqrt(math.pi / 2.0)
        return k * sn, k * cn

    # 6.9/7.0/7.1 pin the series/asymptotic switch.  The old switch at 18 left
    # 13..18 in a precision hole (fresnel_s(15) was off by 4e15); 15.0 now pins it.
    fr_points = [0.1, 0.5, 1.0, 2.0, 4.0, 6.9, 7.0, 7.1, 8.0, 11.9, 12.1, 15.0,
                 20.0, 50.0]
    if HAS_SCIPY:
        for x in fr_points:
            S, C = ref_fresnel(x)
            _check(f"fresnel_s({x})", ex.fresnel_s(x), S, results)
            _check(f"fresnel_c({x})", ex.fresnel_c(x), C, results)

    for x in [0.7, 3.0, 15.0]:
        _check(f"fresnel_s odd {x}", ex.fresnel_s(-x), -ex.fresnel_s(x), results, tol=0.0)

    # Limits: S(inf) = C(inf) = sqrt(pi/8), approached only as O(1/x), so the
    # large-x values are checked against that envelope rather than the bare limit.
    lim = math.sqrt(math.pi / 8.0)
    results.append(("fresnel_s(1e5) near sqrt(pi/8)",
                    abs(float(ex.fresnel_s(1e5)) - lim) < 2e-5,
                    0.0, abs(float(ex.fresnel_s(1e5)) - lim)))
    results.append(("fresnel_c(1e5) near sqrt(pi/8)",
                    abs(float(ex.fresnel_c(1e5)) - lim) < 2e-5,
                    0.0, abs(float(ex.fresnel_c(1e5)) - lim)))

    # ---- published values (second oracle) ----
    # The only check here that does not ask mpmath or scipy: Ei(1) from a table.
    _check("Ei(1) [pinned]", ex.ei(1.0), ref("Ei(1)"), results, tol=1e-14)

    # ---- report ----
    failed = [r for r in results if not r[1]]
    finite = [r for r in results if not math.isnan(r[2]) and not math.isinf(r[2])]
    print("=" * 72)
    print("special_math/families/exponential.py — validation summary")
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
            print(f"  {name:32s} rel={rel:.6e} abs={ab:.6e}")
        print("-" * 72)
        return False
    print("All checks within target tolerances.")
    print("=" * 72)
    return True


if __name__ == "__main__":
    sys.exit(0 if run_all() else 1)
