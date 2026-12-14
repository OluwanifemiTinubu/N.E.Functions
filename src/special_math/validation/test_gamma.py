"""
special_math/validation/test_gamma.py
Family 3 validation against mpmath (primary) and scipy.

Covers the monograph's switch points: incomplete gamma at x = s + 1 and the
regularized incomplete beta crossover at x = (a+1)/(a+b+2), plus the identities
gamma(s,x) + Gamma(s,x) = Gamma(s) and I_x(a,b) = 1 - I_{1-x}(b,a).
"""
from __future__ import annotations

import math
import sys

import numpy as np

try:
    import mpmath as mp
    mp.mp.dps = 60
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

from special_math.families import gamma as gm
from special_math.validation.reference_values import ref

_EPS = np.finfo(np.float64).eps
REL_TOL = 50.0 * _EPS


def _rel(a, b):
    return abs(a - b) / max(abs(a), abs(b), 1e-300)


def _check(name, got, want, results, tol=REL_TOL, abs_ok=None):
    got = float(got)
    want = float(want)
    if math.isnan(want) or math.isinf(want):
        return
    relerr = _rel(got, want)
    abserr = abs(got - want)
    if abs_ok is not None and abserr <= abs_ok:
        results.append((name, True, relerr, abserr))
        return
    results.append((name, relerr <= tol, relerr, abserr))


def run_all():
    results = []

    # ---------------- gamma / log_gamma ----------------
    for z in [0.1, 0.5, 1.0, 1.5, 2.5, 5.0, 7.3, 12.0, 50.0, 100.0, 171.0, 171.6, 300.0]:
        if HAS_MPMATH:
            _check(f"log_gamma({z})", gm.log_gamma(z), float(mp.loggamma(mp.mpf(z))), results)
    for z in [0.5, 1.0, 1.5, 2.5, 5.0, 7.3, 20.0, 100.0]:
        if HAS_MPMATH:
            _check(f"gamma({z})", gm.gamma(z), float(mp.gamma(mp.mpf(z))), results)
    # Beyond Gamma ~ 1e43 the value is obtained as exp(log Gamma); log Gamma ~ 707 at
    # z = 170, so float64 rounding in log Gamma shows up amplified in the result at
    # the 1e-13 level.  This is the documented cost of the log-space strategy that
    # the monograph prescribes to avoid overflow, so the bound is relaxed here.
    for z in [150.0, 170.0]:
        if HAS_MPMATH:
            _check(f"gamma({z}) [log-space]", gm.gamma(z),
                   float(mp.gamma(mp.mpf(z))), results, tol=1e-12)
    # Reflection-zone values
    for z in [-0.5, -1.5, 0.25, -2.25]:
        if HAS_MPMATH:
            _check(f"gamma({z})", gm.gamma(z), float(mp.gamma(mp.mpf(z))), results)
    # Overflow past 171.6
    results.append(("gamma(200)=inf", math.isinf(float(gm.gamma(200.0))), 0.0, 0.0))
    _check("log_gamma(200) finite", gm.log_gamma(200.0),
           float(mp.loggamma(mp.mpf(200.0))) if HAS_MPMATH else 857.9, results)
    # Recurrence Gamma(z+1) = z Gamma(z)
    for z in [0.7, 3.3, 11.5]:
        _check(f"recurrence z={z}", gm.gamma(z + 1.0), z * float(gm.gamma(z)), results, tol=1e-14)

    # ---------------- digamma ----------------
    # psi is evaluated by recurrence + asymptotic series, so a psi value of O(0.03)
    # comes from subtracting O(3) quantities: ~2 digits of cancellation are inherent,
    # hence the absolute tolerance alongside the relative one.
    for z in [0.1, 0.5, 1.0, 1.5, 2.5, 4.0, 10.0, 50.0, 200.0]:
        if HAS_MPMATH:
            _check(f"digamma({z})", gm.digamma(z), float(mp.digamma(mp.mpf(z))),
                   results, abs_ok=1e-14)
    for z in [-0.5, -1.5, 0.3]:
        if HAS_MPMATH:
            _check(f"digamma({z})", gm.digamma(z), float(mp.digamma(mp.mpf(z))),
                   results, abs_ok=1e-14)
    # psi(z+1) = psi(z) + 1/z
    for z in [0.8, 2.2, 7.7]:
        _check(f"digamma recurrence {z}", gm.digamma(z + 1.0),
               float(gm.digamma(z)) + 1.0 / z, results, tol=1e-13)

    # ---------------- incomplete gamma: switch at x = s + 1 ----------------
    for s in [0.5, 1.0, 2.5, 10.0]:
        for x in [0.01, 0.5 * s, s, s + 1.0 - 1e-9, s + 1.0, s + 1.0 + 1e-9, 3 * (s + 1)]:
            if x <= 0.0:
                continue
            if HAS_MPMATH:
                low = float(mp.gammainc(mp.mpf(s), 0, mp.mpf(x)))
                up = float(mp.gammainc(mp.mpf(s), mp.mpf(x), mp.inf))
                _check(f"gammainc_lower({s},{x})", gm.gammainc_lower(s, x), low, results)
                _check(f"gammainc_upper({s},{x})", gm.gammainc_upper(s, x), up, results)

    # gamma(s,x) + Gamma(s,x) = Gamma(s)
    for s, x in [(1.0, 0.7), (2.5, 4.0), (10.0, 5.0), (10.0, 20.0), (0.3, 2.0)]:
        total = float(gm.gammainc_lower(s, x)) + float(gm.gammainc_upper(s, x))
        _check(f"gamma+Gamma=Gamma s={s},x={x}", total, float(gm.gamma(s)), results, tol=1e-13)

    # P + Q = 1
    for s, x in [(1.5, 0.4), (3.0, 6.0)]:
        _check(f"P+Q=1 s={s},x={x}",
               float(gm.gammainc_p(s, x)) + float(gm.gammainc_q(s, x)), 1.0,
               results, tol=1e-13)

    # Special cases
    _check("gammainc_lower(s,0)=0", gm.gammainc_lower(2.0, 0.0), 0.0, results)

    # ---------------- beta ----------------
    for a, b in [(0.5, 0.5), (1.0, 1.0), (2.0, 3.0), (5.0, 2.0), (10.0, 0.7)]:
        if HAS_MPMATH:
            _check(f"log_beta({a},{b})", gm.log_beta(a, b),
                   float(mp.log(mp.beta(mp.mpf(a), mp.mpf(b)))), results)
            _check(f"beta({a},{b})", gm.beta(a, b),
                   float(mp.beta(mp.mpf(a), mp.mpf(b))), results)

    # Incomplete beta across the crossover x = (a+1)/(a+b+2)
    for a, b in [(2.0, 3.0), (0.5, 0.5), (5.0, 2.0), (1.0, 1.0), (0.3, 4.0)]:
        xc = (a + 1.0) / (a + b + 2.0)
        for x in [0.01, 0.2, max(xc - 1e-9, 1e-6), xc, min(xc + 1e-9, 0.999999), 0.8, 0.99]:
            if HAS_MPMATH:
                _check(f"betainc({a},{b},{x:.4f})", gm.betainc(a, b, x),
                       float(mp.betainc(a, b, 0, mp.mpf(x), 1)), results)
            elif HAS_SCIPY:
                _check(f"betainc({a},{b},{x:.4f})", gm.betainc(a, b, x),
                       float(sp.betainc(a, b, x)), results)

    # Symmetry I_x(a,b) = 1 - I_{1-x}(b,a)
    for a, b, x in [(2.0, 5.0, 0.3), (0.5, 0.5, 0.7), (3.0, 0.8, 0.45)]:
        _check(f"beta symmetry ({a},{b},{x})", gm.betainc(a, b, x),
               1.0 - float(gm.betainc(b, a, 1.0 - x)), results, tol=1e-13)

    # Edges
    _check("betainc x=0", gm.betainc(2.0, 3.0, 0.0), 0.0, results)
    _check("betainc x=1", gm.betainc(2.0, 3.0, 1.0), 1.0, results)
    # I_x(1,1) = x
    for x in [0.05, 0.5, 0.95]:
        _check(f"betainc(1,1,{x})=x", gm.betainc(1.0, 1.0, x), x, results, tol=1e-14)

    # ---------------- published values (second oracle) ----------------
    # The only checks here that do not ask mpmath: Gamma(1/3), Gamma(1/4) and
    # psi(1) = -gamma, read off a table rather than recomputed by a second engine.
    for label, key, got in [("gamma(1/3)", "gamma(1/3)", gm.gamma(1.0 / 3.0)),
                            ("gamma(1/4)", "gamma(1/4)", gm.gamma(0.25)),
                            ("digamma(1) = -gamma", "euler_gamma",
                             -float(gm.digamma(1.0)))]:
        _check(f"{label} [pinned]", got, ref(key), results, tol=1e-14)

    # ---------------- report ----------------
    failed = [r for r in results if not r[1]]
    print("=" * 72)
    print("special_math/families/gamma.py — validation summary")
    print("=" * 72)
    print(f"Reference engine : {'mpmath' if HAS_MPMATH else 'scipy' if HAS_SCIPY else 'NONE'}")
    print(f"Checks           : {len(results)}")
    print(f"Passed           : {len(results) - len(failed)}")
    print(f"Failed           : {len(failed)}")
    if results:
        print(f"Max rel error    : {max(r[2] for r in results):.6e}")
    print("-" * 72)
    if failed:
        print("FAILURES:")
        for name, ok, rel, ab in failed:
            print(f"  {name:34s} rel={rel:.6e} abs={ab:.6e}")
        print("-" * 72)
        return False
    print("All checks within target tolerances.")
    print("=" * 72)
    return True


if __name__ == "__main__":
    sys.exit(0 if run_all() else 1)
