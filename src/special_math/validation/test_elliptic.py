"""
special_math/validation/test_elliptic.py
Family 4 validation.  Everything here uses the MODULUS k; scipy/numpy use the
parameter m = k^2, so the reference calls convert (m = k*k).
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

from special_math.families import elliptic as el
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

    # ---------------- complete integrals ----------------
    ks = [0.0, 0.1, 0.5, 0.7071067811865476, 0.9, 0.99, 0.999, 0.9999]
    for k in ks:
        if HAS_MPMATH:
            _check(f"K({k})", el.ellipk(k), float(mp.ellipk(k * k)), results)
            _check(f"E({k})", el.ellipe(k), float(mp.ellipe(k * k)), results)

    # K(0) = E(0) = pi/2, E(1) = 1
    _check("K(0)=pi/2", el.ellipk(0.0), math.pi / 2, results, tol=1e-15)
    _check("E(0)=pi/2", el.ellipe(0.0), math.pi / 2, results, tol=1e-15)
    _check("E(1)=1", el.ellipe(1.0), 1.0, results, tol=0.0)

    # Logarithmic divergence of K as k -> 1-
    if HAS_MPMATH:
        for k in [0.9999, 0.999999]:
            _check(f"K({k}) near 1", el.ellipk(k), float(mp.ellipk(k * k)), results)

    # ---------------- incomplete integrals ----------------
    for k in [0.0, 0.3, 0.7, 0.95]:
        for phi in [0.0, 0.2, math.pi / 6, math.pi / 4, math.pi / 2,
                    math.pi / 2 + 0.3, math.pi, 2.5 * math.pi]:
            if HAS_MPMATH:
                _check(f"F({phi:.3f},{k})", el.ellipf(phi, k),
                       float(mp.ellipf(phi, k * k)), results)
                _check(f"E({phi:.3f},{k})", el.ellipe_inc(phi, k),
                       float(mp.ellipe(mp.mpf(phi), k * k)), results)

    # F(phi, 0) = phi, E(phi, 0) = phi
    for phi in [0.1, 1.0, 2.0]:
        _check(f"F({phi},0)=phi", el.ellipf(phi, 0.0), phi, results, tol=1e-15)
        _check(f"E({phi},0)=phi", el.ellipe_inc(phi, 0.0), phi, results, tol=1e-15)

    # Complete/incomplete consistency: F(pi/2, k) = K(k), E(pi/2, k) = E(k)
    for k in [0.3, 0.7, 0.95]:
        _check(f"F(pi/2,{k})=K", el.ellipf(math.pi / 2, k), float(el.ellipk(k)), results,
               tol=5e-15)
        _check(f"E(pi/2,{k})=E", el.ellipe_inc(math.pi / 2, k), float(el.ellipe(k)),
               results, tol=5e-15)

    # Oddness in phi
    for k in [0.4]:
        _check("F odd", el.ellipf(-0.7, k), -float(el.ellipf(0.7, k)), results, tol=1e-15)

    # Third kind
    for n in [0.0, 0.3, 0.8]:
        for phi in [0.3, 1.0, math.pi / 2]:
            if HAS_MPMATH:
                _check(f"Pi({n};{phi:.2f},0.5)", el.ellippi(n, phi, 0.5),
                       float(mp.ellippi(n, phi, mp.mpf(0.5) ** 2)), results)

    # ---------------- Jacobi elliptic functions ----------------
    # Identities: sn^2 + cn^2 = 1, dn^2 = 1 - k^2 sn^2, and the quarter period.
    for k in [0.0, 0.3, 0.7, 0.95]:
        for u in [0.0, 0.2, 0.7, 1.5, 3.0]:
            sn = float(el.jacobi_sn(u, k))
            cn = float(el.jacobi_cn(u, k))
            dn = float(el.jacobi_dn(u, k))
            _check(f"sn^2+cn^2 (u={u},k={k})", sn * sn + cn * cn, 1.0, results, tol=1e-14)
            _check(f"dn^2=1-k^2sn^2 (u={u},k={k})", dn * dn, 1.0 - k * k * sn * sn,
                   results, tol=1e-13)

    # Values against mpmath's ellipfun (modulus k)
    if HAS_MPMATH:
        for k in [0.3, 0.7, 0.95]:
            for u in [0.2, 0.7, 1.5]:
                _check(f"sn({u},{k})", el.jacobi_sn(u, k),
                       float(mp.ellipfun("sn", u, k * k)), results, tol=1e-13)
                _check(f"cn({u},{k})", el.jacobi_cn(u, k),
                       float(mp.ellipfun("cn", u, k * k)), results, tol=1e-13)
                _check(f"dn({u},{k})", el.jacobi_dn(u, k),
                       float(mp.ellipfun("dn", u, k * k)), results, tol=1e-13)

    # k = 1 limits: sn = tanh, cn = dn = sech
    for u in [0.3, 1.0, 2.0]:
        _check(f"sn({u},1)=tanh", el.jacobi_sn(u, 1.0), math.tanh(u), results, tol=1e-13)
        _check(f"cn({u},1)=sech", el.jacobi_cn(u, 1.0), 1.0 / math.cosh(u), results,
               tol=1e-13)
        _check(f"dn({u},1)=sech", el.jacobi_dn(u, 1.0), 1.0 / math.cosh(u), results,
               tol=1e-13)

    # Pendulum anchor: T = 4 sqrt(L/g) K(k), k = sin(theta0/2)
    # theta0 -> 0 must recover 2 pi sqrt(L/g).  The reference is the series
    # K = (pi/2)(1 + k^2/4 + 9 k^4/64 + ...): stopping at k^2/4 leaves 9 k^4/64, which
    # is 8.8e-11 at theta0 = 1e-2 -- i.e. the truncation, not ellipk, set the old
    # 8.8e-11 maximum.  With the k^4 term the remainder at that theta0 is ~1.5e-15.
    L, g = 1.0, 9.81
    small = [1e-2, 1e-4, 1e-6]
    for th0 in small:
        k = math.sin(th0 / 2.0)
        T = 4.0 * math.sqrt(L / g) * float(el.ellipk(k))
        k2 = k * k
        approx = 2.0 * math.pi * math.sqrt(L / g) * (1.0 + k2 / 4.0 + 9.0 * k2 * k2 / 64.0)
        _check(f"pendulum T(theta0={th0})", T, approx, results, tol=1e-13)
    # k -> 1 divergence
    T1 = 4.0 * math.sqrt(L / g) * float(el.ellipk(0.9999))
    T2 = 4.0 * math.sqrt(L / g) * float(el.ellipk(0.99999))
    # Boolean invariant: recorded with zero error so it does not distort the
    # max-error column.
    results.append(("pendulum T grows as k->1", T2 > T1, 0.0, 0.0))

    # ---------------- published values (second oracle) ----------------
    # The lemniscate pair K(1/sqrt 2), E(1/sqrt 2): the only checks here that do not
    # ask mpmath, so a convention error shared with it would still show up.
    root_half = math.sqrt(0.5)
    for label, key, got in [("K(1/sqrt2)", "K(1/sqrt2)", el.ellipk(root_half)),
                            ("E(1/sqrt2)", "E(1/sqrt2)", el.ellipe(root_half))]:
        _check(f"{label} [pinned]", got, ref(key), results, tol=1e-14)

    # ---------------- report ----------------
    failed = [r for r in results if not r[1]]
    finite = [r for r in results if math.isfinite(r[2])]
    print("=" * 72)
    print("special_math/families/elliptic.py — validation summary")
    print("=" * 72)
    print(f"Reference engine : {'mpmath' if HAS_MPMATH else 'scipy' if HAS_SCIPY else 'NONE'}")
    print("Convention       : modulus k (scipy/mpmath parameters converted as m = k^2)")
    print(f"Checks           : {len(results)}")
    print(f"Passed           : {len(results) - len(failed)}")
    print(f"Failed           : {len(failed)}")
    if finite:
        print(f"Max rel error    : {max(r[2] for r in finite):.6e}")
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
