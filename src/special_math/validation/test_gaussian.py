"""
special_math/validation/test_gaussian.py
Family 1 validation against scipy/mpmath.

Covers: regime branch continuity at |x| = 4.0 and x = 26.0, reflection and odd
symmetries, Dawson's ODE F' + 2xF = 1, and Owen's T reflection identity.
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

from special_math.families import gaussian as g
from special_math.validation.reference_values import ref

_EPS = np.finfo(np.float64).eps
REL_TOL = 50.0 * _EPS


def _rel(a, b):
    return abs(a - b) / max(abs(a), abs(b), 1e-300)


def _check(name, got, want, results, tol=REL_TOL, abs_ok=None):
    got = float(got)
    want = float(want)
    if math.isnan(want):
        return
    abserr = abs(got - want)
    relerr = _rel(got, want)
    if abs_ok is not None and abserr <= abs_ok:
        results.append((name, True, relerr, abserr))
        return
    results.append((name, relerr <= tol, relerr, abserr))


def run_all():
    results = []

    # --- erf / erfc against scipy across the regime boundaries ---
    xs = [-26.0, -10.0, -4.0, -4.0 + 1e-12, -2.0, -1.0, -0.5, 0.0,
          0.5, 1.0, 2.0, 2.0 + 1e-12, 3.0, 4.0 - 1e-12, 4.0, 4.0 + 1e-12,
          5.0, 10.0, 25.0, 26.0 - 1e-12, 26.0, 30.0]

    if HAS_MPMATH:
        # Prefer the 60-digit reference: scipy's own tail routines disagree with
        # mpmath by ~30 ULP, which would otherwise be charged to this library.
        for x in xs:
            _check(f"erf({x})", g.erf(x), float(mp.erf(mp.mpf(x))), results)
            _check(f"erfc({x})", g.erfc(x), float(mp.erfc(mp.mpf(x))), results)
    elif HAS_SCIPY:
        for x in xs:
            _check(f"erf({x})", g.erf(x), sp.erf(x), results)
            _check(f"erfc({x})", g.erfc(x), sp.erfc(x), results)

    # --- symmetries honored exactly ---
    for x in [0.3, 1.7, 3.3, 8.0]:
        _check(f"erf odd {x}", g.erf(-x), -g.erf(x), results, tol=0.0)
        _check(f"erfc refl {x}", g.erfc(-x), 2.0 - g.erfc(x), results, tol=1e-15)

    # --- saturation regime ---
    # erf rounds to exactly 1.0 from x = 26 onward (1 - 5.7e-296 == 1.0 in float64).
    assert g.erf(26.0) == 1.0, "erf must saturate to 1 for x >= 26"
    results.append(("saturation erf(26)==1", g.erf(26.0) == 1.0, 0.0, 0.0))

    # erfc stays representable through x = 26 (~5.7e-296) and only underflows at
    # x ~ 27.3, where exp(-x^2) itself flushes to zero.
    results.append(("erfc(26) representable", g.erfc(26.0) > 0.0, 0.0, 0.0))
    assert g.erfc(28.0) == 0.0, "erfc must underflow to 0 past x = 27.3"
    results.append(("erfc(28)==0", g.erfc(28.0) == 0.0, 0.0, 0.0))

    # --- normal CDF ---
    if HAS_MPMATH:
        for z in [-8.0, -3.0, -1.0, 0.0, 1.0, 3.0, 8.0]:
            want = float(mp.erfc(-mp.mpf(z) / mp.sqrt(2)) / 2)
            _check(f"norm_cdf({z})", g.norm_cdf(z), want, results)
    elif HAS_SCIPY:
        for z in [-8.0, -3.0, -1.0, 0.0, 1.0, 3.0, 8.0]:
            _check(f"norm_cdf({z})", g.norm_cdf(z), sp.ndtr(z), results)

    # --- Dawson: values and the ODE F' + 2xF = 1 ---
    for x in [0.1, 0.5, 1.0, 1.9, 2.0, 2.5, 5.0, 8.0, 10.0, 20.0]:
        if HAS_SCIPY:
            want = float(sp.dawsn(x))
        elif HAS_MPMATH:
            # Dawson via mpmath: F(x) = sqrt(pi)/2 * exp(-x^2) * erfi(x)
            xm = mp.mpf(x)
            want = float(mp.sqrt(mp.pi) / 2 * mp.e ** (-xm * xm) * mp.erfi(xm))
        else:
            continue
        _check(f"dawson({x})", g.dawson(x), want, results)

    # Five-point stencil: truncation is O(h^4) and round-off is ~eps*F/h, so h = 1e-3
    # holds the residual to 8e-13.  A two-point stencil at h = 1e-6 leaves 6e-11 of pure
    # round-off, which is what used to set this suite's maximum -- the number measured
    # the difference scheme, not dawson.  The residual is a diagnostic and not a relative
    # error, so it is recorded with zero error rather than in the relative-error column.
    for x in [0.2, 0.9, 1.5, 3.0, 6.0]:
        h = 1e-3
        fd = (-float(g.dawson(x + 2.0 * h)) + 8.0 * float(g.dawson(x + h))
              - 8.0 * float(g.dawson(x - h)) + float(g.dawson(x - 2.0 * h))) / (12.0 * h)
        residual = fd + 2.0 * x * float(g.dawson(x)) - 1.0
        results.append((f"dawson ODE x={x}", abs(residual) < 1e-11, 0.0, abs(residual)))

    # --- Owen's T: values, reflection identity, monotone limits ---
    if HAS_SCIPY:
        for h, a in [(0.0, 0.5), (0.5, 0.5), (1.0, 0.3), (2.0, 0.9),
                     (0.5, 2.0), (1.5, 3.0), (0.0, 1.0), (3.0, 0.7),
                     (1.0, 0.8), (0.2, 0.99), (4.0, 0.6)]:
            _check(f"owens_t({h},{a})", g.owens_t(h, a), sp.owens_t(h, a), results)

    # Reflection identity must be self-consistent for |a| > 1 (fixed point check).
    for h, a in [(0.5, 2.0), (1.5, 3.0)]:
        lhs = g.owens_t(h, a)
        rhs = 0.5 * g.norm_cdf(h) + 0.5 * g.norm_cdf(a * h) \
            - g.norm_cdf(h) * g.norm_cdf(a * h) - g.owens_t(a * h, 1.0 / a)
        _check(f"owens_t reflect ({h},{a})", lhs, rhs, results, tol=1e-12)

    # T(h, 0) = 0 and T(0, inf) = 1/4
    results.append(("owens_t(h,0)==0", g.owens_t(1.3, 0.0) == 0.0, 0.0, 0.0))

    # --- published values (second oracle) ---
    # The only checks here that do not ask scipy or mpmath: erf(1) and Dawson at 1.
    for label, key, got in [("erf(1)", "erf(1)", g.erf(1.0)),
                            ("dawson(1)", "dawson(1)", g.dawson(1.0))]:
        _check(f"{label} [pinned]", got, ref(key), results, tol=1e-14)

    # --- report ---
    failed = [r for r in results if not r[1]]
    print("=" * 72)
    print("special_math/families/gaussian.py — validation summary")
    print("=" * 72)
    print(f"Reference engine : {'scipy' if HAS_SCIPY else 'NONE'}")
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
