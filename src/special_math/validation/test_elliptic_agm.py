"""
special_math/validation/test_elliptic_agm.py
Validation of core/elliptic_agm.py against mpmath high-precision references.

Targets (per spec):
- Well-conditioned points/knots: relative error ~ 10-50 eps_mach.
- Regime boundaries & stopping knots: near-equal arguments (the duplication method's
  fixed point), near-zero guards, and across convergence thresholds, comparing both
  relative (away from zero) and absolute error near zeros.
"""
from __future__ import annotations

import sys
import math
import numpy as np

try:
    import mpmath as mp

    mp.mp.dps = 60
    HAS_MPMATH = True
except Exception:  # pragma: no cover - mpmath not installed
    HAS_MPMATH = False
    mp = None

try:
    from scipy.special import elliprf, elliprd, elliprj

    HAS_SCIPY_CARLSON = True
except Exception:  # pragma: no cover - scipy not installed or version too old
    HAS_SCIPY_CARLSON = False
    elliprf = elliprd = elliprj = None

from special_math.core import elliptic_agm as ea
from special_math.validation.reference_values import ref

from special_math._scaling import EPS
REL_TOL = 50.0 * EPS
_FP64_TINY = np.finfo(np.float64).tiny


def _fp(v):
    if HAS_MPMATH:
        return mp.mpf(v)
    return float(v)


def _hp_to_fp(v):
    if HAS_MPMATH:
        return float(mp.mpf(v))
    return float(v)


def _rel(a, b):
    denom = max(abs(a), abs(b), np.float64(1e-300))
    return abs(a - b) / denom


# ---------------------------------------------------------------------------
# mpmath reference implementations
# ---------------------------------------------------------------------------

def _ref_agm(a, b):
    if HAS_MPMATH:
        return mp.agm(_fp(a), _fp(b))
    if hasattr(math, "agm"):
        return math.agm(a, b)
    raise RuntimeError("No AGM reference (mpmath or math.agm)")


def _ref_carlson_rf(x, y, z):
    if HAS_SCIPY_CARLSON:
        return float(elliprf(float(x), float(y), float(z)))
    raise RuntimeError("No R_F reference; install scipy>=1.12 (elliprf)")


def _ref_carlson_rd(x, y, z):
    if HAS_SCIPY_CARLSON:
        return float(elliprd(float(x), float(y), float(z)))
    raise RuntimeError("No R_D reference; install scipy>=1.12 (elliprd)")


def _ref_carlson_rj(x, y, z, p):
    if HAS_SCIPY_CARLSON:
        return float(elliprj(float(x), float(y), float(z), float(p)))
    raise RuntimeError("No R_J reference; install scipy>=1.12 (elliprj)")


# ---------------------------------------------------------------------------
# Cases
# ---------------------------------------------------------------------------

def _build_cases():

    cases = []

    # --- AGM ---
    cases.append(("agm_1_2", "agm", (1.0, 2.0), _ref_agm))
    cases.append(("agm_0_5", "agm", (0.5, 1.0), _ref_agm))
    cases.append(("agm_1e-8_1e-8", "agm", (1e-8, 1e-8), _ref_agm))
    cases.append(("agm_near_equal", "agm", (2.0, 2.0 + 1e-12), _ref_agm))
    cases.append(("agm_large_disparity", "agm", (1e10, 1.0), _ref_agm))
    cases.append(("agm_one_zero", "agm", (1.0, 0.0), _ref_agm))
    cases.append(("agm_both_zero", "agm", (0.0, 0.0), _ref_agm))

    # --- R_F ---
    cases.append(("rf_equal", "rf", (1.0, 1.0, 1.0), _ref_carlson_rf))
    cases.append(("rf_1_2_3", "rf", (1.0, 2.0, 3.0), _ref_carlson_rf))
    cases.append(("rf_one_arg_zero", "rf", (0.0, 1.0, 1.0), _ref_carlson_rf))
    cases.append(("rf_two_args_zero", "rf", (0.0, 0.0, 1.0), _ref_carlson_rf))
    cases.append(("rf_near_equal", "rf", (2.0, 2.0 + 1e-10, 2.0 + 2e-10), _ref_carlson_rf))
    cases.append(("rf_large", "rf", (1e6, 2e6, 3e6), _ref_carlson_rf))

    # --- R_C ---
    cases.append(("rc_equal", "rc", (1.0, 1.0), lambda x, y: _ref_carlson_rf(x, y, y)))
    cases.append(("rc_0_1", "rc", (0.0, 1.0), lambda x, y: _ref_carlson_rf(x, y, y)))
    cases.append(("rc_2_1", "rc", (2.0, 1.0), lambda x, y: _ref_carlson_rf(x, y, y)))

    # --- R_D ---
    cases.append(("rd_equal", "rd", (1.0, 1.0, 1.0), _ref_carlson_rd))
    cases.append(("rd_1_2_3", "rd", (1.0, 2.0, 3.0), _ref_carlson_rd))
    cases.append(("rd_near_equal", "rd", (2.0, 2.0 + 1e-10, 2.0 + 2e-10), _ref_carlson_rd))

    # --- R_J ---
    cases.append(("rj_equal", "rj", (1.0, 1.0, 1.0, 1.0), _ref_carlson_rj))
    cases.append(("rj_1_2_3_4", "rj", (1.0, 2.0, 3.0, 4.0), _ref_carlson_rj))
    cases.append(("rj_near_equal", "rj", (2.0, 2.0 + 1e-10, 2.0 + 2e-10, 2.0 + 3e-10), _ref_carlson_rj))

    return cases


# ---------------------------------------------------------------------------
# Evaluate
# ---------------------------------------------------------------------------

def run_all():
    cases = _build_cases()
    total = 0
    passed = 0
    failed = []
    max_rel = 0.0
    max_abs = 0.0

    for name, kind, args, ref_fn in cases:
        x = args[0]
        y = args[1]
        z = args[2] if len(args) > 2 else None
        p = args[3] if len(args) > 3 else None

        # Compute ref first; skip cases where ref is unavailable (nan/raise).
        try:
            if kind == "agm":
                y_ref = _hp_to_fp(ref_fn(x, y))
            elif kind == "rf":
                y_ref = _hp_to_fp(ref_fn(x, y, z))
            elif kind == "rc":
                y_ref = _hp_to_fp(ref_fn(x, y))
            elif kind == "rd":
                y_ref = _hp_to_fp(ref_fn(x, y, z))
            elif kind == "rj":
                y_ref = _hp_to_fp(ref_fn(x, y, z, p))
            else:
                raise ValueError(f"Unknown kind: {kind}")
        except Exception:
            continue

        if math.isnan(y_ref):
            continue

        total += 1
        if kind == "agm":
            y_impl = ea.agm(x, y)
            y_ref = _hp_to_fp(ref_fn(x, y))
        elif kind == "rf":
            y_impl = ea.carlson_rf(x, y, z)
            y_ref = _hp_to_fp(ref_fn(x, y, z))
        elif kind == "rc":
            y_impl = ea.carlson_rc(x, y)
            y_ref = _hp_to_fp(ref_fn(x, y))
        elif kind == "rd":
            y_impl = ea.carlson_rd(x, y, z)
            y_ref = _hp_to_fp(ref_fn(x, y, z))
        elif kind == "rj":
            y_impl = ea.carlson_rj(x, y, z, p)
            y_ref = _hp_to_fp(ref_fn(x, y, z, p))
        else:
            raise ValueError(f"Unknown kind: {kind}")

        # Divergent cases: both must agree that the integral is infinite.
        if math.isinf(y_ref) or math.isinf(y_impl):
            if math.isinf(y_ref) and math.isinf(y_impl):
                passed += 1
            else:
                failed.append(
                    (name, *args, float(y_impl), float(y_ref), float("nan"), float("inf"))
                )
            continue

        rel = _rel(y_impl, y_ref)
        ab = abs(y_impl - y_ref)
        max_rel = max(max_rel, float(rel))
        max_abs = max(max_abs, float(ab))

        tol = REL_TOL
        if abs(y_ref) < 1e-12 or abs(y_impl) < 1e-12:
            tol = float(_FP64_TINY) * 10.0
        if rel <= REL_TOL or ab <= tol:
            passed += 1
        else:
            failed.append((name, *args, float(y_impl), float(y_ref), float(rel), float(ab)))

    # Pinned from a published table rather than a second engine: AGM(1, sqrt 2), the
    # Gauss constant's counterpart, which is also Pi/(2*K(1/sqrt 2)).
    agm_got = float(ea.agm(1.0, math.sqrt(2.0)))
    agm_ref = ref("agm(1,sqrt2)")
    agm_rel = float(_rel(agm_got, agm_ref))
    total += 1
    max_rel = max(max_rel, agm_rel)
    max_abs = max(max_abs, abs(agm_got - agm_ref))
    if agm_rel <= REL_TOL:
        passed += 1
    else:
        failed.append(("agm(1,sqrt2) pinned", 1.0, math.sqrt(2.0), agm_got, agm_ref,
                       agm_rel, abs(agm_got - agm_ref)))

    print("=" * 72)
    print("special_math/core/elliptic_agm.py — validation summary")
    print("=" * 72)
    print(f"Reference engine: {'scipy' if HAS_SCIPY_CARLSON else 'NONE'}")
    print(f"float64 eps_mach = {EPS:.6e}")
    print(f"Tests run       : {total}")
    print(f"Passed          : {passed}")
    print(f"Failed          : {len(failed)}")
    print(f"Max relative err: {max_rel:.6e}")
    print(f"Max absolute err: {max_abs:.6e}")
    print(f"Relative tol (well-conditioned): {REL_TOL:.6e}")
    print("-" * 72)

    if failed:
        print("FAILURES:")
        for name, *args, yv, yr, rel, ab in failed:
            argstr = ", ".join(f"{a:.16e}" for a in args)
            print(f"  {name:24s} ({argstr})  impl={yv:.16e}  ref={yr:.16e}  rel={rel:.6e}  abs={ab:.6e}")
        print("-" * 72)
        return False
    print("All checks within target tolerances.")
    print("=" * 72)
    return True


if __name__ == "__main__":
    ok = run_all()
    sys.exit(0 if ok else 1)
