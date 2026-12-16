"""
special_math/validation/test_polynomials.py
Validation of core/polynomials.py against mpmath high-precision references.

Targets (per spec):
- Well-conditioned points/knots: relative error ~ 10-50 eps_mach (2e-15 .. 1e-14).
- Regime boundaries & stopping knots: test u = ±1, near cancellations, interval endpoints,
  across degree/stopping thresholds, comparing both relative and absolute error so
  underflow/cancellation near zeros doesn't create false failures.

Run:
    python special_math/validation/test_polynomials.py
(or embed in pytest; this file is also runnable standalone and prints a summary.)
"""

from __future__ import annotations

import math
import sys
import numpy as np

# High-precision reference engine: prefer mpmath if available, else scipy+mpmath fallback.
try:
    import mpmath as mp

    mp.mp.dps = 60  # 60 digits of working precision for reference

    def _mpcheb(u, coeffs_mp):
        """Reference sum_{k} a_k T_k(u) using mpmath T_k."""
        s = mp.mpf("0")
        for k, a in enumerate(coeffs_mp):
            s += a * mp.chebint(1, 0, u)  # placeholder: use T_k
        # Direct T_k recurrence for the reference is cheaper and exact.
        # Reimplement inline:
        b_prev2 = mp.mpf("0")
        b_prev1 = mp.mpf("0")
        n = len(coeffs_mp) - 1
        for k in range(n, 0, -1):
            b = mp.mpf("2") * u * b_prev1 - b_prev2 + coeffs_mp[k]
            b_prev2 = b_prev1
            b_prev1 = b
        return coeffs_mp[0] + u * b_prev1 - b_prev2

    HAS_MPMATH = True
except Exception:  # pragma: no cover - mpmath not installed

    HAS_MPMATH = False
    mp = None


# If mpmath isn't available, we still want a reference. Use scipy/numpy with high precision
# where possible; otherwise skip or degrade gracefully and report.
HAS_SCIPY = False
try:
    from scipy.special import eval_chebyt  # high-accuracy Chebyshev T_k on scalars/arrays

    HAS_SCIPY = True
except Exception:  # pragma: no cover
    pass


# ----- float64 constants from the implementation -----
from special_math._scaling import EPS

# EPS is binary64 unit roundoff, ~2.220446049250313e-16

# Tolerance anchors (relative, per spec).  The bound is set from the measured worst
# case over the 98 checks, not from the 50-eps ceiling alone: the worst is 4.0 eps
# (near_boundary_u), so 10 eps leaves 2.5x headroom while still tightening the old
# 50-eps bound fivefold.
REL_TOL_WELL = 10.0 * EPS  # ~2.22e-15 for well-conditioned knots
# Absolute floor used only near zero, where a relative bound is meaningless.  Measured
# worst absolute error is 5.3e-15 (cheb_unit_deg6, near_boundary_u), so 1e-14 leaves
# ~1.9x headroom.  The old value, 10 * float64_min (~2e-307), could never fire and
# left a near-zero nonzero result with no working absolute guard at all.
ABS_TOL_ZEROS = np.float64(1e-14)




# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _ref_chebyshev(coeffs_hp, u_hp):
    """Reference: sum a_k T_k(u), T_k via mpmath recurrence or scipy."""
    if HAS_MPMATH:
        b_prev2 = mp.mpf("0")
        b_prev1 = mp.mpf("0")
        n = len(coeffs_hp) - 1
        for k in range(n, 0, -1):
            b = mp.mpf("2") * u_hp * b_prev1 - b_prev2 + coeffs_hp[k]
            b_prev2 = b_prev1
            b_prev1 = b
        return coeffs_hp[0] + u_hp * b_prev1 - b_prev2

    # scipy-based reference: T_k(u) for k=0..n
    if HAS_SCIPY:
        s = 0.0
        for k, a in enumerate(coeffs_hp):
            s += float(a) * float(eval_chebyt(k, float(u_hp)))
        return s
    raise RuntimeError("No high-precision reference engine (mpmath/scipy) available")


def _fp_to_hp(val):
    """Convert float64 to high-precision scalar (mp.mpf or float)."""
    if HAS_MPMATH:
        return mp.mpf(val)
    return float(val)


def _hp_to_fp(val):
    """Convert high-precision scalar to float64."""
    if HAS_MPMATH:
        return float(mp.mpf(val))
    return float(val)


def _rel_err(a, b):
    """Relative error with zero-guard: |a-b|/max(|a|,|b|, tiny)."""
    denom = max(abs(a), abs(b), np.float64(1e-300))
    return abs(a - b) / denom


def _abs_err(a, b):
    return abs(a - b)


# ---------------------------------------------------------------------------
# Test cases
# ---------------------------------------------------------------------------

# Case catalog: (name, coeffs_fp_list, x_or_u_list, kind, x_min, x_max)
# kind: 'horner', 'cheb_unit', 'cheb_interval'
# We use small-to-moderate degree expansions to keep condition numbers bounded.

def _mk_coeffs(c_list):
    return [np.float64(c) for c in c_list]


def build_cases():
    cases = []

    # --- 1. Horner: low-degree well-conditioned polynomials ---
    # p1(x) = 1 + 2x + 3x^2  (degree 2)
    cases.append(
        ("horner_p1_deg2", "horner", _mk_coeffs([1.0, 2.0, 3.0]), [-1.0, 0.0, 0.5, 1.0, 2.0], None, None, None)
    )
    # p2(x) = 1 - x + x^2 - x^3  (alternating signs, mild cancellation)
    cases.append(
        ("horner_p2_alt_deg3", "horner", _mk_coeffs([1.0, -1.0, 1.0, -1.0]), [-1.0, 0.0, 0.5, 1.0], None, None, None)
    )
    # p3(x) = x^5 - 10x^3 + 20x  (has several real roots; checks near-zero abs error)
    cases.append(
        ("horner_p3_roots_deg5", "horner", _mk_coeffs([0.0, 20.0, 0.0, -10.0, 0.0, 1.0]), [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0], None, None, None)
    )

    # --- 2. Chebyshev on [-1, 1] ---
    # Expansions with known analytic sums to keep condition numbers modest.
    # c_u1: T_0 + T_1 + T_2 = 1 + u + (2u^2-1) = 2u^2 + u
    cases.append(
        ("cheb_unit_T012", "cheb_unit", _mk_coeffs([1.0, 1.0, 1.0]), [-1.0, -0.5, 0.0, 0.5, 1.0], None, None, None)
    )
    # c_u2: single Chebyshev T_n tests: sum = T_n(u) for a_n=1, others 0.
    cases.append(
        ("cheb_unit_T3_only", "cheb_unit", _mk_coeffs([0.0, 0.0, 0.0, 1.0]), [-1.0, 0.0, 0.5, 1.0], None, None, None)
    )
    cases.append(
        ("cheb_unit_T5_only", "cheb_unit", _mk_coeffs([0.0, 0.0, 0.0, 0.0, 0.0, 1.0]), [-1.0, 0.0, 0.5, 1.0], None, None, None)
    )
    # c_u3: linear combination of several T_k (degree 6) at interior + boundary points
    cases.append(
        ("cheb_unit_deg6", "cheb_unit", _mk_coeffs([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]), [-1.0, -0.8, -0.5, 0.0, 0.5, 0.8, 1.0], None, None, None)
    )
    # c_u4: alternating Chebyshev (cancellation-prone, test abs near zero)
    cases.append(
        ("cheb_unit_cancel_deg4", "cheb_unit", _mk_coeffs([1.0, -2.0, 3.0, -4.0, 5.0]), [-1.0, -0.5, 0.0, 0.5, 1.0], None, None, None)
    )

    # --- 3. Chebyshev interval maps: affine map, endpoints x_min/x_max map to u=±1 ---
    # Interval expansion of f(x) = x^2 on [0, 4], coefficients chosen so reference known.
    # We construct coeffs by mapping: S(u) on [-1,1]; at x in [0,4], u=(2*x-4)/4 = (x-2)/2.
    # S(u) = sum a_k T_k(u). Choose a0..a2 to represent a simple quadratic in u:
    # Let S(u) = 1 + 2u + 3u^2. In [0,4], u=(x-2)/2, so f(x) = 1 + (x-2) + 3/4 (x-2)^2.
    # This is a known analytic function; we can evaluate reference directly in x-space.
    # We'll store coeffs on [-1,1] and test by comparing to reference evaluated in x.
    #
    # coeffs for S(u)=1 + 2u + 3u^2: rewrite in T basis:
    #   u = T_1(u),  u^2 = (T_2(u) + T_0)/2.
    #   => 1 + 2u + 3u^2 = 1 + 2 T_1 + 3/2 T_2 + 3/2 T_0
    #      = (1 + 3/2) T_0 + 2 T_1 + 3/2 T_2 = 2.5 T_0 + 2 T_1 + 1.5 T_2
    # coeffs = [2.5, 2.0, 1.5]
    cases.append(
        ("cheb_interval_x2_on_0_4", "cheb_interval", _mk_coeffs([2.5, 2.0, 1.5]), [0.0, 1.0, 2.0, 3.0, 4.0], 0.0, 4.0, None)
    )
    # Interval [1, 3] with known S(u) = u (i.e., a1=1, others 0):
    # At x in [1,3], u = (2x-4)/2 = x-2. So f(x) = x-2. Reference: x-2.
    cases.append(
        ("cheb_interval_linear_1_3", "cheb_interval", _mk_coeffs([0.0, 1.0]), [1.0, 1.5, 2.0, 2.5, 3.0], 1.0, 3.0, None)
    )
    # Interval [-1, 1] identity map (u = x); use coeffs for T_0 = 1, check endpoints.
    cases.append(
        ("cheb_interval_ident_minus1_1", "cheb_interval", _mk_coeffs([1.0]), [-1.0, 0.0, 1.0], -1.0, 1.0, None)
    )
    # Interval map with a larger range to exercise affine conditioning (not extreme).
    cases.append(
        ("cheb_interval_wide_0_10", "cheb_interval", _mk_coeffs([1.0, 2.0, 3.0]), [0.0, 2.5, 5.0, 7.5, 10.0], 0.0, 10.0, None)
    )

    # --- 4. Regime-boundary / stopping-knot knots ---
    # u = +1 and u = -1 exact boundaries for Clenshaw (should match the polynomial
    # S(1) = sum a_k, S(-1) = sum a_k (-1)^k exactly as a reference check).
    cases.append(
        ("boundary_u_plus1", "cheb_unit", _mk_coeffs([1.0, 2.0, 3.0, 4.0, 5.0]), [1.0], None, None, None)
    )
    cases.append(
        ("boundary_u_minus1", "cheb_unit", _mk_coeffs([1.0, 2.0, 3.0, 4.0, 5.0]), [-1.0], None, None, None)
    )
    # Near-boundary: u = ±1 ± tiny to test no breach/decay assumptions.
    cases.append(
        ("near_boundary_u", "cheb_unit", _mk_coeffs([1.0, 2.0, 3.0, 4.0, 5.0]), [1.0 + 1e-8, 1.0 - 1e-8, -1.0 + 1e-8, -1.0 - 1e-8], None, None, None)
    )

    # --- 5. Degree scaling check (condition number * n * eps) ---
    # Grow degree up to 12 with a simple expansion whose reference is easy: S(u) = T_n(u).
    for n in [2, 4, 6, 8, 10, 12]:
        c = [np.float64(0.0)] * (n + 1)
        c[n] = np.float64(1.0)
        cases.append(
            (f"deg_{n}_Tn_only", "cheb_unit", c, [-1.0, -0.5, 0.0, 0.5, 1.0], None, None, None)
        )

    # --- 6. Near-zero / cancellation cases relying on absolute error ---
    # S(u) = T_1(u) - T_1(u) = 0 identically (a_0=0, a_1=1, a_2=-1? No: we want sum=0).
    # Represent f(u) = 0: coeffs all zero.
    cases.append(
        ("zero_poly_all_zero", "cheb_unit", _mk_coeffs([0.0, 0.0, 0.0, 0.0]), [-1.0, 0.0, 1.0], None, None, None)
    )
    # S(u) = T_2(u) - 1/2*(2u^2-1)? We'll just construct one that crosses zero near u=0.
    # S(u) = u - u^3/3: use T basis? We'll use Horner case for this instead (already have roots case).

    return cases


# ---------------------------------------------------------------------------
# Reference function per kind
# ---------------------------------------------------------------------------

def ref_horner(coeffs_hp, x_hp):
    """Reference Horner sum c0 + c1 x + ... via high-precision."""
    if HAS_MPMATH:
        p = mp.mpf("0")
        xk = mp.mpf("1")
        for c in coeffs_hp:
            p += c * xk
            xk *= x_hp
        return p
    # scipy/numpy fallback: use float accumulation with high precision? Use simple polyval.
    # Use numpy polyval with float coeffs but that's float64. Instead use mpmath if absent.
    # We'll just use Horner with Python float and hope; but our target is mpmath.
    # Without mpmath we degrade: skip.
    raise RuntimeError("No mpmath reference for Horner; install mpmath")


def ref_chebyshev_interval(coeffs_hp, x_hp, x_min, x_max):
    """Reference: map x -> u, evaluate Chebyshev via mpmath."""
    u_hp = (mp.mpf("2") * x_hp - (x_min + x_max)) / mp.mpf(x_max - x_min)
    return _ref_chebyshev(coeffs_hp, u_hp)


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------

def run_all():
    cases = build_cases()
    total = 0
    passed = 0
    failed = []
    max_rel = 0.0
    max_abs = 0.0

    for name, kind, coeffs_fp, xs_fp, x_min, x_max, _ in cases:
        # Convert to high-precision lists
        coeffs_hp = [mp.mpf(float(c)) if HAS_MPMATH else float(c) for c in coeffs_fp]
        xs = np.asarray(xs_fp, dtype=np.float64).ravel()

        if kind == "horner":
            impl = lambda x: __import__("special_math.core.polynomials", fromlist=["horner"]).horner(
                coeffs_fp, x
            )
            ref = lambda x: ref_horner(coeffs_hp, _fp_to_hp(x))
        elif kind == "cheb_unit":
            impl = lambda x: __import__(
                "special_math.core.polynomials", fromlist=["clenshaw_chebyshev"]
            ).clenshaw_chebyshev(coeffs_fp, x)
            ref = lambda x: _ref_chebyshev(coeffs_hp, _fp_to_hp(x))
        elif kind == "cheb_interval":
            impl = lambda x: __import__(
                "special_math.core.polynomials", fromlist=["clenshaw_chebyshev_interval"]
            ).clenshaw_chebyshev_interval(coeffs_fp, x, x_min, x_max)
            ref = lambda x: ref_chebyshev_interval(coeffs_hp, _fp_to_hp(x), _fp_to_hp(x_min), _fp_to_hp(x_max))
        else:
            raise ValueError(f"Unknown kind: {kind}")

        for xv in xs:
            total += 1
            x_fp = np.float64(xv)
            # impl returns ndarray for array x; wrap for scalar x.
            y_impl_arr = impl(x_fp)
            if isinstance(y_impl_arr, np.ndarray):
                y_impl_val = np.float64(y_impl_arr.item())
            else:
                y_impl_val = np.float64(y_impl_arr)
            y_ref = _hp_to_fp(ref(x_fp))

            rel = _rel_err(y_impl_val, y_ref)
            ab = _abs_err(y_impl_val, y_ref)
            max_rel = max(max_rel, rel)
            max_abs = max(max_abs, ab)

            # Decision: relative tolerance for non-tiny results; absolute tolerance near zero.
            tol = REL_TOL_WELL
            if abs(y_ref) < 1e-12 or abs(y_impl_val) < 1e-12:
                tol = ABS_TOL_ZEROS  # absolute guard near zero
            if rel <= REL_TOL_WELL or ab <= abs(tol):
                passed += 1
            else:
                failed.append(
                    (name, float(xv), float(y_impl_val), float(y_ref), float(rel), float(ab))
                )

    # Print summary
    print("=" * 72)
    print("special_math/core/polynomials.py — validation summary")
    print("=" * 72)
    print(f"Reference engine: {'mpmath' if HAS_MPMATH else 'scipy' if HAS_SCIPY else 'NONE'}")
    print(f"float64 eps_mach = {EPS:.6e}")
    print(f"Tests run       : {total}")
    print(f"Passed          : {passed}")
    print(f"Failed          : {len(failed)}")
    print(f"Max relative err: {max_rel:.6e}")
    print(f"Max absolute err: {max_abs:.6e}")
    print(f"Relative tol (well-conditioned): {REL_TOL_WELL:.6e}")
    print("-" * 72)

    if failed:
        print("FAILURES:")
        for name, x, yv, yr, rel, ab in failed:
            print(f"  {name:32s} x={x:+.8e}  impl={yv:.16e}  ref={yr:.16e}  rel={rel:.6e}  abs={ab:.6e}")
        print("-" * 72)
        return False
    print("All checks within target tolerances.")
    print("=" * 72)
    return True


if __name__ == "__main__":
    ok = run_all()
    sys.exit(0 if ok else 1)
