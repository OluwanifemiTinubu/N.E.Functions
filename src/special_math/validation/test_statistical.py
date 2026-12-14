"""
special_math/validation/test_statistical.py
Family 6 validation.

Key structural checks:
- the monograph crossover band boundaries x = -1 and x = 5 (continuity across them),
- F_j(x) = -Li_{j+1}(-e^x) ties the Fermi-Dirac and polylog implementations together,
- Debye small/large x behavior and D_n(0) = 1.
"""
from __future__ import annotations

import cmath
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

from special_math.families import statistical as st
from special_math.validation.reference_values import ref

_EPS = np.finfo(np.float64).eps
REL_TOL = 50.0 * _EPS


def _rel(a, b):
    return abs(a - b) / max(abs(a), abs(b), 1e-300)


def _check_c(name, got, want, results, tol=REL_TOL, abs_ok=None):
    """Complex check: |got-want| / |want|, with near-zero points judged in absolute."""
    got = complex(got)
    want = complex(want)
    if not (math.isfinite(want.real) and math.isfinite(want.imag)):
        return
    err = abs(got - want)
    relerr = err / max(abs(want), 1e-300)
    if abs_ok is not None and err <= abs_ok:
        results.append((name, True, relerr, err))
        return
    results.append((name, relerr <= tol, relerr, err))


def _check(name, got, want, results, tol=REL_TOL, abs_ok=None):
    got = float(got)
    want = float(want)
    if math.isnan(want) or math.isinf(want):
        return
    relerr = _rel(got, want)
    abserr = abs(got - want)
    if abs_ok is not None and abserr <= abs_ok:
        # For residual-style checks (want == 0) the relative error is meaningless and
        # would report as 1.0 in the summary column, so it is recorded as 0.
        results.append((name, True, relerr if want != 0.0 else 0.0, abserr))
        return
    results.append((name, relerr <= tol, relerr, abserr))


def run_all():
    results = []

    # ---------------- zeta (whole real line except the pole at 1) ----------------
    for s in [1.5, 2.0, 3.0, 4.5, 10.0, 0.5, 0.2, 0.75, 0.0, -0.5, -1.0, -1.5,
              -3.0, -7.5, -20.0, -60.0, -160.5]:
        if HAS_MPMATH:
            _check(f"zeta({s})", st.zeta(s), float(mp.zeta(s)), results)
    _check("zeta(2)=pi^2/6", st.zeta(2.0), math.pi ** 2 / 6.0, results, tol=1e-15)
    # Just below the pole the Euler-transformed eta loses ~2 digits to cancellation in
    # the difference table (finite differences of a slowly decaying sequence).  That is
    # 45 eps, still inside the 10-50 eps design budget, and is the worst point on (0,1).
    if HAS_MPMATH:
        _check("zeta(0.99) near pole", st.zeta(0.99), float(mp.zeta(0.99)), results,
               tol=2e-14)
    _check("zeta(0)=-1/2", st.zeta(0.0), -0.5, results, tol=0.0)
    _check("zeta(-2)=0", st.zeta(-2.0), 0.0, results, tol=0.0)
    _check("zeta(-60)=0", st.zeta(-60.0), 0.0, results, tol=0.0)

    # ---------------- polylog ----------------
    # z approaching 1: the Erdelyi expansion must stay accurate arbitrarily close to
    # the logarithmic singularity, which the plain power series cannot do.
    for sz in [(2.0, -0.5), (2.0, 0.3), (2.0, 0.9), (1.0, -0.7), (1.0, 0.99),
               (3.0, 0.5), (0.0, -0.4), (0.0, 0.8), (4.0, -2.0), (2.5, -3.0),
               (2.0, 0.999), (1.5, 0.9999),
               (1.0, 1 - 1e-9), (2.0, 1 - 1e-12), (1.5, 1 - 1e-10),
               (3.0, 1 - 1e-13), (7.5, 0.51), (9.5, 0.52), (0.2, 0.55)]:
        s, z = sz
        if HAS_MPMATH:
            want = mp.polylog(s, z)
            if hasattr(want, "imag") and abs(mp.im(want)) > 1e-40:
                continue          # mpmath returns a complex branch here
            _check(f"polylog({s},{z})", st.polylog(s, z), float(mp.re(want)), results)

    _check("polylog(s,1)=zeta(s)", st.polylog(2.0, 1.0), st.zeta(2.0), results, tol=1e-15)
    # Li_1(z) = -ln(1-z), including right up against the singularity
    for z in [-0.5, 0.5, 0.9, 0.9999, 1 - 1e-12, 1 - 1e-15]:
        _check(f"polylog(1,{z})=-ln(1-z)", st.polylog(1.0, z), -math.log(1.0 - z),
               results, tol=1e-13)
    # Li_2(1 - eps) -> pi^2/6 as eps -> 0, with an eps*ln(eps) approach
    _check("polylog(2,1-1e-13) near zeta(2)", st.polylog(2.0, 1.0 - 1e-13),
           float(st.zeta(2.0)), results, tol=1e-9)

    # ---------------- Fermi-Dirac across the crossover ----------------
    for j in [0.0, 1.0, 2.0, 0.5]:
        for x in [-10.0, -5.0, -1.5, -1.0, -0.999, 0.0, 2.5, 4.999, 5.0, 5.001,
                  8.0, 20.0]:
            if HAS_MPMATH:
                _check(f"F_{j}({x})", st.fermi_dirac(j, x), _mp_fermi(j, x), results)

    # Crossing the regime edges must not introduce a jump.  The 2e-9 step moves F_j by
    # ~7e-10 at x = -1 and by up to ~3e-8 at x = 5, so the comparison has to be
    # absolute: as a relative error that genuine variation reads as ~2e-9 and used to
    # sit near the top of this suite's summary.  Each side is also checked against
    # mpmath, which is what actually tests the branches on either side of the edge.
    if HAS_MPMATH:
        for j in [0.5, 1.0, 2.0]:
            for x in [-1.0 - 1e-9, -1.0 + 1e-9, 5.0 - 1e-9, 5.0 + 1e-9]:
                _check(f"F_{j}({x:.9f}) at the regime edge", st.fermi_dirac(j, x),
                       float(mp.re(-mp.polylog(j + 1, -mp.e ** x))), results, tol=REL_TOL)
    for j, edge, bound in [(0.5, -1.0, 1e-9), (1.0, -1.0, 1e-9), (2.0, -1.0, 1e-9),
                           (0.5, 5.0, 1e-7), (1.0, 5.0, 1e-7), (2.0, 5.0, 1e-7)]:
        lo = float(st.fermi_dirac(j, edge - 1e-9))
        hi = float(st.fermi_dirac(j, edge + 1e-9))
        _check(f"F_{j} continuity at {edge:g}", lo - hi, 0.0, results, tol=0.0,
               abs_ok=bound)

    # F_j(x) = -Li_{j+1}(-e^x)
    for j, x in [(1.0, -2.0), (2.0, -0.5), (0.5, -3.0)]:
        _check(f"F_{j}({x})=-Li({{j+1}})(-e^x)", st.fermi_dirac(j, x),
               -float(st.polylog(j + 1.0, -math.exp(x))), results, tol=1e-12)

    # ---------------- Bose-Einstein ----------------
    for j in [0.0, 1.0, 2.0]:
        for x in [-10.0, -5.0, -1.5, -0.5]:
            if HAS_MPMATH:
                # G_j(x) = Li_{j+1}(e^x) for x < 0 (positive, per the monograph).
                v = mp.polylog(j + 1, mp.e ** x)
                _check(f"G_{j}({x})", st.bose_einstein(j, x), float(mp.re(v)), results)
    # G_j(x) = Li_{j+1}(e^x) for x < 0
    for j, x in [(1.0, -1.0), (2.0, -2.0)]:
        _check(f"G_{j}({x})=Li", st.bose_einstein(j, x),
               float(st.polylog(j + 1.0, math.exp(x))), results, tol=1e-12)

    # ---------------- Debye ----------------
    for n in [1, 2, 3, 4]:
        for x in [0.5, 1.0, 2.0, 5.0, 10.0, 40.0]:
            _check(f"D_{n}({x})", st.debye(n, x), _scipy_debye(n, x), results)
    _check("D_n(0)=1", st.debye(3, 0.0), 1.0, results, tol=0.0)

    # ---------------- complex arguments ----------------
    # zeta on the critical line, in the strip, and negative (functional-equation) side.
    # The functional equation is assembled as a sum of complex logs of magnitude ~700 at
    # Im s = 100, so a few hundred ulp of that sum survive into the result: 1.6e-14 =
    # 72 eps, just past the 50 eps budget.  That is the documented limit of this path.
    for s, tol in [(2.0 + 0.5j, REL_TOL), (0.5 + 1.0j, REL_TOL), (0.5 + 30.0j, REL_TOL),
                   (0.5 + 100.0j, 3e-14), (1.2 + 50.0j, REL_TOL), (-3.5 + 2.0j, REL_TOL),
                   (-20.5 + 7.0j, REL_TOL), (3.0 - 20.0j, REL_TOL),
                   (0.25 + 0.5j, REL_TOL), (10.0 + 10.0j, REL_TOL)]:
        if HAS_MPMATH:
            _check_c(f"zeta({s.real}+{s.imag}i)", st.zeta(s),
                     complex(mp.zeta(mp.mpc(s.real, s.imag))), results, tol=tol)
    # First nontrivial zero: |zeta| ~ 1e-7, so 1e-15 absolute is the achievable figure
    # and the relative error there is not a meaningful metric.
    if HAS_MPMATH:
        s0 = 0.5 + 14.134725j
        _check_c("zeta near first zero", st.zeta(s0),
                 complex(mp.zeta(mp.mpc(s0.real, s0.imag))), results, abs_ok=1e-13)
    # Conjugate symmetry: zeta(conj s) = conj(zeta(s)).
    for s in [0.5 + 3.0j, 1.7 - 12.0j, -4.5 + 9.0j]:
        _check_c(f"zeta(conj s) symmetry {s.imag}", st.zeta(s.conjugate()),
                 complex(st.zeta(s)).conjugate(), results, abs_ok=1e-14)
    # Trivial zeros survive the complex path exactly.
    for s in [-2.0 + 0.0j, -60.0 + 0.0j]:
        _check_c(f"zeta({s.real})=0 complex", st.zeta(s), 0.0, results, tol=0.0,
                 abs_ok=1e-15)
    _check_c("zeta(0)=-1/2 complex", st.zeta(0.0 + 0.0j), -0.5, results, tol=1e-15)

    # polylog with complex z (unit disk series, the Erdelyi continuation and, for
    # |ln z| >= 5, the Jonquiere inversion).
    # (2.5, -2+1j) needs |ln z| = 1.1 of series terms with zeta(s-k) peaking at ~10, so
    # the alternating sum trades two digits: 1.1e-14 = 51 eps, at the budget edge.
    for sz, tol in [((2.0, 0.5 + 0.5j), REL_TOL), ((1.0, 0.3 + 0.2j), REL_TOL),
                    ((0.5, 0.6 - 0.4j), REL_TOL), ((3.0, 0.9 + 0.1j), REL_TOL),
                    ((2.5, -2.0 + 1.0j), 2e-14), ((2.0, -0.5 + 0.5j), REL_TOL),
                    ((0.5, 0.2 + 0.9j), REL_TOL), ((4.0, 0.99 + 0.01j), REL_TOL),
                    ((1.5, 1.5 + 0.5j), REL_TOL), ((0.5, -1.0 + 0.5j), REL_TOL),
                    ((-1.5, 0.4 + 0.3j), REL_TOL), ((2.0, 20.0 + 0.0j), REL_TOL)]:
        s, z = sz
        if HAS_MPMATH:
            _check_c(f"polylog({s},{z})", st.polylog(s, z),
                     complex(mp.polylog(s, mp.mpc(z))), results, tol=tol)
    # Li_1(z) = -ln(1-z) and Li_0(z) = z/(1-z): exact identities, no reference needed.
    for z in [0.5 + 0.5j, -0.3 + 0.8j, 0.9 + 0.1j, 1.7 - 0.4j]:
        _check_c(f"polylog(1,{z})=-ln(1-z)", st.polylog(1.0, z), -cmath.log(1.0 - z),
                 results, tol=1e-14)
        _check_c(f"polylog(0,{z})=z/(1-z)", st.polylog(0.0, z), z / (1.0 - z),
                 results, tol=1e-13)
    # Conjugate symmetry for real s: Li_s(conj z) = conj(Li_s(z)).
    for s, z in [(2.0, 0.6 + 0.4j), (0.5, -1.5 + 0.7j), (1.5, 3.0 - 1.0j)]:
        _check_c(f"polylog conjugate symmetry s={s}", st.polylog(s, z.conjugate()),
                 complex(st.polylog(s, z)).conjugate(), results, abs_ok=1e-14)
    # The real and complex paths must agree on the real axis (z < 1): two independent
    # series (the real one carries float-only branch bookkeeping) landing on one value.
    for s, z in [(2.0, 0.5), (1.0, -0.5), (0.5, 0.8), (3.0, -2.0), (1.5, 0.999)]:
        _check_c(f"real/complex path agree s={s},z={z}", st.polylog(s, z + 0.0j),
                 complex(st.polylog(s, z)), results, tol=1e-13)
    # Negative integer order is the rational form z A_n(z)/(1-z)^{n+1}: exact for every
    # z, including z > 1 where every other order sits on the cut.  The power series it
    # replaced cancels catastrophically -- at (-50, -0.9) the terms reach 1e133 against
    # a value of 1e77, and the measured relative error was 6e57, i.e. no digits at all.
    if HAS_MPMATH:
        # Above n = 18 the Horner runs in Decimal (see _polylog_neg_int_dec), which
        # is exact against Fraction arithmetic: every one of these measures 0.0
        # against the exact rational value, and so does mpmath at 50 digits.  Before
        # the handoff the same pins held only 4e-14 at n = 20, 6e-12 at n = 30 and
        # 1e-7 at n = 50 -- and float64 could not even build the row past n = 171.
        for n, z, tol in [(-2.0, 0.009, REL_TOL), (-2.0, -0.9, REL_TOL),
                          (-2.0, 2.0, REL_TOL), (-5.0, 0.99, REL_TOL),
                          (-10.0, -0.3, 10 * REL_TOL), (-20.0, -0.9, REL_TOL),
                          (-30.0, -0.9, REL_TOL), (-50.0, -0.9, REL_TOL),
                          (-120.0, -0.9, REL_TOL)]:
            _check(f"polylog({n},{z}) rational form", st.polylog(n, z),
                   float(mp.polylog(n, mp.mpf(z))), results, tol=tol)
        for n, z, tol in [(-2.0, 0.3 + 0.4j, REL_TOL), (-7.0, -0.9 + 0.1j, REL_TOL),
                          (-20.0, -50.0 - 20.0j, REL_TOL),
                          (-50.0, -0.9 + 0.1j, REL_TOL),
                          (-120.0, -0.9 + 0.3j, REL_TOL)]:
            _check_c(f"polylog({n},{z}) rational form complex", st.polylog(n, z),
                     complex(mp.polylog(n, mp.mpc(z))), results, tol=tol)
    # Real z > 1 sits on the cut; mpmath returns the value from below it.
    if HAS_MPMATH:
        for s, z in [(2.0, 2.0), (2.0, 10.0), (1.0, 3.0), (3.0, 80.0)]:
            _check_c(f"polylog({s},{z}) on the cut", st.polylog(s, complex(z)),
                     complex(mp.polylog(s, mp.mpc(z))), results)
    # Past the Erdelyi window (|ln z| = 5) the Jonquiere inversion takes over, so |z| is
    # no longer bounded: these are exactly the cases that used to raise.
    if HAS_MPMATH:
        for s, z in [(2.0, 200.0 + 0.0j), (2.0, 1000.0 + 0.0j), (1.5, -300.0 + 0.0j),
                     (0.5, 1e4 + 2e3j), (3.0, -1e5 + 1j), (2.5, 1e6 + 1e6j),
                     (1.0, 5e4 - 3e4j), (4.0, -546.0 + 0.0j), (2.0, -1e6 + 1e6j)]:
            # 1e-12, not 1e-13: the inversion trades a few digits when |s| grows
            # (the s = 4 case here measures 1.1e-13) since the Gamma prefactor and the
            # Hurwitz term are each much larger than their difference.
            _check_c(f"polylog({s},{z}) inverted", st.polylog(s, z),
                     complex(mp.polylog(s, mp.mpc(z))), results, tol=1e-12)
        # Integer order makes the Hurwitz zeta an exact Bernoulli polynomial, so the
        # inversion holds 1e-14 all the way to |s| = 40; these cases measured 1e2 and
        # 1e5 while it went through Euler-Maclaurin.  Non-integer orders above |s| = 5 go
        # through the Decimal head instead, with the term count rising from 8 to 24 as
        # |s| grows: 1e-14 to |s| = 16.5 and 2e-13 at 20.9 (the two complex cases here
        # were 4e-9 and 8e-12 before this).  The band used to stop at |s| = 21 because
        # no head length helped -- 22.5 measured 7e-8 and 23.5 1e-6 -- but the ceiling
        # was the Bernoulli tail, not the head: with 20 terms the same two orders
        # measure 1e-14 and 4e-15.
        # The remaining ceiling was that tail again.  A fixed 20 corrections hold the
        # band to |s| = 34 and break at 40.5 (5e-2 at 81 working digits, and the same
        # at 120, so it was never precision); the count now follows |s|/2 + 6, and the
        # band runs to |s| = 150, where the exact-Bernoulli table ends: the Hurwitz sum
        # itself is bit-identical to mpmath (300 dps) at every |s| = 70.5 .. 108.5 on
        # three complex a, and 108.5 .. 148.0 in 0.5 steps on two.  Four terms of margin,
        # the old rule, left 5.2e-14 at |s| = 73.5 -- an order where the omitted term
        # sits on a tail maximum.
        # End to end the sum is not what limits these: the inversion's float64 prefactor
        # (2 pi)^s e^{i pi s/2}/Gamma(s) carries ~|s| * eps of phase, 5e-14 .. 1.5e-13
        # measured from |s| = 71.5 to 107.5 and 2.8e-14 .. 7.3e-14 from 117.5 to 148.5;
        # the half-step added at the new top, |s| = 150.5, measures 1.2e-13.
        # Tolerances sit ~3x above the measured values.
        for s, z, tol in [(10.0, 100.0 - 200.0j, 1e-13), (10.0, 1e4 + 0.0j, 1e-13),
                          (20.0, 100.0 - 200.0j, 1e-13), (30.0, 1e4 + 0.0j, 1e-13),
                          (40.0, 1e4 + 0.0j, 1e-13),
                          (12.0 + 3.0j, 300.0 + 50.0j, 1e-13),
                          # Integer order 200 puts the Erdelyi pole term at k = 199:
                          # (n-1)! leaves float64 at n = 172, and forming it first
                          # made every order above that raise OverflowError.
                          (200.0, 0.4 + 0.9j, 1e-13),
                          (9.0 - 2.0j, 100.0 - 200.0j, 1e-14),
                          (9.0 - 2.0j, 70.0 + 0.0j, 1e-14),
                          (15.5, 1e3 + 1.0j, 1e-13),
                          (17.5, 1e3 + 1.0j, 1e-12),
                          (20.5, 1e3 + 0.0j, 1e-13),
                          (20.9, 1e3 + 0.0j, 1e-13),
                          # The 20-term Bernoulli tail (not more head or more digits)
                          # is what carries these: at 22.5 it measures 1e-14 and at
                          # 23.5, 4e-15 -- they were 5e-9 and 3e-7 with the 12-term
                          # tail, which is why the band used to stop at |s| = 21.
                          (22.5, 1e3 + 0.0j, 1e-13),
                          (23.5, 1e3 + 0.0j, 1e-13),
                          (26.5, 1e3 + 0.0j, 1e-13),
                          (30.5, 1e3 + 0.0j, 1e-13),
                          (33.5, 1e4 + 1.0j, 1e-12),
                          (34.0, 1e4 + 1.0j, 1e-12),
                          # The band above the old |s| = 34 ceiling.  These were 8e4 and
                          # 1e5 relative error through the float64 head, which is what
                          # a fixed 20-correction tail left of them (measured 5.5e-15,
                          # 4.8e-15 and 4.6e-15 now).
                          (37.91, -66.1374452531145 - 35.9798212118095j, 1e-13),
                          (39.996, -89.8482063306958 - 13.1967100156703j, 1e-13),
                          (34.5, 164.0219072999017 + 0.0j, 1e-13),
                          # |ln z| just past the Erdelyi window, where the inversion's
                          # float64 sum cancels by ~1e11 and the loss meter hands it to
                          # the Decimal head: 2e-12 here before the meter (1.4e-15 and
                          # 1.5e-15 now), and 1.2e-13 at s - 1 = -2.5, still the float
                          # path but now measured rather than assumed.
                          (4.5, -60.66091533518771 - 8.86044042638924j, 1e-13),
                          (5.5, -60.66091533518771 - 8.86044042638924j, 1e-13),
                          (3.5, -60.66091533518771 - 8.86044042638924j, 1e-12),
                          # ... and above 40, where the ceiling used to be the Bernoulli
                          # table and the working precision (measured 1.1e-14, 3.2e-16,
                          # 3.0e-14 and 1.7e-14 now; the float64 head was 1e5 off).
                          (42.5, -64.738206223074 - 32.561830622276j, 1e-13),
                          (50.5, 6.777533013330 - 5.604584767259j, 1e-13),
                          (60.5, -74.273120660049 - 111.074086011481j, 1e-13),
                          (70.5, -42.598247829506 + 207.094552504577j, 1e-13),
                          # ... and up to the new ceiling of |s| = 108, which is where
                          # the exact-Bernoulli table stops (60 tail terms, B_120).
                          # |s| = 73.5 is the order the old four-term margin missed.
                          # Measured 4.9e-14, 1.4e-13 and 1.5e-13.  Non-integer at the
                          # ceiling itself, since integer order takes the exact
                          # Bernoulli polynomial and never reaches the band: measured
                          # 5.2e-14 and 1.4e-16.  (mpmath's own reference is what makes
                          # these expensive to check -- it needs 25 s at s = 107.5 for
                          # some z and 0.9 s for others, so the z below are chosen
                          # cheap; the band itself is 18 ms regardless.)
                          (73.5, -64.738206223074 - 32.561830622276j, 2e-13),
                          (79.5, -42.598247829506 + 207.094552504577j, 2e-13),
                          (99.5, -74.273120660049 - 111.074086011481j, 2e-13),
                          (107.5, 100.0 - 200.0j, 2e-13),
                          (107.5, 6.777533013330 - 5.604584767259j, 2e-13),
                          # ... and to the table's new end, B_162.  |s| = 150.5 is the
                          # last non-integer order inside the band (Hurwitz order
                          # -149.5); 151.5 falls out of it, where the float64 head
                          # returns a relative error of 1.0, and is not pinned.
                          # Measured 4.6e-14, 2.8e-14, 4.3e-14 and 1.2e-13.
                          (118.5, 100.0 - 200.0j, 2e-13),
                          (128.5, 100.0 - 200.0j, 2e-13),
                          (148.5, 100.0 - 200.0j, 2e-13),
                          (150.5, 100.0 - 200.0j, 3e-13)]:
            _check_c(f"polylog({s},{z}) inverted large |s|", st.polylog(s, z),
                     complex(mp.polylog(s, mp.mpc(z))), results, tol=tol)
    # The order that needs the 81st Bernoulli correction, B_162: the top of the band as
    # the tail count defines it.  No polylog order reaches |1 - s| = 150 with s
    # non-integer -- 150.5 stops at 149.5 -- so this calls the sum directly.  Measured
    # bit-identical to mpmath (300 dps) on both a.
    if HAS_MPMATH:
        for a in (0.25 + 0.0j, 0.1 + 0.35j):
            _check_c(f"hurwitz({-150.0:g},{a}) needs B_162",
                     st._hurwitz_zeta_cplx(-150.0 + 0.0j, a),
                     complex(mp.zeta(mp.mpc(-150.0), mp.mpc(a))), results, tol=REL_TOL)

    # The inversion and the Erdelyi series are independent algorithms; where they overlap
    # they must agree, which catches a wrong branch or prefactor in either one.
    for s in (0.5, 2.0, 3.0):
        for z in (140.0 + 0.0j, 145.0 - 20.0j, -30.0 + 0.0j):
            L = cmath.log(z)
            assert abs(L) < st._POLYLOG_ERDELYI_LN
            erdelyi = st._polylog_erdelyi_cplx(s, z, L, st._POLYLOG_ERDELYI_TERMS)
            _check_c(f"inversion vs Erdelyi s={s},z={z}", st._polylog_jonquiere(s, z),
                     erdelyi, results, tol=1e-12)
    # Real z > 1 is rejected rather than silently truncated: the value is complex, so the
    # caller has to ask for the complex branch.
    try:
        st.polylog(2.0, 200.0)
        results.append(("polylog rejects real z > 1", False, float("inf"), float("inf")))
    except ValueError:
        results.append(("polylog rejects real z > 1", True, 0.0, 0.0))

    # ---------------- published values (second oracle) ----------------
    # The only checks here that do not ask mpmath: a convention the two engines share
    # would pass every check above and fail these.
    for label, key, got in [("zeta(3)", "zeta(3)", st.zeta(3.0)),
                            ("zeta(5)", "zeta(5)", st.zeta(5.0))]:
        _check(f"{label} [pinned]", got, ref(key), results, tol=1e-14)

    # ---------------- report ----------------
    failed = [r for r in results if not r[1]]
    finite = [r for r in results if math.isfinite(r[2])]
    print("=" * 72)
    print("special_math/families/statistical.py — validation summary")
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
            print(f"  {name:34s} rel={rel:.6e} abs={ab:.6e}")
        print("-" * 72)
        return False
    print("All checks within target tolerances.")
    print("=" * 72)
    return True


def _mp_fermi(j, x):
    """F_j(x) = -Li_{j+1}(-e^x) through mpmath, taking the real part."""
    z = -(mp.e ** x)
    val = -mp.polylog(j + 1, z)
    if hasattr(val, "imag"):
        return float(mp.re(val))
    return float(val)


def _scipy_debye(n, x):
    """scipy has no debye(); compute from the defining integral via quad."""
    from scipy.integrate import quad
    f = lambda t: t ** n / math.expm1(t) if t != 0 else 0.0
    val, _ = quad(f, 0.0, x, limit=400, epsabs=1e-14, epsrel=1e-14)
    return n * val / x ** n


if __name__ == "__main__":
    sys.exit(0 if run_all() else 1)
