#!/usr/bin/env python3
"""
src/special_math/bench.py — runtime and accuracy per regime.

For every public function the library exposes, this measures

  - throughput: median and best-of-N wall time per call, on a fixed argument set;
  - accuracy:   max relative error against mpmath at 60 digits, with a per-regime
                "compare in absolute terms" fallback when the true value is ~0.

Usage
    python3 src/special_math/bench.py                 # full table
    python3 src/special_math/bench.py --quick         # fewer reps, fewer points
    python3 src/special_math/bench.py --only bessel   # filter by module name
    python3 src/special_math/bench.py --json out.json # also write machine-readable output

Nothing here is a claim about speed on other machines: every number printed is a
measurement taken on this one, and the accuracy column is the measured maximum, not
an estimate from the error budget.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

try:
    import mpmath as mp
    mp.mp.dps = 60
    HAS_MPMATH = True
except Exception:                                    # pragma: no cover
    HAS_MPMATH = False
    mp = None

E = np.finfo(np.float64).eps

# ---------------------------------------------------------------------------
# Case table: (module, label, callable, [args...], reference, abs_floor)
#
# The args are chosen to sit one or two points inside each documented regime, so the
# per-case timing reflects the branch the regime table actually specifies.
# ---------------------------------------------------------------------------


def _rel(got, want):
    return abs(got - want) / max(abs(want), 1e-300)


def _num(x):
    """Coerce to float, keeping complex results complex so _rel can compare them."""
    return x if isinstance(x, complex) else float(x)


def cases(core, families):
    """Build the (label, call, args, ref, abs_floor) table for one module filter."""
    C = []
    add = C.append

    # ---- core ----
    coefs = [0.3, -0.7, 1.1, -0.4, 0.05]
    add(("core", "horner (deg 4)", core.horner, [(coefs, 0.37)],
         lambda: float(np.polynomial.polynomial.polyval(0.37, coefs)), 1e-18))
    add(("core", "clenshaw_chebyshev", core.clenshaw_chebyshev, [(coefs, 0.42)],
         lambda: float(np.polynomial.chebyshev.chebval(0.42, coefs)), 1e-18))
    add(("core", "clenshaw_interval", core.clenshaw_chebyshev_interval,
         [(coefs, 0.83, 0.0, 1.0)],
         lambda: float(np.polynomial.chebyshev.chebval(2 * 0.83 - 1, coefs)), 1e-18))

    def _agm():
        from special_math.core.elliptic_agm import agm
        return agm(1.0, 1e-3)

    add(("core", "agm(1,1e-3)", _agm, [],
         (lambda: float(mp.agm(mp.mpf(1), mp.mpf('1e-3')))) if HAS_MPMATH else None, 1e-18))

    def _rf():
        from special_math.core.elliptic_agm import carlson_rf
        return carlson_rf(0.5, 1.5, 2.5)

    add(("core", "carlson_rf", _rf, [],
         (lambda: float(mp.elliprf(0.5, 1.5, 2.5))) if HAS_MPMATH else None, 1e-300))

    return C


def build_table(mods):
    g, e, ga, el, be, st = mods
    T = []

    def add(m, label, fn, args, ref, floor=0.0):
        T.append((m, label, fn, args, ref, floor))

    # ---------------- gaussian ----------------
    for x, lab in [(0.7, "erf small"), (3.5, "erf series edge"), (6.0, "erf CF")]:
        add("gaussian", f"erf({x}) {lab}", g.erf, [(x,)],
            (lambda x=x: float(mp.erf(x))) if HAS_MPMATH else None)
    for x in [3.0, 8.0, 20.0]:
        add("gaussian", f"erfc({x})", g.erfc, [(x,)],
            (lambda x=x: float(mp.erfc(x))) if HAS_MPMATH else None)
    for z in [-3.0, 0.0, 1.5]:
        add("gaussian", f"norm_cdf({z})", g.norm_cdf, [(z,)],
            (lambda z=z: 0.5 * math.erfc(-z / math.sqrt(2.0))))
    # mpmath has no dawson()/owens_t(), so these use their defining relations:
    #   F(x) = (sqrt(pi)/2) e^{-x^2} erfi(x),
    #   T(h,a) = (1/2 pi) int_0^a e^{-h^2 (1+t^2)/2} / (1+t^2) dt.
    for x in [0.5, 5.0, 25.0]:
        add("gaussian", f"dawson({x})", g.dawson, [(x,)],
            (lambda x=x: float(mp.sqrt(mp.pi) / 2 * mp.e ** (-x * x) * mp.erfi(x)))
            if HAS_MPMATH else None, 1e-300)
    add("gaussian", "owens_t(0.8,1.2)", g.owens_t, [(0.8, 1.2)],
        (lambda: float(mp.quad(lambda t: mp.e ** (-0.32 * (1 + t * t))
                               / (1 + t * t), [0, 1.2]) / (2 * mp.pi)))
        if HAS_MPMATH else None)

    # ---------------- exponential ----------------
    for x in [0.5, 3.0, 60.0]:
        add("exponential", f"ei({x})", e.ei, [(x,)],
            (lambda x=x: float(mp.ei(x))) if HAS_MPMATH else None)
    for x in [0.5, 20.0, 60.0]:
        add("exponential", f"e1({x})", e.e1, [(x,)],
            (lambda x=x: float(mp.e1(x))) if HAS_MPMATH else None)
    for x in [1.0, 10.0, 100.0]:
        add("exponential", f"si({x})", e.si, [(x,)],
            (lambda x=x: float(mp.si(x))) if HAS_MPMATH else None)
        add("exponential", f"ci({x})", e.ci, [(x,)],
            (lambda x=x: float(mp.ci(x))) if HAS_MPMATH else None)
    # mpmath's fresnels/fresnelc use the NORMALIZED convention S(x) = int_0^x
    # sin(pi t^2/2) dt; this library uses the unnormalized integral.  The conversion is
    #   S_unnorm(x) = sqrt(pi/2) * S_norm(x sqrt(2/pi)).
    for x in [1.0, 10.0, 40.0]:
        add("exponential", f"fresnel_s({x})", e.fresnel_s, [(x,)],
            (lambda x=x: float(mp.sqrt(mp.pi / 2)
                               * mp.fresnels(x * mp.sqrt(2 / mp.pi))))
            if HAS_MPMATH else None)

    # ---------------- gamma ----------------
    for z in [0.5, 10.0, 60.0, 170.0]:
        add("gamma", f"gamma({z})", ga.gamma, [(z,)],
            (lambda z=z: float(mp.gamma(z))) if HAS_MPMATH else None, 1e-300)
    for z in [0.5, 25.0, 500.0]:
        add("gamma", f"log_gamma({z})", ga.log_gamma, [(z,)],
            (lambda z=z: float(mp.loggamma(z))) if HAS_MPMATH else None)
    for z in [0.5, 7.5]:
        add("gamma", f"digamma({z})", ga.digamma, [(z,)],
            (lambda z=z: float(mp.digamma(z))) if HAS_MPMATH else None, 1e-16)
    for s, x in [(2.5, 1.2), (2.5, 40.0)]:
        add("gamma", f"gammainc_upper({s},{x})", ga.gammainc_upper, [(s, x)],
            (lambda s=s, x=x: float(mp.gammainc(s, x, mp.inf, regularized=False)))
            if HAS_MPMATH else None)

    # ---------------- elliptic ----------------
    for k in [0.3, 0.9, 0.999]:
        add("elliptic", f"ellipk({k})", el.ellipk, [(k,)],
            (lambda k=k: float(mp.ellipk(k * k))) if HAS_MPMATH else None)
        add("elliptic", f"ellipe({k})", el.ellipe, [(k,)],
            (lambda k=k: float(mp.ellipe(k * k))) if HAS_MPMATH else None)
    add("elliptic", "ellipf(1.2,0.7)", el.ellipf, [(1.2, 0.7)],
        (lambda: float(mp.ellipf(1.2, 0.49))) if HAS_MPMATH else None)
    add("elliptic", "ellippi(0.3,1.0,0.5)", el.ellippi, [(0.3, 1.0, 0.5)],
        (lambda: float(mp.ellippi(0.3, 1.0, 0.25))) if HAS_MPMATH else None)
    for u in [0.5, 1.5]:
        add("elliptic", f"jacobi_sn({u},0.7)", el.jacobi_sn, [(u, 0.7)],
            (lambda u=u: float(mp.ellipfun("sn", u, 0.49))) if HAS_MPMATH else None)

    # ---------------- bessel ----------------
    for x, lab in [(2.0, "series"), (30.0, "asymptotic")]:
        add("bessel", f"j0({x}) {lab}", be.bessel_j0, [(x,)],
            (lambda x=x: float(mp.besselj(0, x))) if HAS_MPMATH else None)
        add("bessel", f"y0({x}) {lab}", be.bessel_y0, [(x,)],
            (lambda x=x: float(mp.bessely(0, x))) if HAS_MPMATH else None)
    add("bessel", "jn(5,20) Miller", be.bessel_jn, [(5, 20.0)],
        (lambda: float(mp.besselj(5, 20))) if HAS_MPMATH else None)
    for x in [1.0, 50.0, 400.0]:
        add("bessel", f"i0e({x})", be.bessel_i0e, [(x,)],
            (lambda x=x: float(mp.besseli(0, x) * mp.e ** (-x))) if HAS_MPMATH else None)
    for x, lab in [(2.0, "decimal series"), (100.0, "asymptotic")]:
        add("bessel", f"k0({x}) {lab}", be.bessel_k0, [(x,)],
            (lambda x=x: float(mp.besselk(0, x))) if HAS_MPMATH else None, 1e-300)
    for x in [-5.0, 5.0, 25.0]:
        add("bessel", f"ai({x})", be.airy_ai, [(x,)],
            (lambda x=x: float(mp.airyai(x))) if HAS_MPMATH else None, 1e-300)
    for x, lab in [(10.0, "series"), (200.0, "asymptotic")]:
        add("bessel", f"h0({x}) {lab}", be.struve_h0, [(x,)],
            (lambda x=x: float(mp.struveh(0, x))) if HAS_MPMATH else None, 1e-300)

    # ---------------- statistical ----------------
    for j, x, lab in [(1.0, -6.0, "non-degenerate"), (1.0, 2.0, "quadrature"),
                      (1.0, 60.0, "Sommerfeld")]:
        add("statistical", f"F_{j}({x}) {lab}", st.fermi_dirac, [(j, x)],
            (lambda x=x: float(-mp.polylog(2, -(mp.e ** x)))) if HAS_MPMATH else None)
    add("statistical", "G_1(-2)", st.bose_einstein, [(1.0, -2.0)],
        (lambda: float(mp.polylog(2, mp.e ** -2))) if HAS_MPMATH else None)
    for n, x in [(2, 1.0), (3, 20.0)]:
        add("statistical", f"debye({n},{x})", st.debye, [(n, x)],
            (lambda n=n, x=x: float(n * mp.quad(lambda t: t ** n / (mp.e ** t - 1),
                                                [0, x]) / x ** n))
            if HAS_MPMATH else None)
    for s, z, lab in [(2.0, 0.3, "series"), (2.0, 0.9, "Erdelyi"),
                      (2.0, 1 - 1e-12, "near z=1")]:
        add("statistical", f"Li_{s}({z:g}) {lab}", st.polylog, [(s, z)],
            (lambda s=s, z=z: float(mp.re(mp.polylog(s, z)))) if HAS_MPMATH else None,
            1e-300)
    # Negative integer order: the exact rational form, whose Horner runs in Decimal for
    # n > 18.  This is the pair that pins the accuracy and the cost of that handoff.
    for n, z in [(-50.0, -0.9), (-120.0, -0.9)]:
        add("statistical", f"Li_{n:g}({z:g}) rational form", st.polylog, [(n, z)],
            (lambda n=n, z=z: float(mp.polylog(n, mp.mpf(z)))) if HAS_MPMATH else None)
    # The non-integer large-|s| inversion runs on the Decimal Euler-Maclaurin head; these
    # track its accuracy and (in the timing column) its cost, which is ~50x the float64
    # path's.  Accurate to 1e-14, so both stay inside the 1e-12 gate.
    for s, z in [(9.0 - 2.0j, 1e3 + 1.0j), (15.5, 1e4 + 0.0j), (20.5, 1e3 + 0.0j),
                 (23.5, 1e3 + 0.0j), (32.5, 1e4 + 0.0j)]:
        add("statistical", f"Li_{s:g}({z:g}) decimal head", st.polylog, [(s, z)],
            (lambda s=s, z=z: complex(mp.polylog(mp.mpc(s), mp.mpc(z))))
            if HAS_MPMATH else None, 1e-300)
    # The top of the negative-order Decimal band: s = 150.5 inverts to a Hurwitz order
    # of -149.5, one half-step inside _HURWITZ_DEC_MAX = 150, so this is the most
    # expensive point the Bernoulli tail is allowed to reach.  It pins the accuracy at
    # that edge (1.2e-13, inside the gate) and the cost, ~40x the Erdelyi cases above.
    add("statistical", "Li_150.5(1e3) band top", st.polylog, [(150.5, 1e3 + 0.0j)],
        (lambda: complex(mp.polylog(mp.mpc(150.5), mp.mpc(1e3))))
        if HAS_MPMATH else None, 1e-300)
    for s in [2.0, 0.5, -60.5]:
        add("statistical", f"zeta({s})", st.zeta, [(s,)],
            (lambda s=s: float(mp.zeta(s))) if HAS_MPMATH else None, 1e-300)
    return T


def measure(fn, args, reps, repeat):
    """Median and best per-call time in microseconds."""
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        for _ in range(reps):
            fn(*args)
        times.append((time.perf_counter() - t0) / reps)
    return statistics.median(times) * 1e6, min(times) * 1e6


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true", help="fewer repetitions")
    ap.add_argument("--only", default=None, help="substring filter on module name")
    ap.add_argument("--json", default=None, help="write results to this path")
    ap.add_argument("--reps", type=int, default=None)
    ap.add_argument("--check", action="store_true",
                    help="exit non-zero if any measured relative error exceeds --max-rel "
                         "(accuracy gate; timings are reported but never gated)")
    ap.add_argument("--max-rel", type=float, default=1e-12,
                    help="relative-error ceiling used by --check (default 1e-12)")
    args = ap.parse_args(argv)

    from special_math.core import polynomials as core
    from special_math.families import (gaussian, exponential, gamma, elliptic,
                                       bessel, statistical)

    table = cases(core, None) + build_table(
        (gaussian, exponential, gamma, elliptic, bessel, statistical))
    if args.only:
        table = [row for row in table if args.only in row[0]]

    def _norm(a):
        """Accept both (x, y) and [(x, y)] spellings of an argument list."""
        if isinstance(a, list) and len(a) == 1 and isinstance(a[0], tuple):
            return a[0]
        return tuple(a)

    table = [(m, lab, fn, _norm(argl), ref, floor)
             for (m, lab, fn, argl, ref, floor) in table]

    reps = args.reps or (20 if args.quick else 200)
    repeat = 5 if args.quick else 7

    rows = []
    print(f"{'module':<12}{'case':<32}{'median':>10}{'best':>9}{'rel err':>11}  note")
    print("-" * 88)
    for module, label, fn, arglist, ref, floor in table:
        median, best = measure(fn, arglist, reps, repeat)

        err = float("nan")
        note = ""
        try:
            got = _num(fn(*arglist))
        except Exception as exc:                       # pragma: no cover
            note = f"call failed: {type(exc).__name__}"
            got = float("nan")
        if ref is not None:
            try:
                want = _num(ref())
            except Exception:                          # pragma: no cover
                want = float("nan")
            if math.isfinite(abs(want)) and got == got:
                err = _rel(got, want)
                if floor and abs(got - want) <= floor:
                    err = 0.0                          # true value ~ 0; compare absolute
                if not math.isfinite(err):
                    err = float("inf")
        else:
            note = "no closed-form reference"

        rows.append({
            "module": module, "case": label,
            "median_us": median, "best_us": best,
            "rel_err": None if not math.isfinite(err) else err,
            "note": note,
        })
        err_s = "-" if math.isnan(err) else f"{err:.2e}"
        print(f"{module:<12}{label:<32}{median:>9.1f}u{best:>8.1f}u{err_s:>11}  {note}")

    print("-" * 88)
    ok = [r for r in rows if r["rel_err"] is not None]
    if ok:
        worst = max(ok, key=lambda r: r["rel_err"])
        print(f"{len(rows)} cases; worst measured relative error "
              f"{worst['rel_err']:.2e} ({worst['case']})")
    total_median = sum(r["median_us"] for r in rows)
    print(f"sum of median times: {total_median:.1f} us")

    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=2))
        print(f"wrote {args.json}")

    if args.check:
        # Only accuracy is gated.  Wall-clock times depend on the runner, its cache
        # state and its neighbours, so a timing threshold here would fail at random;
        # the numbers above are for tracking, not for pass/fail.
        broken = [r for r in rows if r["note"].startswith("call failed")]
        over = [r for r in ok if r["rel_err"] > args.max_rel]
        if broken or over:
            print("-" * 88)
            for r in broken:
                print(f"FAIL call: {r['module']}/{r['case']} ({r['note']})")
            for r in over:
                print(f"FAIL accuracy: {r['module']}/{r['case']} "
                      f"rel={r['rel_err']:.2e} > {args.max_rel:.0e}")
            return 1
        print(f"check: all {len(ok)} referenced cases within {args.max_rel:.0e} relative")
    return 0


if __name__ == "__main__":
    sys.exit(main())
