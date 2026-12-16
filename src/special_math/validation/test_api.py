"""
special_math/validation/test_api.py
API contract checks: input types, arrays, domain errors and boundary values.

The README makes three claims that the numeric suites do not test:
- only `statistical.polylog` and `statistical.zeta` take a complex argument, and every
  other public function raises TypeError for a complex value in any real slot;
- `polylog` rejects a real z > 1 with ValueError, because that value needs the complex
  branch;
- the core evaluators (`horner`, `clenshaw_*`, `modified_lentz`) accept a 1D array.

This suite pins those claims, checks the documented ValueError boundaries, and checks
the exact values at the edges of each domain.

Run:
    python src/special_math/run_validation.py
"""
from __future__ import annotations

import math
import sys

import numpy as np

from special_math.core import elliptic_agm as ag
from special_math.core import fractions as fr
from special_math.core import polynomials as po
from special_math.families import bessel as be
from special_math.families import elliptic as el
from special_math.families import exponential as ex
from special_math.families import gamma as ga
from special_math.families import gaussian as g
from special_math.families import statistical as st

# Every callable named in a family module's __all__, with arguments inside its domain.
# Constants such as ERF_SERIES_MAX are floats, not callables, and are skipped.
CASES = [
    (g, "erf", g.erf, (0.7,)),
    (g, "erfc", g.erfc, (0.7,)),
    (g, "norm_cdf", g.norm_cdf, (0.7,)),
    (g, "dawson", g.dawson, (0.7,)),
    (g, "owens_t", g.owens_t, (0.8, 1.2)),
    (ex, "ei", ex.ei, (1.0,)),
    (ex, "e1", ex.e1, (1.0,)),
    (ex, "li", ex.li, (2.0,)),
    (ex, "Li", ex.Li, (2.0,)),
    (ex, "si", ex.si, (1.0,)),
    (ex, "ci", ex.ci, (1.0,)),
    (ex, "fresnel_s", ex.fresnel_s, (1.0,)),
    (ex, "fresnel_c", ex.fresnel_c, (1.0,)),
    (ga, "log_gamma", ga.log_gamma, (2.5,)),
    (ga, "gamma", ga.gamma, (2.5,)),
    (ga, "digamma", ga.digamma, (2.5,)),
    (ga, "gammainc_lower", ga.gammainc_lower, (2.5, 1.2)),
    (ga, "gammainc_upper", ga.gammainc_upper, (2.5, 1.2)),
    (ga, "gammainc_p", ga.gammainc_p, (2.5, 1.2)),
    (ga, "gammainc_q", ga.gammainc_q, (2.5, 1.2)),
    (ga, "log_beta", ga.log_beta, (1.5, 2.5)),
    (ga, "beta", ga.beta, (1.5, 2.5)),
    (ga, "betainc", ga.betainc, (1.5, 2.5, 0.4)),
    (ga, "betainc_raw", ga.betainc_raw, (1.5, 2.5, 0.4)),
    (el, "ellipk", el.ellipk, (0.5,)),
    (el, "ellipe", el.ellipe, (0.5,)),
    (el, "ellipf", el.ellipf, (1.2, 0.7)),
    (el, "ellipe_inc", el.ellipe_inc, (1.2, 0.7)),
    (el, "ellippi", el.ellippi, (0.3, 1.0, 0.5)),
    (el, "jacobi_sn", el.jacobi_sn, (0.5, 0.7)),
    (el, "jacobi_cn", el.jacobi_cn, (0.5, 0.7)),
    (el, "jacobi_dn", el.jacobi_dn, (0.5, 0.7)),
    (be, "bessel_j0", be.bessel_j0, (2.0,)),
    (be, "bessel_j1", be.bessel_j1, (2.0,)),
    (be, "bessel_jn", be.bessel_jn, (2, 2.0)),
    (be, "bessel_y0", be.bessel_y0, (2.0,)),
    (be, "bessel_y1", be.bessel_y1, (2.0,)),
    (be, "bessel_yn", be.bessel_yn, (2, 2.0)),
    (be, "bessel_i0", be.bessel_i0, (2.0,)),
    (be, "bessel_i1", be.bessel_i1, (2.0,)),
    (be, "bessel_in", be.bessel_in, (2, 2.0)),
    (be, "bessel_i0e", be.bessel_i0e, (2.0,)),
    (be, "bessel_i1e", be.bessel_i1e, (2.0,)),
    (be, "bessel_k0", be.bessel_k0, (2.0,)),
    (be, "bessel_k1", be.bessel_k1, (2.0,)),
    (be, "bessel_kn", be.bessel_kn, (2, 2.0)),
    (be, "bessel_k0e", be.bessel_k0e, (2.0,)),
    (be, "bessel_k1e", be.bessel_k1e, (2.0,)),
    (be, "airy_ai", be.airy_ai, (2.0,)),
    (be, "airy_bi", be.airy_bi, (2.0,)),
    (be, "struve_h0", be.struve_h0, (2.0,)),
    (be, "struve_h1", be.struve_h1, (2.0,)),
    (be, "struve_hv", be.struve_hv, (1.5, 2.0)),
    (st, "polylog", st.polylog, (0.5, 0.3)),
    (st, "fermi_dirac", st.fermi_dirac, (1.0, 2.0)),
    (st, "bose_einstein", st.bose_einstein, (1.0, -2.0)),
    (st, "debye", st.debye, (2, 1.0)),
    (st, "zeta", st.zeta, (2.5,)),
]

# Functions whose argument may be complex (README, "Complex arguments").
COMPLEX_OK = {("polylog", 0), ("polylog", 1), ("zeta", 0)}


def _run(results, name, fn, want_type):
    try:
        fn()
    except Exception as exc:
        results.append((name, isinstance(exc, want_type),
                        f"{type(exc).__name__}: {exc}"))
        return
    results.append((name, False, f"no {want_type.__name__}"))


def run_all():
    results = []

    # ---------------- coverage: every public family function has a case ----------------
    case_names = {(mod.__name__, name) for mod, name, _, _ in CASES}
    public = set()
    for mod in (g, ex, ga, el, be, st):
        for name in mod.__all__:
            if callable(getattr(mod, name)):
                public.add((mod.__name__, name))
    missing = sorted(public - case_names)
    extra = sorted(case_names - public)
    results.append(("API table covers every public family function",
                    not missing and not extra,
                    f"missing={missing} extra={extra}" if missing or extra else ""))

    # ---------------- complex arguments ----------------
    # Every real slot of every function must reject a complex value with TypeError.
    # polylog and zeta are the only exceptions and are checked below.
    cplx = 1.3 + 0.4j
    for _, name, fn, args in CASES:
        for i in range(len(args)):
            if (name, i) in COMPLEX_OK:
                continue
            call_args = list(args)
            call_args[i] = cplx
            _run(results, f"{name} rejects complex arg {i}", lambda fn=fn, a=tuple(call_args): fn(*a),
                 TypeError)

    for label, call in [("polylog accepts complex s", lambda: st.polylog(0.5 + 0.1j, 0.3)),
                        ("polylog accepts complex z", lambda: st.polylog(0.5, 0.3 + 0.4j)),
                        ("polylog accepts complex s and z",
                         lambda: st.polylog(0.5 + 0.1j, 0.3 + 0.4j)),
                        ("zeta accepts complex s", lambda: st.zeta(2.0 + 0.5j))]:
        try:
            v = call()
            ok = np.iscomplexobj(v) and np.isfinite(v)
            detail = "" if ok else f"got {v!r}"
        except Exception as exc:                            # pragma: no cover
            ok, detail = False, f"{type(exc).__name__}: {exc}"
        results.append((label, ok, detail))

    # ---------------- ValueError boundaries ----------------
    boundaries = [
        ("e1(0)", lambda: ex.e1(0.0)),
        ("li(0)", lambda: ex.li(0.0)),
        ("ci(0)", lambda: ex.ci(0.0)),
        ("gammainc_lower(0,1)", lambda: ga.gammainc_lower(0.0, 1.0)),
        ("log_beta(0,1)", lambda: ga.log_beta(0.0, 1.0)),
        ("betainc(1,1,2)", lambda: ga.betainc(1.0, 1.0, 2.0)),
        ("bessel_y0(0)", lambda: be.bessel_y0(0.0)),
        ("bessel_jn(-1,1)", lambda: be.bessel_jn(-1, 1.0)),
        ("bessel_k0(0)", lambda: be.bessel_k0(0.0)),
        ("ellipk(-0.1)", lambda: el.ellipk(-0.1)),
        ("zeta(1)", lambda: st.zeta(1.0)),
        ("zeta(1+0j)", lambda: st.zeta(1.0 + 0.0j)),
        ("bose_einstein(1,0)", lambda: st.bose_einstein(1.0, 0.0)),
        ("debye(0,1)", lambda: st.debye(0, 1.0)),
        ("debye(1,-1)", lambda: st.debye(1, -1.0)),
        ("polylog real z > 1", lambda: st.polylog(2.0, 2.0)),
        ("agm(-1,1)", lambda: ag.agm(-1.0, 1.0)),
        ("horner empty coeffs", lambda: po.horner([], 1.0)),
        ("clenshaw interval x_max <= x_min",
         lambda: po.clenshaw_chebyshev_interval([1.0], 0.5, 1.0, 1.0)),
        ("modified_lentz length mismatch",
         lambda: fr.modified_lentz([1.0, 1.0], [1.0, 1.0], 1.0)),
    ]
    for label, call in boundaries:
        _run(results, label, call, ValueError)

    # ---------------- array contract of the core evaluators ----------------
    xs = np.array([0.0, 0.5, 1.0])
    coeffs = [3.0, -0.7, 1.1, -0.4, 0.05]
    array_cases = [
        ("horner", lambda x: po.horner(coeffs, x)),
        ("horner_deriv p", lambda x: po.horner_deriv(coeffs, x)[0]),
        ("clenshaw_chebyshev", lambda x: po.clenshaw_chebyshev(coeffs, x)),
        ("clenshaw_interval",
         lambda x: po.clenshaw_chebyshev_interval(coeffs, x, 0.0, 1.0)),
    ]
    for label, fn in array_cases:
        got = fn(xs)
        want = np.array([float(fn(float(v))) for v in xs])
        ok = (isinstance(got, np.ndarray) and got.shape == xs.shape
              and got.dtype == np.float64 and np.array_equal(got, want))
        results.append((f"{label} 1D array matches scalar", ok,
                        "" if ok else f"got {got!r} want {want!r}"))
        _run(results, f"{label} rejects 2D array",
             lambda fn=fn: fn(np.zeros((2, 2))), ValueError)

    # modified_lentz with array-backed coefficients, evaluated at a 1D x
    a_arr = np.full(9, 1.0)
    b_arr = np.full(10, 1.0)
    got = fr.modified_lentz(a_arr, b_arr, xs)
    want = np.array([float(fr.modified_lentz(a_arr, b_arr, float(v))) for v in xs])
    ok = (isinstance(got, np.ndarray) and got.shape == xs.shape
          and got.dtype == np.float64 and np.array_equal(got, want))
    results.append(("modified_lentz 1D array matches scalar", ok,
                    "" if ok else f"got {got!r} want {want!r}"))
    _run(results, "modified_lentz rejects 2D x",
         lambda: fr.modified_lentz(a_arr, b_arr, np.zeros((2, 2))), ValueError)

    # ---------------- exact boundary values ----------------
    edge = [
        ("erf(0)=0", g.erf(0.0), 0.0),
        ("erfc(0)=1", g.erfc(0.0), 1.0),
        ("norm_cdf(0)=1/2", g.norm_cdf(0.0), 0.5),
        ("dawson(0)=0", g.dawson(0.0), 0.0),
        ("owens_t(0,1)=1/8", g.owens_t(0.0, 1.0), 0.125),
        ("fresnel_s(0)=0", ex.fresnel_s(0.0), 0.0),
        ("fresnel_c(0)=0", ex.fresnel_c(0.0), 0.0),
        ("gamma(1)=1", ga.gamma(1.0), 1.0),
        ("gammainc_lower(1,0)=0", ga.gammainc_lower(1.0, 0.0), 0.0),
        ("gammainc_upper(1,0)=1", ga.gammainc_upper(1.0, 0.0), 1.0),
        ("betainc(1,1,0)=0", ga.betainc(1.0, 1.0, 0.0), 0.0),
        ("betainc(1,1,1)=1", ga.betainc(1.0, 1.0, 1.0), 1.0),
        ("ellipk(0)=pi/2", el.ellipk(0.0), math.pi / 2.0),
        ("ellipe(0)=pi/2", el.ellipe(0.0), math.pi / 2.0),
        ("ellipe(1)=1", el.ellipe(1.0), 1.0),
        ("ellipf(0,0.5)=0", el.ellipf(0.0, 0.5), 0.0),
        ("jacobi_sn(0,0.5)=0", el.jacobi_sn(0.0, 0.5), 0.0),
        ("bessel_j0(0)=1", be.bessel_j0(0.0), 1.0),
        ("bessel_j1(0)=0", be.bessel_j1(0.0), 0.0),
        ("bessel_i0(0)=1", be.bessel_i0(0.0), 1.0),
        ("struve_h0(0)=0", be.struve_h0(0.0), 0.0),
        ("zeta(0)=-1/2", st.zeta(0.0), -0.5),
        ("debye(1,0)=1", st.debye(1, 0.0), 1.0),
        ("polylog(2,1)=pi^2/6", st.polylog(2.0, 1.0), math.pi ** 2 / 6.0),
    ]
    for label, got, want in edge:
        ok = abs(float(got) - want) <= 1e-15 * max(1.0, abs(want))
        results.append((label, ok, "" if ok else f"got {float(got)!r} want {want!r}"))

    # Infinite edge values where the function is defined as a limit (no exception).
    inf_cases = [("ei(0)=-inf", ex.ei(0.0), "-inf"),
                 ("gamma(0)=inf", ga.gamma(0.0), "inf"),
                 ("ellipk(1)=inf", el.ellipk(1.0), "inf")]
    for label, got, want in inf_cases:
        ok = math.isinf(float(got)) and (float(got) < 0) == (want.startswith("-"))
        results.append((label, ok, "" if ok else f"got {float(got)!r}"))

    # ---------------- report ----------------
    failed = [r for r in results if not r[1]]
    print("=" * 72)
    print("core + families — API contract summary")
    print("=" * 72)
    print(f"Checks           : {len(results)}")
    print(f"Passed           : {len(results) - len(failed)}")
    print(f"Failed           : {len(failed)}")
    print("-" * 72)
    if failed:
        print("FAILURES:")
        for name, _, detail in failed:
            print(f"  {name:44s} {detail}")
        print("-" * 72)
        return False
    print("All checks passed.")
    print("=" * 72)
    return True


if __name__ == "__main__":
    sys.exit(0 if run_all() else 1)
