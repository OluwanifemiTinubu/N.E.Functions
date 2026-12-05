"""
special_math/core/fractions.py
Modified Lentz continued-fraction evaluation with robust zero-denominator guards
and convergence criteria aligned with the monograph's stopping rules.

Numerical discipline (per the monograph Assumption and float64 budget):
- epsilon_mach ~ 2.2204e-16.
- Guard tiny denominators: when a term is below ~1e-300, replace with a tiny but
  nonzero value to keep the modified Lentz recurrence well-conditioned.
- Convergence: stop when |C_k * D_k - 1| < tol, where C_k and D_k are the
  modified Lentz "C" and "D" terms. This is the standard Lentz convergence indicator.
- Cap iterations to avoid runaway evaluation in pathological tails.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

# ---------------------------------------------------------------------------
# float64 constants
# ---------------------------------------------------------------------------

_EPS = np.finfo(np.float64).eps
_FP64_MIN = np.finfo(np.float64).tiny  # ~2.225e-308

# Safeguard floor for denominators in modified Lentz: if a computed denominator
# falls below this magnitude, replace with a tiny nonzero value so the recurrence
# does not collapse.
#
# The monograph suggests ~1e-300, but that value is unusable here: guarding a zero
# denominator sets both C_k and D_k to 1/tiny, so the convergence test forms
# delta = C_k D_k = (1/tiny)^2 = 1e600, which overflows to inf and turns the whole
# recurrence into inf/nan.  Any tiny with 1/tiny^2 < 1.8e308 works, i.e. tiny >
# ~1.3e-155; 1e-150 is used, which is still far below any meaningful denominator and
# lets the recurrence recover and converge (verified by the zero_denom_guard case).
_TINY_DENOM = np.float64(1e-150)

# Convergence tolerance on |C_k D_k - 1|. Default favors float64 roundoff targets
# while remaining usable across parameter regimes; callers can tighten/loosen.
_DEFAULT_TOL = np.float64(3.0) * _EPS

# Maximum iterations before forced termination (safety cap).
_MAX_ITER = 2000

__all__ = [
    "modified_lentz",
    "_EPS",
    "_DEFAULT_TOL",
    "_MAX_ITER",
    "_TINY_DENOM",
]


# ---------------------------------------------------------------------------
# Modified Lentz evaluation
# ---------------------------------------------------------------------------

def modified_lentz(
    a: ArrayLike,
    b: ArrayLike,
    x: ArrayLike,
    tol: float | np.float64 | None = None,
    max_iter: int = _MAX_ITER,
    *,
    evaluate_term: callable | None = None,
) -> np.float64 | NDArray[np.float64]:
    """
    Evaluate a continued fraction via the modified Lentz method.

    The fraction is

        f = b_0(x) + a_1(x) / (b_1(x) + a_2(x) / (b_2(x) + ...))

    where the sequences a_k(x) and b_k(x) are supplied as callables (or arrays if
    they are independent of x) and k = 1, 2, ...

    Parameters
    ----------
    a : array-like or callable
        Numerator coefficients a_1, a_2, ... Either a 1D array (k-indexed, x-independent)
        or a callable a(k, x) -> float64.
    b : array-like or callable
        Denominator coefficients b_0, b_1, ... Either a 1D array (k-indexed, x-independent)
        or a callable b(k, x) -> float64.
    x : scalar or 1D array-like
        Evaluation point(s). If a and b are arrays (x-independent), the evaluation is
        vectorized over x. If a and b are callables, the implementation evaluates
        element-wise for scalar x (vectorizing over x is left to the caller).
    tol : float or float64, optional
        Convergence tolerance on |C_k * D_k - 1|. Default ~3*eps.
    max_iter : int, optional
        Maximum number of continued-fraction levels to evaluate. Default 2000.
    evaluate_term : callable, optional
        Optional hook for family-specific term evaluation; reserved for extensions
        where the a,b sequences are produced by a domain-specific recurrence. If None,
        the a/b arrays or callables are used directly.

    Returns
    -------
    float64 or 1D ndarray of float64
        The continued-fraction value f(x) for each x.

    Notes
    -----
    Modified Lentz:
      f_0 = b_0 (small f_0 guard: if b_0 == 0, set f_0 = tiny)
      C_0 = f_0
      D_0 = 1 / f_0  (guard: if f_0 == 0, D_0 = 1/tiny)
      For k = 1, 2, ...:
          D_k = b_k + a_k * D_{k-1}
          if D_k == 0: D_k = tiny
          C_k = b_k + a_k / C_{k-1}
          if C_k == 0: C_k = tiny
          D_k = 1 / D_k
          delta = C_k * D_k
          f_k = f_{k-1} * delta
          stop if |delta - 1| < tol
    """
    if tol is None:
        tol = float(_DEFAULT_TOL)

    x_in = np.asarray(x, dtype=np.float64)
    scalar_out = x_in.ndim == 0
    x_arr = x_in.ravel()

    # Decide mode: x-independent arrays (vectorized across x) vs x-dependent callables.
    if callable(a) or callable(b):
        # Element-wise over x (callables), then possibly squeeze to scalar.
        results = np.empty_like(x_arr)
        for i, xv in enumerate(x_arr):
            results[i] = _lentz_scalar(a, b, xv, float(tol), max_iter)
        if scalar_out:
            return np.float64(results.item())
        return results

    # x-independent arrays: borrow Lentz logic but broadcast over x in the scalar path.
    # a and b are 1D arrays indexed by k (b[0] = b_0, a[0] = a_1, b[1] = b_1, a[1] = a_2, ...).
    a_arr = np.asarray(a, dtype=np.float64).ravel()
    b_arr = np.asarray(b, dtype=np.float64).ravel()
    if b_arr.size == 0:
        raise ValueError("b sequence must be non-empty (b_0 required)")
    if a_arr.size != b_arr.size - 1:
        raise ValueError("a must have length len(b)-1 (a_1..a_n)")

    results = np.empty_like(x_arr)
    for i, xv in enumerate(x_arr):
        results[i] = _lentz_from_arrays(b_arr, a_arr, float(tol), max_iter)
    if scalar_out:
        return np.float64(results.item())
    return results


def _lentz_scalar(a, b, x, tol, max_iter):
    """
    Modified Lentz for scalar x with callable a(k,x)/b(k,x).

    Uses the standard initialization C_0 = b_0, D_0 = 0, h_0 = b_0.  Setting
    D_0 = 1/b_0 instead would make delta_1 = C_1 D_1 identically equal to 1 (because
    C_1 = b_1 + a_1/C_0 and D_1 = 1/(b_1 + a_1 D_0) coincide), so the convergence
    test would fire on the very first level and return b_0.
    """
    tiny = _TINY_DENOM

    b0 = np.float64(b(0, x))
    if b0 == 0.0:
        b0 = tiny

    c = b0 if b0 != 0.0 else tiny
    d = np.float64(0.0)
    h = b0

    for k in range(1, max_iter + 1):
        ak = np.float64(a(k, x))
        bk = np.float64(b(k, x))

        d = bk + ak * d
        if d == 0.0:
            d = tiny
        c = bk + ak / c
        if c == 0.0:
            c = tiny
        d = np.float64(1.0) / d

        delta = c * d
        h = h * delta

        if abs(delta - np.float64(1.0)) < tol:
            return h

    return h


def _lentz_from_arrays(b_arr, a_arr, tol, max_iter):
    """
    Modified Lentz for x-independent scalar sequences (array-backed).

    Standard initialization C_0 = b_0, D_0 = 0, h_0 = b_0 (see _lentz_scalar for why
    D_0 must not be 1/b_0).
    """
    tiny = _TINY_DENOM
    n = b_arr.size - 1  # number of a terms

    b0 = b_arr[0]
    if b0 == 0.0:
        b0 = tiny

    c = b0 if b0 != 0.0 else tiny
    d = np.float64(0.0)
    h = b0

    for k in range(1, min(n, max_iter) + 1):
        ak = a_arr[k - 1]
        bk = b_arr[k]

        d = bk + ak * d
        if d == 0.0:
            d = tiny
        c = bk + ak / c
        if c == 0.0:
            c = tiny
        d = np.float64(1.0) / d

        delta = c * d
        h = h * delta

        if abs(delta - np.float64(1.0)) < tol:
            return h

    return h
