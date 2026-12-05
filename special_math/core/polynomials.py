"""
special_math/core/polynomials.py
Horner + Chebyshev/Clenshaw evaluation primitives.

API choices (per spec):
- Coefficient ordering: ascending (coeffs[k] = coefficient of x**k).
- clenshaw_chebyshev: core recurrence on u in [-1, 1].
- clenshaw_chebyshev_interval: affine map x in [x_min,x_max] -> [-1,1], then clenshaw.
- Degree n = len(coeffs)-1 inferred from coefficient length; no separate degree arg.
- Inputs normalized to float64 at the boundary; supports Python float or 1D np.ndarray of
  float64. Vectorized over x where applicable.

Numerical discipline (aligned with the monograph Assumption and float64 budget):
- epsilon_mach ~ 2.2204e-16, normal min ~ 2.225e-308, subnormal min ~ 5e-324.
- Avoid unnecessary copies of large coefficient arrays; use in-place accumulators where
  the recurrence naturally allows it.
- Both relative and absolute error are reported in the validation suite so underflow near
  zeros does not create false failures.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

# ---------------------------------------------------------------------------
# float64 constants
# ---------------------------------------------------------------------------

_EPS = np.finfo(np.float64).eps          # ~ 2.220446049250313e-16
_FLOAT64_MIN = np.finfo(np.float64).tiny  # ~ 2.2250738585072014e-308
_FLOAT64_MAX = np.finfo(np.float64).max   # ~ 1.7976931348623157e+308

__all__ = [
    "horner",
    "horner_deriv",
    "clenshaw_chebyshev",
    "clenshaw_chebyshev_interval",
    "_EPS",
    "_FLOAT64_MIN",
    "_FLOAT64_MAX",
]


# ---------------------------------------------------------------------------
# Helper: coerce a scalar/array to a float64 ndarray and validate non-empty.
# ---------------------------------------------------------------------------

def _to_float64_array(x: ArrayLike) -> NDArray[np.float64]:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim > 1:
        raise ValueError("x must be a scalar or a 1D array")
    return arr


def _scalar_float64(x: float) -> np.float64:
    return np.float64(x)


# ---------------------------------------------------------------------------
# Horner evaluation (ascending coefficients)
#   coeffs[k] is the coefficient of x**k, k = 0..n
#
#   p(x) = c0 + c1 x + c2 x^2 + ... + cn x^n
#
# Horner form (ascending):
#   p = c[n]
#   for k from n-1 down to 0:
#       p = p * x + c[k]
# ---------------------------------------------------------------------------

def horner(coeffs: ArrayLike, x: ArrayLike) -> np.float64 | NDArray[np.float64]:
    """
    Evaluate p(x) = sum_{k=0..n} c_k x^k where c_k = coeffs[k] (ascending).

    Parameters
    ----------
    coeffs : array-like, shape (n+1,)
        Coefficients in ascending order.
    x : scalar or 1D array-like
        Evaluation point(s).

    Returns
    -------
    float64 or 1D ndarray of float64
        p(x) for each element of x.
    """
    c = np.asarray(coeffs, dtype=np.float64).ravel()
    if c.size == 0:
        raise ValueError("coeffs must be non-empty")
    x_arr = _to_float64_array(x)
    scalar_out = x_arr.ndim == 0

    acc = c[-1]
    for k in range(c.size - 2, -1, -1):
        acc = acc * x_arr + c[k]

    if scalar_out:
        return np.float64(acc.item())
    return acc


def horner_deriv(coeffs: ArrayLike, x: ArrayLike) -> tuple[np.float64, np.float64] | tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    Evaluate (p(x), p'(x)) in a single Horner pass.

    For ascending coefficients c[0]..c[n]:
      p(x)  = c[0] + c[1] x + c[2] x^2 + ... + c[n] x^n
      p'(x) = c[1] + 2 c[2] x + ... + n c[n] x^{n-1}

    Computed simultaneously by a forward recurrence so that derivative info is
    available cheaply for solver/stopping logic.

    Parameters
    ----------
    coeffs : array-like, shape (n+1,)
        Coefficients in ascending order.
    x : scalar or 1D array-like

    Returns
    -------
    (p, dp) : each either float64 or 1D ndarray of float64, matching x.
    """
    c = np.asarray(coeffs, dtype=np.float64).ravel()
    if c.size == 0:
        raise ValueError("coeffs must be non-empty")
    x_arr = _to_float64_array(x)
    scalar_out = x_arr.ndim == 0

    # Forward recurrence:
    #   p  = c[n] * x^(n) + ...  -> backward Horner
    #   dp = 0 initially, then dp = dp * x + current_term
    # Equivalent to evaluating both in one backward Horner-like pass.
    p = c[-1]
    dp = np.float64(0.0) if c.size == 1 else c[-1] * np.float64(c.size - 1)
    n = c.size - 1

    # Walk backward: at position k (k from n-1 down to 0), before multiplying by x,
    # the current polynomial for the tail is p = sum_{j=k+1..n} c[j] x^{j-(k+1)}.
    # Updating: p_new = p * x + c[k];  dp_new = dp * x + (k+1)*c[k+1] ??? see below.
    #
    # Standard approach: evaluate derivative via Horner-style on derivative coefficients:
    #   p'(x) = sum_{k=1..n} k*c[k] x^{k-1}
    # which is itself a polynomial of degree n-1 with coeffs d[k] = (k+1)*c[k+1], k=0..n-1.
    # We compute both with one backward sweep using the "quotient" method: at each step
    # p = c[k] + x * p_next, and dp accumulates the derivative of the tail.
    #
    # Concretely, maintain q = derivative of the tail polynomial T_k(x) = sum_{j=k..n} c[j] x^{j-k}.
    # Initial: T_n(x) = c[n] (constant) => q = 0.
    # Step k (k from n-1 down to 0): T_k = c[k] + x * T_{k+1}; q_k = q_{k+1} + (k+1)*c[k+1] * x^{k} ? 
    #
    # Simpler and numerically stable: compute derivative coeffs explicitly (cheap, O(n))
    # and run Horner twice in one loop.

    if n == 0:
        p = c[0]
        dp = np.float64(0.0)
        if scalar_out:
            return np.float64(p.item()), np.float64(dp.item())
        return p, dp

    # Derivative polynomial coefficients: d[0]..d[n-1] where d[k] = (k+1)*c[k+1]
    d = (np.arange(1, n + 1, dtype=np.float64) * c[1:]).astype(np.float64)

    p = c[-1]
    dp = d[-1]
    for k in range(n - 1, -1, -1):
        # At the start of iteration, p = sum_{j=k+1..n} c[j] x^{j-(k+1)}
        #                        dp = sum_{j=k+1..n} j*c[j] x^{j-(k+1)-1}  (degree n-(k+1)-1)
        p = p * x_arr + c[k]
        dp = dp * x_arr + d[k]

    if scalar_out:
        return np.float64(p.item()), np.float64(dp.item())
    return p, dp


# ---------------------------------------------------------------------------
# Chebyshev recurrence (Clenshaw) on u in [-1, 1]
#
#   S(u) = sum_{k=0..n} a_k T_k(u)
#
# Clenshaw:
#   b_{n+1} = 0, b_{n+2} = 0
#   for k = n down to 1:
#       b_k = 2 u b_{k+1} - b_{k+2} + a_k
#   S = a_0 + u b_1 - b_2
#
# Domain: u in [-1, 1] for numerical stability of the Chebyshev basis. Values
# outside [-1,1] may be fed in but the recurrence loses the usual Chebyshev
# conditioning benefit. The caller is responsible for the domain map when needed.
# ---------------------------------------------------------------------------

def clenshaw_chebyshev(
    coeffs: ArrayLike, u: ArrayLike
) -> np.float64 | NDArray[np.float64]:
    """
    Evaluate S(u) = sum_{k=0..n} a_k T_k(u) for u in [-1, 1].

    Parameters
    ----------
    coeffs : array-like, shape (n+1,)
        Chebyshev coefficients a_0..a_n in ascending order.
    u : scalar or 1D array-like
        Evaluation point(s) in [-1, 1].

    Returns
    -------
    float64 or 1D ndarray of float64
        S(u) for each element of u.
    """
    a = np.asarray(coeffs, dtype=np.float64).ravel()
    if a.size == 0:
        raise ValueError("coeffs must be non-empty")
    u_arr = _to_float64_array(u)
    scalar_out = u_arr.ndim == 0

    n = a.size - 1
    # Clenshaw recurrence; work with two running terms to avoid large intermediate arrays.
    if n == 0:
        out = np.broadcast_to(a[0], u_arr.shape)
        if scalar_out:
            return np.float64(out.item())
        return out

    b_next = np.float64(0.0)   # b_{k+2}
    b_curr = np.float64(0.0)   # b_{k+1}

    for k in range(n, 0, -1):
        # b_k = 2 u b_{k+1} - b_{k+2} + a_k
        b_new = np.float64(2.0) * u_arr * b_curr - b_next + a[k]
        b_next = b_curr
        b_curr = b_new

    out = a[0] + u_arr * b_curr - b_next
    if scalar_out:
        return np.float64(out.item())
    return out


def clenshaw_chebyshev_interval(
    coeffs: ArrayLike, x: ArrayLike, x_min: float, x_max: float
) -> np.float64 | NDArray[np.float64]:
    """
    Evaluate a Chebyshev expansion over x in [x_min, x_max] via an affine map
    u = (2*x - (x_min + x_max)) / (x_max - x_min) into [-1,1], then Clenshaw.

    This isolates the affine/mapping conditioning error from the recurrence error,
    so regime-boundary and stopping-criteria tests at u = ±1 map cleanly to
    x = x_min and x = x_max respectively.

    Parameters
    ----------
    coeffs : array-like, shape (n+1,)
        Chebyshev coefficients a_0..a_n (ascending).
    x : scalar or 1D array-like
        Evaluation point(s) in [x_min, x_max].
    x_min, x_max : float
        Interval endpoints. x_min < x_max is required (a zero-width interval is
        degenerate and not meaningful for a Chebyshev representation).
    """
    if x_max <= x_min:
        raise ValueError("x_max must be greater than x_min for an interval map")
    x_arr = _to_float64_array(x)
    scalar_out = x_arr.ndim == 0

    # Affine map to [-1, 1]: u = (2*x - (a+b)) / (b-a)
    # Affine map x in [x_min, x_max] -> u in [-1, 1]:
    #   u = (2*x - (x_min + x_max)) / (x_max - x_min)
    u = (np.float64(2.0) * x_arr - (x_min + x_max)) / np.float64(x_max - x_min)

    out = clenshaw_chebyshev(coeffs, u)
    if scalar_out:
        return np.float64(out.item())
    return out
