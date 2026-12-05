"""
special_math/families/elliptic.py
Family 4: Elliptic integrals and Jacobi elliptic functions.

MODULUS CONVENTION.  Everything here takes the MODULUS k (0 <= k < 1), matching the
monograph's K(k), E(k), F(phi,k), sn(u,k).  This differs from numpy/scipy, whose
`ellipk(m)`/`ellipfun` take the PARAMETER m = k^2; the validation suite converts.

Functions:
- ellipk(k), ellipe(k)                  complete K(k), E(k)
- ellipf(phi, k)                        incomplete F(phi, k)
- ellipe_inc(phi, k)                    incomplete E(phi, k)
- ellippi(n, phi, k)                    incomplete Pi(n; phi, k)
- jacobi_sn/cn/dn(u, k)                 Jacobi elliptic functions

Algorithms (monograph §Family 4):
- K(k) = pi/(2 AGM(1, sqrt(1-k^2))), and Legendre's AGM sum for E(k).
- Incomplete integrals through Carlson's symmetric forms R_F, R_D, R_J with amplitude
  reduction phi = m pi + psi (|psi| <= pi/2).
- Jacobi functions by descending Landen (Gauss) transformation, i.e. running the AGM
  upward and unfolding the amplitude downward.
"""
from __future__ import annotations

import math

import numpy as np

from ..core.elliptic_agm import agm, carlson_rf, carlson_rd, carlson_rj

_EPS = np.finfo(np.float64).eps
_HALF_PI = 0.5 * math.pi

__all__ = [
    "ellipk",
    "ellipe",
    "ellipf",
    "ellipe_inc",
    "ellippi",
    "jacobi_sn",
    "jacobi_cn",
    "jacobi_dn",
]


# ---------------------------------------------------------------------------
# Complete integrals via AGM
# ---------------------------------------------------------------------------

def ellipk(k: float) -> np.float64:
    """Complete elliptic integral of the first kind K(k), modulus k in [0, 1)."""
    k = float(k)
    if k < 0.0 or k >= 1.0:
        if k == 1.0:
            return np.float64(float("inf"))
        raise ValueError("ellipk requires 0 <= k < 1")
    a = float(agm(1.0, math.sqrt(1.0 - k * k)))
    return np.float64(_HALF_PI / a)


def ellipe(k: float) -> np.float64:
    """
    Complete elliptic integral of the second kind E(k), modulus k in [0, 1].

    Legendre's AGM relation:
        E = K * (1 - sum_{n>=0} 2^{n-1} c_n^2)
    where a_0 = 1, b_0 = sqrt(1-k^2), c_0 = k and c_{n+1} = (a_n - b_n)/2.
    """
    k = float(k)
    if k < 0.0 or k > 1.0:
        raise ValueError("ellipe requires 0 <= k <= 1")
    if k == 1.0:
        return np.float64(1.0)

    a = 1.0
    b = math.sqrt(1.0 - k * k)
    c = k
    total = 0.0
    factor = 0.5           # 2^{n-1} at n = 0
    for _ in range(60):
        total += factor * c * c
        a_next = 0.5 * (a + b)
        b_next = math.sqrt(a * b)
        c_next = 0.5 * (a - b)
        a, b, c = a_next, b_next, c_next
        factor *= 2.0
        if abs(c) <= _EPS * abs(a):
            break

    K = _HALF_PI / a
    return np.float64(K * (1.0 - total))


# ---------------------------------------------------------------------------
# Incomplete integrals via Carlson
# ---------------------------------------------------------------------------

def _amplitude_reduce(phi: float) -> tuple[int, float]:
    """Write phi = m*pi + psi with |psi| <= pi/2."""
    m = math.floor((phi + _HALF_PI) / math.pi)
    psi = phi - m * math.pi
    return int(m), psi


def ellipf(phi: float, k: float) -> np.float64:
    """
    Incomplete elliptic integral of the first kind
        F(phi, k) = int_0^phi dt / sqrt(1 - k^2 sin^2 t).

    Amplitude reduction handles |phi| > pi/2; F is odd in phi and linear in m.
    """
    m, psi = _amplitude_reduce(float(phi))
    k = float(k)
    if k < 0.0 or k > 1.0:
        raise ValueError("ellipf requires 0 <= k <= 1")

    if psi == 0.0:
        return np.float64(2.0 * m * float(ellipk(k)) if m else 0.0)

    s = math.sin(psi)
    c = math.cos(psi)
    k2 = k * k
    rf = float(carlson_rf(c * c, 1.0 - k2 * s * s, 1.0))
    val = s * rf
    return np.float64(2.0 * m * float(ellipk(k)) + val)


def ellipe_inc(phi: float, k: float) -> np.float64:
    """
    Incomplete elliptic integral of the second kind
        E(phi, k) = int_0^phi sqrt(1 - k^2 sin^2 t) dt.
    """
    m, psi = _amplitude_reduce(float(phi))
    k = float(k)
    if k < 0.0 or k > 1.0:
        raise ValueError("ellipe_inc requires 0 <= k <= 1")

    if psi == 0.0:
        return np.float64(2.0 * m * float(ellipe(k)) if m else 0.0)

    s = math.sin(psi)
    c = math.cos(psi)
    k2 = k * k
    rf = float(carlson_rf(c * c, 1.0 - k2 * s * s, 1.0))
    rd = float(carlson_rd(c * c, 1.0 - k2 * s * s, 1.0))
    val = s * rf - (k2 / 3.0) * s ** 3 * rd
    return np.float64(2.0 * m * float(ellipe(k)) + val)


def ellippi_complete(n: float, k: float) -> np.float64:
    """Complete elliptic integral of the third kind Pi(n; pi/2, k)."""
    n = float(n)
    k = float(k)
    if k < 0.0 or k > 1.0:
        raise ValueError("ellippi requires 0 <= k <= 1")
    k2 = k * k
    rf = float(carlson_rf(0.0, 1.0 - k2, 1.0))
    rj = float(carlson_rj(0.0, 1.0 - k2, 1.0, 1.0 - n))
    return np.float64(rf + (n / 3.0) * rj)


def ellippi(n: float, phi: float, k: float) -> np.float64:
    """
    Incomplete elliptic integral of the third kind
        Pi(n; phi, k) = int_0^phi dt / ((1 - n sin^2 t) sqrt(1 - k^2 sin^2 t)).

    Carlson form:
        Pi = sin(psi) R_F(c^2, 1-k^2 s^2, 1)
             + (n/3) sin^3(psi) R_J(c^2, 1-k^2 s^2, 1, 1 - n s^2)
    """
    m, psi = _amplitude_reduce(float(phi))
    n = float(n)
    k = float(k)
    if k < 0.0 or k > 1.0:
        raise ValueError("ellippi requires 0 <= k <= 1")
    # pi-periodicity: Pi(n; phi + m pi, k) = Pi(n; phi, k) + 2m Pi(n; pi/2, k)
    complete_part = 2.0 * m * float(ellippi_complete(n, k)) if m else 0.0

    if psi == 0.0:
        return np.float64(complete_part)

    s = math.sin(psi)
    c = math.cos(psi)
    k2 = k * k
    y = 1.0 - k2 * s * s
    rf = float(carlson_rf(c * c, y, 1.0))
    p = 1.0 - n * s * s
    rj = float(carlson_rj(c * c, y, 1.0, p))
    val = s * rf + (n / 3.0) * s ** 3 * rj
    return np.float64(complete_part + val)


# ---------------------------------------------------------------------------
# Jacobi elliptic functions
# ---------------------------------------------------------------------------

def _landen_chain(k: float):
    """
    Gauss descending-Landen chain:
        a_0 = 1, b_0 = sqrt(1-k^2), c_0 = k,
        a_{n+1} = (a_n + b_n)/2, b_{n+1} = sqrt(a_n b_n), c_{n+1} = (a_n - b_n)/2.
    Returns (a_list, c_list) up to the point where c_n has converged.
    """
    a_list = [1.0]
    c_list = [k]
    a = 1.0
    b = math.sqrt(1.0 - k * k)
    c = k
    for _ in range(60):
        a_next = 0.5 * (a + b)
        b_next = math.sqrt(a * b)
        c_next = 0.5 * (a - b)
        a_list.append(a_next)
        c_list.append(c_next)
        a, b, c = a_next, b_next, c_next
        if abs(c) <= _EPS * abs(a):
            break
    return a_list, c_list


def _jacobi_amplitudes(u: float, k: float):
    """
    Unfold the amplitude: phi_N = 2^N a_N u, then
        phi_{n-1} = (phi_n + arcsin((c_n/a_n) sin phi_n)) / 2,  n = N..1.
    Returns (phi_0, phi_1) or (phi_0, None) when k = 0.
    """
    k = float(k)
    if k == 0.0:
        return u, None
    if k == 1.0:
        # sn = tanh(u), cn = dn = sech(u): amplitude is the Gudermannian.
        return math.atan(math.sinh(u)), None

    a_list, c_list = _landen_chain(k)
    n_last = len(a_list) - 1
    phi = (2.0 ** n_last) * a_list[-1] * u

    for n in range(n_last, 0, -1):
        c_n = c_list[n]
        a_n = a_list[n]
        phi = 0.5 * (phi + math.asin(max(-1.0, min(1.0, (c_n / a_n) * math.sin(phi)))))

    return phi, None


def jacobi_sn(u: float, k: float) -> np.float64:
    """Jacobi sn(u, k), modulus k in [0, 1]."""
    phi, _ = _jacobi_amplitudes(float(u), k)
    return np.float64(math.sin(phi))


def jacobi_cn(u: float, k: float) -> np.float64:
    """Jacobi cn(u, k)."""
    phi, _ = _jacobi_amplitudes(float(u), k)
    return np.float64(math.cos(phi))


def jacobi_dn(u: float, k: float) -> np.float64:
    """
    Jacobi dn(u, k) = sqrt(1 - k^2 sn^2) = cos(phi_0)/cos(phi_1 - phi_0).

    Computed from the amplitude pair one level up the Landen chain, which is what
    "descending Landen phase back-substitution" refers to.
    """
    k = float(k)
    if k == 0.0:
        return np.float64(1.0)
    if k == 1.0:
        return np.float64(1.0 / math.cosh(float(u)))

    a_list, c_list = _landen_chain(k)
    n_last = len(a_list) - 1
    phi = (2.0 ** n_last) * a_list[-1] * u

    phis = [phi]
    for n in range(n_last, 0, -1):
        c_n = c_list[n]
        a_n = a_list[n]
        phi = 0.5 * (phi + math.asin(max(-1.0, min(1.0, (c_n / a_n) * math.sin(phi)))))
        phis.append(phi)

    phi0 = phis[-1]
    phi1 = phis[-2] if len(phis) >= 2 else phi0
    return np.float64(math.cos(phi0) / math.cos(phi1 - phi0))
