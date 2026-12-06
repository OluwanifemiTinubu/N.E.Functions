"""
Gauss-Legendre nodes for the quadrature used in the two families that need it.

Both copies of this were one-liners around `leggauss`, but the properties that matter
are not local to either caller: the nodes are built by Newton iteration on the
Legendre polynomial, which costs ~200 us, so an uncached call would dominate the very
regimes the two functions were tuned to be cheap in (a crossover Fermi-Dirac
evaluation is ~50 us in total).  Caching one definition here also keeps the node set
from drifting, since the truncation error of both integrators is stated for these
exact nodes.
"""
from __future__ import annotations

import functools

import numpy as np

__all__ = ["gauss_legendre"]


@functools.lru_cache(maxsize=8)
def gauss_legendre(npts: int):
    """Nodes and weights for npts-point Gauss-Legendre quadrature on [-1, 1]."""
    return np.polynomial.legendre.leggauss(npts)
