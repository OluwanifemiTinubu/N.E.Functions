"""
Input coercion shared by every module: the one place the float64 contract is stated.

The core evaluators that use this module (`horner`, `clenshaw_chebyshev`,
`clenshaw_chebyshev_interval`, `modified_lentz`) accept a real scalar or a 1D
array-like and return float64; the family functions take a real scalar.  Rather than
repeat `np.asarray(..., dtype=np.float64)` plus a dimensionality check in each of
those core evaluators — where the checks quietly drift apart — those conversions live
here.

None of this changes a value.  The array conversion is a cast (or a view when the
input is already float64), and `Decimal(float)` is exact for every binary64 number,
which is what the series guarded by decimal arithmetic rely on: they must see the
same argument the caller supplied, not a decimal re-reading of its shortest repr.
"""
from __future__ import annotations

from decimal import Decimal

import numpy as np
from numpy.typing import ArrayLike, NDArray


def as_array_1d(x: ArrayLike, name: str = "x") -> NDArray[np.float64]:
    """
    Coerce to a float64 array that is 0-d (scalar input stays 0-d) or 1-D.

    Higher ranks are rejected rather than silently flattened, so a caller who passes a
    2D grid gets an error instead of a wrong-shaped answer.
    """
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim > 1:
        raise ValueError(f"{name} must be a scalar or a 1D array")
    return arr


def as_decimal(x: float) -> Decimal:
    """Exact Decimal for a binary64 value (see module docstring)."""
    return Decimal(float(x))
