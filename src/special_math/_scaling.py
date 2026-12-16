"""
Float64 constants, and the scaling guards that are defined in terms of them.

Everything here is a property of IEEE-754 binary64 rather than of any one function
family, so it is defined once instead of being re-derived in each module:

    EPS           unit roundoff (2**-52), the tolerance every series and continued
                  fraction in the library stops at
    EULER_GAMMA   Euler-Mascheroni constant, exact to within an ulp
    DBL_MAX       largest finite binary64
    LN_DBL_MAX    exp() overflow threshold: exp(x) is finite iff x <= LN_DBL_MAX

This matters for the monograph's error budgets: when a regime is described as sitting
"a few EPS" from the true value, this is the EPS the validation suites measure
against, and a single definition keeps those notes and the code in step.

exp_neg_square lives here for the same reason.  exp(-x^2) is needed by more than one
family, and the fma compensation that keeps it accurate at large x should not be
re-derived (or forgotten) at each call site.
"""
from __future__ import annotations

import math

import numpy as np

#: Unit roundoff of binary64, 2**-52 ~ 2.22e-16.
EPS: float = float(np.finfo(np.float64).eps)

#: Euler-Mascheroni constant.  The literal below is bumped from its correctly
#: rounded float64 value by less than one ulp, which is far inside the budgets the
#: library quotes.
EULER_GAMMA: float = 0.57721566490153286060651209008240243104215933593992

#: Largest finite binary64 and the argument above which exp() overflows.
DBL_MAX: float = float(np.finfo(np.float64).max)
LN_DBL_MAX: float = math.log(DBL_MAX)      # 709.782712893384


def exp_neg_square(x: float) -> float:
    """
    Accurate exp(-x^2) for large |x|.

    Squaring in float64 introduces a relative error of ~2 eps in x^2, i.e. an
    absolute error of ~2 eps * x^2 in the exponent.  At x = 26 that is ~1.5e-13 and
    `exp` amplifies it one-for-one into the relative error of the result, which alone
    would blow the 10-50 eps budget.  Recovering the exact rounding error of the
    square with fma and folding it back in restores full precision.
    """
    xf = float(x)
    p = xf * xf
    if hasattr(math, "fma"):
        err = math.fma(xf, xf, -p)     # exact: p + err == x^2
    else:                             # pragma: no cover - Python < 3.13
        # Dekker's two-product: split xf into two 26-bit halves so every product
        # is exact, then recover the rounding error of xf * xf.
        split = 134217729.0 * xf       # 2**27 + 1
        hi = split - (split - xf)
        lo = xf - hi
        err = ((hi * hi - p) + 2.0 * hi * lo) + lo * lo
    return math.exp(-p) * (1.0 - err)
