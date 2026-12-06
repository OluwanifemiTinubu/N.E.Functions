# Non-Elementary Special Functions

A float64-first Python library of non-elementary special functions, built from the
first-principles specification in the accompanying monograph
(`Comprehensive Mathematical Monograph on Non-Elementary Special Functions.pdf`).

Every function is written as an explicit algorithm — series, continued fraction,
asymptotic expansion or quadrature — with a stated regime of use and error budget,
rather than delegated to a third-party implementation.

## Install

```bash
pip install -e ".[dev]"
```

`numpy` is the only runtime dependency; `mpmath` and `scipy` are test-only
references.

## Usage

```python
from special_math.families import gaussian, statistical

gaussian.erfc(20.0)             # 5.395865611607901e-176
gaussian.owens_t(1.0, 2.0)      # 0.0784681869930842
statistical.zeta(1 + 2j)        # (0.5981655697623817-0.3518547452178454j)
statistical.polylog(2.0, 1 + 1j)  # (0.6168502750680849+1.4603621167531193j)
statistical.polylog(2.0, 1e6 + 1e6j)  # any z off the cut [1, inf)
```

## Layout

The package lives under `src/`, so the repository root holds only the monograph,
tooling and packaging metadata and nothing can be imported by accident without being
installed (or `src/` being on `sys.path`, which the two driver scripts arrange).

| Path | Contents |
| --- | --- |
| `src/special_math/_scaling.py` | float64 facts used everywhere: `EPS`, `EULER_GAMMA`, the `exp` overflow bound, compensated `exp(-x^2)` |
| `src/special_math/_types.py` | input coercion: real scalar or 1D array → float64, exact `Decimal` |
| `src/special_math/core/` | shared machinery: polynomials, continued fractions, AGM, quadrature nodes |
| `src/special_math/families/` | gaussian, exponential, gamma, elliptic, bessel, statistical |
| `src/special_math/validation/` | per-module suites checked against mpmath / scipy |
| `src/special_math/run_validation.py` | runs every suite |
| `src/special_math/bench.py` | accuracy + timing benchmark, with an accuracy gate |

## Validation

```bash
python src/special_math/run_validation.py        # all suites
python src/special_math/bench.py                 # timings and measured relative error
python src/special_math/bench.py --check         # fail if any case exceeds 1e-12
```

Targets are relative error of ~10–50 machine epsilons on well-conditioned arguments;
points on a conditioning boundary (near a zero, a cancellation) are additionally
compared in absolute terms so that they do not produce false failures.

CI runs the validation suites and the accuracy gate on Python 3.12 and 3.13. Timings
are printed but deliberately not gated: wall-clock on a shared runner fails at random
rather than on a regression, whereas accuracy is deterministic.

## Building the monograph

```bash
make
```
