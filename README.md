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

## Complex arguments

Only two functions take a complex argument. Everything else converts its input to
float64 and raises `TypeError` for a complex value. This is measured, not inferred:
the 58 public functions were called with `1.3 + 0.4j` in every real argument slot
(82 calls; `polylog`'s two slots and `zeta`'s one accept it and are checked
separately). The API suite pins this contract.

| Accept a complex argument | Raises `TypeError` |
| --- | --- |
| `statistical.polylog(s, z)` — complex `s` and/or `z`, any `z` off `[1, inf)` | every other public function |
| `statistical.zeta(s)` — complex `s`, `|Im s| <~ 100` | |

`polylog` also takes a real `s` with a complex `z`. A **real** `z > 1` raises
`ValueError`, because the real function is not defined there; pass a complex `z`
with a zero imaginary part instead.

## Layout

The package lives under `src/`, so the repository root holds only the monograph,
tooling and packaging metadata and nothing can be imported by accident without being
installed (or `src/` being on `sys.path`, which the two driver scripts arrange).

| Path | Contents |
| --- | --- |
| `src/special_math/_scaling.py` | float64 facts used everywhere: `EPS`, `EULER_GAMMA`, the `exp` overflow bound, compensated `exp(-x^2)` |
| `src/special_math/_types.py` | input coercion for the core evaluators: real scalar or 1D array → float64, exact `Decimal` |
| `src/special_math/core/` | shared machinery: polynomials, continued fractions, AGM, quadrature nodes |
| `src/special_math/families/` | gaussian, exponential, gamma, elliptic, bessel, statistical |
| `src/special_math/validation/` | per-module suites checked against mpmath / scipy |
| `src/special_math/run_validation.py` | runs every suite |
| `src/special_math/bench.py` | accuracy + timing benchmark, with an accuracy gate |

## Comparison with scipy

On the 33 rows where both libraries have the function, accuracy against mpmath at 60 digits is
within `1e-14` for both, and `scipy` is faster in every row — from 1.2x
(`jacobi_sn`) to 75x (`bessel_k0e`, `bessel_k0`). This library is the more accurate of the two
where it matters at the edges (`ci`, `bessel_y0`, `airy_ai` for negative `x`,
`struve_h0`, `polylog`). The measured table, with the argument conventions that differ between
the two, is in [`USAGE.md`](USAGE.md).

## Validation

```bash
python src/special_math/run_validation.py        # all suites
python src/special_math/bench.py                 # timings and measured relative error
python src/special_math/bench.py --check         # fail if any case exceeds 1e-12
```

[`USAGE.md`](USAGE.md) gives one engineering and one mathematics example per
family, with the value each call returns.

Two things stop the suites from resting on a single engine. Thirteen values are pinned
as the decimals printed by a published source, with the OEIS A-numbers listed in
`reference_values.py`, instead of being recomputed by mpmath; a convention that mpmath
and this library share still shows up there. All thirteen agree to `8.3e-16`. And
checks that can only compare a residual — Wronskians, ODEs, recurrence relations — are
judged in absolute terms, kept out of the relative-error column, and bounded from the
measured worst case rather than guessed.

Targets are relative error of ~10–50 machine epsilons on well-conditioned arguments;
points on a conditioning boundary (near a zero, a cancellation) are additionally
compared in absolute terms so that they do not produce false failures.

An API suite pins the input-type contract (complex is rejected outside `polylog` and
`zeta`), the 1D-array path of the core evaluators, the documented `ValueError`
boundaries and the exact values at the edges of each domain.

CI runs the validation suites and the accuracy gate on Python 3.12 and 3.13. Timings
are printed but deliberately not gated: wall-clock on a shared runner fails at random
rather than on a regression, whereas accuracy is deterministic.

## Building the monograph

```bash
make
```
