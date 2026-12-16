# Using `special_math`

This library gives float64 values for non-elementary special functions. Each
function is written out as an algorithm — a series, a continued fraction, an
asymptotic expansion, or a quadrature. Each one has a stated range where it is
used.

Every number in this file was produced by a run of the code in it. The check
value comes from `mpmath` at 60 digits, or from a direct numerical integral
where `mpmath` uses a different convention.

```python
from special_math.families import gaussian, exponential, gamma
from special_math.families import elliptic, bessel, statistical
```

**Conventions to know first**

- `elliptic` takes the **modulus** `k`. `numpy` and `scipy` take the
  **parameter** `m = k²`. Convert before you compare.
- `fresnel_s` and `fresnel_c` are the **unnormalised** integrals
  `∫₀ˣ sin(t²) dt` and `∫₀ˣ cos(t²) dt`. `scipy.special.fresnel` is normalised.
- `polylog` takes a **complex** `z`. A real `z > 1` raises `ValueError`.
- Only `polylog` and `zeta` accept a complex argument. All other functions
  raise `TypeError`. See the table in `README.md`.

---

## 1. gaussian — probability and error functions

**Engineering.** A radio link fails when the noise exceeds the signal. The
margin is often written with `erfc`. At 26 the value is below the smallest
normal float64, and the function still returns it.

```python
gaussian.erfc(5.0)    # 1.5374597944280345e-12
gaussian.erfc(26.0)   # 5.663192408856143e-296
gaussian.norm_cdf(1.96)   # 0.9750021048517794
```

**Mathematics.** `owens_t(h, a)` gives Owen's T, the probability that a
standard bivariate normal pair lands in a region bounded by a line. It is also
the tool for the bivariate normal CDF.

```python
gaussian.owens_t(1.0, 2.0)   # 0.0784681869930842
gaussian.dawson(1.0)         # 0.5380795069127683   (ref 0.5380795069127684)
```

Dawson's integral obeys `F'(x) + 2xF(x) = 1`. It appears in heat conduction and
in the Voigt profile.

## 2. exponential — diffraction and transients

**Engineering.** Knife-edge diffraction uses the Fresnel integrals. Put an
obstacle between a transmitter and a receiver and the field is a Fresnel
integral of the clearance.

```python
exponential.fresnel_s(1.0)   # 0.3102683017233811
exponential.fresnel_c(1.0)   # 0.904524237900272
exponential.si(3.0)          # 1.8486525279994683
exponential.ci(3.0)          # 0.11962978600800032
```

`si` and `ci` give the step response of a filter with a flat passband.

**Mathematics.** `li(x)` counts primes in the sense of the Prime Number
Theorem. `Li(x)` is the offset form with the singularity moved.

```python
exponential.li(1e6)   # 78627.54915946214
exponential.ei(2.0)   # 4.95423435600189
```

## 3. gamma — reliability and statistics

**Engineering.** `log_gamma` keeps working past the point where `gamma`
overflows float64, near `z = 171.6`. Use it for Poisson and gamma models, and
for Weibull failure times.

```python
gamma.log_gamma(171.6)      # 709.6573587630564
gamma.digamma(10.0)         # 2.251752589066721
gamma.gammainc_q(2.0, 5.0)  # 0.0404276819945128
gamma.log_beta(2.0, 3.0)    # -2.4849066497880004
```

`gammainc_q` is the upper tail, so it gives a p-value directly with no
subtraction.

**Mathematics.** `digamma` is `ψ(z) = d/dz ln Γ(z)`. It is the derivative term
in the Stirling series and in the Bernoulli expansions in this library.

## 4. elliptic — pendulum and large deflection

**Engineering.** A pendulum at 90° is far from the small-angle answer.

```python
import math
L, g, theta = 1.0, 9.80665, math.pi / 2
T = 4 * math.sqrt(L / g) * elliptic.ellipk(math.sin(theta / 2))
# T = 2.3682463462860097 s,   small-angle 2π√(L/g) = 2.0064092925890407 s
```

That is 18% longer. The same function gives the large-deflection shape of a
beam, tape spring, or deployable boom.

**Mathematics.** The complete and incomplete integrals.

```python
elliptic.ellipk(0.5)                  # 1.685750354812596   (K, modulus k=0.5)
elliptic.ellipe(0.5)                  # 1.4674622093394272
elliptic.ellipf(math.pi / 3, 0.5)     # 1.089550670051885
elliptic.jacobi_sn(1.0, 0.5)          # 0.8226355781298623
```

## 5. bessel — drums, cylinders, waveguides

**Engineering.** The first zero of `J₀` sets the fundamental mode of a circular
drum or the cut-off of a circular waveguide.

```python
bessel.bessel_j0(2.404825557695773)   # -6.10876525973673e-17   (a zero of J0)
bessel.bessel_k0(5.0)                 # 0.0036910983340425942  (cylinder cooling)
bessel.airy_ai(0.0)                   # 0.3550280538878172
bessel.airy_ai(-5.0)                  # 0.35076100902411433
```

**Mathematics.** `airy_ai` and `airy_bi` solve `y'' = xy`. `struve_h0` is the
particular integral of the inhomogeneous Bessel equation.

```python
bessel.bessel_y0(1.0)   # 0.08825696421567696
bessel.struve_h0(2.0)   # 0.7908588495080955
```

## 6. statistical — quantum gases and the polylogarithm

**Engineering.** `fermi_dirac` is the carrier integral of semiconductor physics.
`debye` gives the lattice heat capacity. `bose_einstein` gives photon and
quantum-gas statistics.

```python
statistical.fermi_dirac(0.5, 5.0)   # 8.844208895242952
statistical.debye(3, 0.6)           # 0.7929233676704612
statistical.bose_einstein(2.0, -1.0)  # 0.38699542421019967
```

Fermi–Dirac and the polylogarithm are one function on two sides of `z = 0`:
`F_j(x) = −Li_{j+1}(−eˣ)`. The library uses this to check one path against the
other:

```python
statistical.fermi_dirac(1.0, 10.0)          # 51.644888667433726
-statistical.polylog(2.0, -math.exp(10.0))  # 51.644888667433726
```

**Mathematics.** `polylog` at complex order is the function that most libraries
do not have. `zeta` takes a complex argument too.

```python
statistical.polylog(2.0, 1 + 1j)   # (0.6168502750680849+1.4603621167531193j)
statistical.polylog(1.5, 0.5)      # 0.6248370208199138
statistical.polylog(2 + 1j, 0.3)   # (0.3187547232457748-0.01766820465063869j)
statistical.zeta(2.0)              # 1.6449340668482266   (π²/6 = 1.6449340668482264)
statistical.zeta(0.5 + 14.134725141734693j)   # |value| = 2.8e-15, a zero of zeta
```

That last one sits on the first non-trivial zero of the zeta function. The
result is not exactly 0: the argument is only accurate to float64, so the value
is the distance from the zero, around 10⁻¹⁵.

---

## How it compares with `scipy.special`

Both libraries were measured against `mpmath` at 60 digits on the same points.
The time is the median of 200 calls, on one machine, Python 3.14.4,
numpy 2.3.5, scipy 1.18.1. The point column gives the argument, or arguments,
used for each row.

Read the two error columns together with the two time columns. The errors are
all below `1e-14`, so both libraries are accurate. `scipy` is faster in every
row.

| function | point | ours: error | time | scipy: error | time |
| --- | --- | --- | --- | --- | --- |
| erf | 1.0 | 2.9e-17 | 14.1 µs | 1.0e-16 | 1.1 µs |
| erfc | 5.0 | 2.1e-16 | 31.6 µs | 7.6e-17 | 1.2 µs |
| dawson | 1.0 | 2.4e-16 | 11.9 µs | 3.3e-17 | 1.1 µs |
| owens_t | (1.0, 2.0) | 1.2e-15 | 64.5 µs | 1.8e-16 | 1.8 µs |
| ei | 3.0 | 5.4e-17 | 18.0 µs | 5.4e-17 | 1.5 µs |
| e1 | 0.5 | 5.6e-17 | 4.6 µs | 5.6e-17 | 1.3 µs |
| li | 1e6 | 3.3e-16 | 36.2 µs | 3.3e-16 | 1.8 µs |
| si | 3.0 | 4.1e-17 | 45.6 µs | 8.0e-17 | 2.2 µs |
| ci | 3.0 | 2.6e-17 | 118.9 µs | 2.9e-15 | 2.3 µs |
| fresnel_s | 1.0 | 1.4e-18 | 28.1 µs | 1.8e-16 | 2.7 µs |
| fresnel_c | 1.0 | 5.4e-17 | 27.4 µs | 1.8e-16 | 2.7 µs |
| log_gamma | 10.0 | 4.1e-17 | 1.8 µs | 4.1e-17 | 1.1 µs |
| gamma | 2.5 | 1.8e-15 | 2.6 µs | 1.5e-18 | 1.1 µs |
| digamma | 10.0 | 7.8e-17 | 2.9 µs | 7.8e-17 | 1.1 µs |
| gammainc_p | (2.5, 1.2) | 1.9e-15 | 7.0 µs | 4.7e-17 | 1.7 µs |
| gammainc_q | (2.5, 1.2) | 5.4e-16 | 10.1 µs | 2.3e-17 | 1.6 µs |
| log_beta | (2.0, 3.0) | 1.8e-17 | 3.2 µs | 1.8e-17 | 1.6 µs |
| betainc | (2.0, 3.0, 0.5) | 0.0 | 19.1 µs | 0.0 | 2.0 µs |
| ellipk | 0.5 | 5.7e-18 | 5.3 µs | 5.7e-18 | 1.2 µs |
| ellipe | 0.5 | 1.0e-17 | 2.3 µs | 1.0e-17 | 1.2 µs |
| ellipf | (pi/3, 0.5) | 2.8e-16 | 33.5 µs | 7.4e-17 | 1.9 µs |
| jacobi_sn | (1.0, 0.5) | 4.6e-17 | 4.6 µs | 4.6e-17 | 3.8 µs |
| bessel_j0 | 2.0 | 2.7e-17 | 53.1 µs | 2.2e-16 | 1.1 µs |
| bessel_y0 | 1.0 | 2.6e-17 | 199.5 µs | 1.3e-16 | 1.2 µs |
| bessel_jn(3) | 2.0 | 3.2e-17 | 12.6 µs | 2.5e-16 | 2.3 µs |
| bessel_i0 | 1.0 | 1.2e-16 | 2.1 µs | 1.2e-16 | 1.3 µs |
| bessel_k0 | 5.0 | 1.3e-17 | 161.8 µs | 1.3e-17 | 1.2 µs |
| bessel_k0e | 5.0 | 5.3e-17 | 164.4 µs | 5.3e-17 | 1.2 µs |
| airy_ai | 0.0 | 5.8e-17 | 16.7 µs | 5.8e-17 | 2.9 µs |
| airy_ai(-x) | -5.0 | 4.1e-17 | 104.1 µs | 2.8e-16 | 3.0 µs |
| struve_h0 | 2.0 | 4.6e-17 | 73.7 µs | 9.4e-17 | 13.2 µs |
| polylog(2,x) | 0.5 | 9.0e-17 | 22.1 µs | 1.6e-15 | 1.2 µs |
| zeta | 2.0 | 1.2e-16 | 10.3 µs | 1.2e-16 | 2.1 µs |

Where this library is more accurate at these points: `erf`, `si`, `ci`,
`fresnel_s`, `fresnel_c`, `bessel_j0`, `bessel_y0`, `bessel_jn`, `airy_ai(-x)`,
`struve_h0` and `polylog`. The largest gap is `ci`, where `scipy` is off by
`2.9e-15`. On `ei`, `e1`, `li`, `log_gamma`, `digamma`, `log_beta`, `betainc`,
`ellipk`, `ellipe`, `jacobi_sn`, `bessel_i0`, `bessel_k0`, `bessel_k0e`,
`airy_ai` and `zeta` the two libraries agree to the measured error.

Where this library is less accurate: `erfc`, `dawson`, `owens_t`, `gamma`,
`gammainc_p`, `gammainc_q`, `ellipf`. The worst is `gammainc_p` at `1.9e-15`.

Where it loses: speed, in every row. The largest gaps are `bessel_y0` (166×),
`bessel_k0e` (137×), `bessel_k0` (135×), `ci` (52×), `bessel_j0` (48×),
`owens_t` (36×) and `airy_ai(-x)` (35×). The smallest gap is `jacobi_sn` (1.2×).

Other differences that matter more than the numbers:

- `scipy.special.spence(z)` computes `Li₂(1 − z)`, not `Li₂(z)`, and returns
  `nan` for `z < 0`. The `polylog` row above converts before it compares.
- `scipy.special.struve` takes the order first: `struve(v, x)`.
- `scipy.special.fresnel` is scaled by `√(π/2)` and takes `x√(π/2)`.
- `scipy` has no `li`, so the row above uses `expi(log x)`.
- `scipy` has no complex-order polylog and no complex zeta.

**Limits**

- Argument shape: family functions take a real scalar. The core evaluators
  (`horner`, `clenshaw_*`, `modified_lentz`) also take a 1D array. No 2D grids.
- Bessel order must be an integer. `struve_hv` takes a real order.
- `polylog` with a real `z > 1` raises. Pass a complex `z`.
- `zeta` is checked up to `|Im s| ≈ 100`.
- These timings come from one machine. They are not a claim about yours.
