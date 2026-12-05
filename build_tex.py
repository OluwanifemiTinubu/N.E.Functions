monograph = r"""\documentclass[11pt,a4paper]{article}
\usepackage[margin=0.9in]{geometry}
\usepackage{amsmath,amssymb,amsthm}
\usepackage{booktabs}
\usepackage{hyperref}
\usepackage{microtype}

\newtheorem{assumption}{Assumption}[section]
\newtheorem{regime}{Regime}[section]
\newtheorem{audit}{Audit Criterion}[section]

\title{%
  \textbf{Non-Elementary Special Functions and Rigorous Analytical Approximation Regimes}\\[0.4em]
  \large A First-Principles Mathematical Monograph, Error-Budget Analysis, and Numerical Architecture Specification
}
\author{Tinubu Oluwanifemi Oreoluwa}
\date{December 2026}

\begin{document}

\maketitle
\begin{abstract}
Physical laws, boundary-value problems, differential equations, and statistical distributions routinely produce integrals and solutions whose antiderivatives cannot be written in finite terms of elementary functions (by Liouville's theorem). Historically, engineers and scientists bridged this gap using printed reference tables, coarse lookup interpolation, or runtime quadrature. Each approach fails in predictable ways: memory bloat or interpolation error in lookup tables, catastrophic cancellation and factorial growth in unguarded power series, divergence in un-truncated asymptotic series, and step-size sensitivity or latency in numerical quadrature. This monograph establishes a rigorous, first-principles mathematical specification across six families of non-elementary special functions---including the exact nonlinear pendulum solution---and defines regime partitionings, IEEE~754 \texttt{float64} error budgets, stopping criteria, and audit invariants prior to building the \texttt{special\_math/} software library.
\end{abstract}

\tableofcontents
\newpage

\section{Core Problem Statement and Numerical Philosophy}
A function is \emph{non-elementary} when it cannot be expressed as a finite composition of algebraic operations, exponentials, logarithms, and trigonometric or inverse trigonometric functions. Many non-elementary functions are nonetheless \emph{analytic} on subsets of $\mathbb{R}$ or $\mathbb{C}$, while others possess branch cuts, essential singularities, or simple poles.

\subsection{Why Lookup Tables and Naive Series Fail}
\begin{itemize}
  \item \textbf{Lookup Tables and Interpolation:} Dense tables consume scarce memory in constrained environments, while sparse tables with linear or spline interpolation lose accuracy near singularities or steep curvature.
  \item \textbf{Power Series and Catastrophic Cancellation:} Alternating series can have large intermediate terms in IEEE~754 \texttt{float64} (53~bits of significand precision, $\epsilon_{\text{mach}} = 2^{-52} \approx 2.2204 \times 10^{-16}$, normal minimum $\approx 2.225 \times 10^{-308}$, subnormal minimum $\approx 5 \times 10^{-324}$, and overflow bound near $\ln(\text{DBL\_MAX}) \approx 709.78$). Subtracting nearly equal large floating-point numbers strips away significant digits.
  \item \textbf{Asymptotic Expansions and Optimal Truncation:} An asymptotic series $f(x) \sim \sum_{n=0}^{\infty} c_n \phi_n(x)$ typically diverges as $n \to \infty$, yet approaches $f(x)$ closely up to an optimal index $N^*(x)$ where term magnitude reaches its minimum. Summing past $N^*(x)$ degrades accuracy.
  \item \textbf{Regime Transition Discontinuities:} Switching between approximations across domain boundaries can introduce step jumps or precision cliffs if thresholds, complementary forms, and scaling factors are not carefully aligned.
\end{itemize}

\begin{assumption}[IEEE~754 \texttt{float64} Error Budget]
Each evaluation must control three error sources:
\begin{enumerate}
  \item \textbf{Truncation / Approximation Error ($E_{\text{trunc}}$):} Residual from stopping a series, continued fraction, or duplication loop, or from using a finite rational, Chebyshev, or asymptotic approximation.
  \item \textbf{Rounding and Cancellation Error ($E_{\text{round}}$):} Accumulation of 53-bit rounding errors and subtractive cancellation when subtracting nearly equal terms, dividing by small quantities, or evaluating recurrences/polynomials.
  \item \textbf{Argument Reduction Error ($E_{\text{red}}$):} Error from symmetry reductions, phase reductions (especially trigonometric evaluation of large arguments), or exponential/logarithmic scaling.
\end{enumerate}
\end{assumption}

\section{First-Principles Benchmark: Exact Nonlinear Pendulum}
For a simple pendulum of length $L$ and bob mass $m$ in uniform gravity $g$ (neglecting air drag and pivot friction), angular displacement $\theta(t)$ from downward vertical satisfies:
\begin{equation}
  \frac{d^2\theta}{dt^2} + \omega_0^2 \sin\theta = 0, \qquad \omega_0 = \sqrt{\frac{g}{L}}.
\end{equation}
Multiplying by $\dot{\theta}$ and integrating gives $\frac{1}{2}\dot{\theta}^2 - \omega_0^2\cos\theta = C$. For libration released from rest at maximum amplitude $\theta_0 \in (0, \pi)$, $C = -\omega_0^2\cos\theta_0$, and using $\cos\theta = 1 - 2\sin^2(\theta/2)$ yields:
\begin{equation}
  \dot{\theta}^2 = 4\omega_0^2\left[\sin^2\!\left(\frac{\theta_0}{2}\right) - \sin^2\!\left(\frac{\theta}{2}\right)\right].
\end{equation}
With elliptic modulus $k = \sin(\theta_0/2) \in (0, 1)$ and substitution $\sin(\theta/2) = k\sin\phi$, separating variables gives $\omega_0(t - t_0) = F(\phi, k)$, inverting via Jacobi amplitude $\phi = \operatorname{am}(\omega_0(t - t_0), k)$ to:
\begin{equation}
  \theta(t) = 2\arcsin\!\Bigl[k\,\operatorname{sn}\bigl(\omega_0(t - t_0),\, k\bigr)\Bigr], \qquad
  T = 4\sqrt{\frac{L}{g}}\,K(k) = 2\pi\sqrt{\frac{L}{g}}\left[1 + \left(\frac{1}{2}\right)^2 k^2 + \left(\frac{1\cdot 3}{2\cdot 4}\right)^2 k^4 + \cdots\right].
\end{equation}
As $\theta_0 \to 0$, $T \to 2\pi\sqrt{L/g}$; as $\theta_0 \to \pi^-$ ($k \to 1^-$), $K(k)$ diverges logarithmically.

\section{Family 1: Gaussian and Probability Integrals}
\subsection{Error Function $\operatorname{erf}(x)$, Complementary $\operatorname{erfc}(x)$, and Normal CDF $\Phi(z)$}
Defined by $\operatorname{erf}(x) = \frac{2}{\sqrt{\pi}}\int_0^x e^{-t^2}\,dt$, $\operatorname{erfc}(x) = 1 - \operatorname{erf}(x)$, $\operatorname{erf}(-x) = -\operatorname{erf}(x)$, $\operatorname{erfc}(-x) = 2 - \operatorname{erfc}(x)$, and $\Phi(z) = \frac{1}{2}\bigl[1 + \operatorname{erf}(z/\sqrt{2})\bigr] = \frac{1}{2}\operatorname{erfc}(-z/\sqrt{2})$.
\begin{regime}[Regime Partitioning for $\operatorname{erf}(x)$ and $\operatorname{erfc}(x)$]
\begin{itemize}
  \item \textbf{$|x| < 4.0$:} Alternating Maclaurin series $\frac{2}{\sqrt{\pi}}\sum_{n=0}^{\infty}\frac{(-1)^n x^{2n+1}}{n!(2n+1)}$ or rational/Chebyshev forms evaluated via Horner's method (e.g., A\&S 7.1.26 with $t = (1 + px)^{-1}$, $p = 0.3275911$, or higher-order minimax forms for \texttt{float64}).
  \item \textbf{$4.0 \le x < 26.0$:} Compute $\operatorname{erfc}(x)$ directly via Gauss's continued fraction (Lentz's method) or truncated asymptotic series $\operatorname{erfc}(x) \sim \frac{e^{-x^2}}{x\sqrt{\pi}}\sum_{n=0}^{\infty}\frac{(-1)^n (2n-1)!!}{(2x^2)^n}$ to avoid $1 - \operatorname{erfc}(x)$ cancellation.
  \item \textbf{$x \ge 26.0$:} Since $e^{-26^2} = e^{-676} \approx 3.7\times 10^{-294}$, $\operatorname{erfc}(x)$ underflows toward $0.0$ and $\operatorname{erf}(x)$ saturates to $1.0$.
\end{itemize}
\end{regime}

\subsection{Dawson's Integral $F(x)$ and Owen's $T(h, a)$}
Dawson's integral is $F(x) = e^{-x^2}\int_0^x e^{t^2}\,dt$ with $F'(x) + 2xF(x) = 1$, $F(-x) = -F(x)$, small-$x$ series $\sum_{n=0}^{\infty}\frac{(-1)^n 2^n x^{2n+1}}{(2n+1)!!}$, and large-$x$ expansion $F(x) \sim \sum_{n=0}^{\infty}\frac{(2n-1)!!}{2^{n+1}x^{2n+1}} \sim \frac{1}{2x}$. Owen's $T(h, a) = \frac{1}{2\pi}\int_0^a \frac{e^{-\frac{1}{2}h^2(1+t^2)}}{1+t^2}\,dt$ pairs small-$a$ expansions with $\operatorname{erf}$/$\operatorname{erfc}$ identities for large arguments.

\section{Family 2: Exponential, Logarithmic, and Trigonometric Integrals}
For $x > 0$, $\operatorname{Ei}(x) = -\int_{-x}^{\infty}\frac{e^{-t}}{t}\,dt = \gamma + \ln x + \sum_{n=1}^{\infty}\frac{x^n}{n\cdot n!}$ (Cauchy principal value; $\gamma \approx 0.5772156649015329$), $E_n(x) = \int_1^{\infty}\frac{e^{-xt}}{t^n}\,dt$, $\operatorname{Ei}(-x) = -E_1(x)$, and $\operatorname{li}(x) = \int_0^x \frac{dt}{\ln t}$ ($\operatorname{li}(x) = \operatorname{Ei}(\ln x)$ for $x > 1$; logarithmic singularity at $x = 1^-$; $\operatorname{Li}(x) = \operatorname{li}(x) - \operatorname{li}(2)$). For $0 < x \le 2.0$, use the convergent series with $\ln x$; for $x > 2.0$, use $\operatorname{Ei}(x) \sim \frac{e^x}{x}\sum_{n=0}^{\infty}\frac{n!}{x^n}$ truncated near $N^*(x) \approx \lfloor x \rfloor$ (and log-space when $e^x$ risks \texttt{float64} overflow for $x > 709.78$).

Sine and cosine integrals ($x > 0$):
\begin{equation}
  \operatorname{Si}(x) = \int_0^x \frac{\sin t}{t}\,dt = \sum_{n=0}^{\infty}\frac{(-1)^n x^{2n+1}}{(2n+1)!(2n+1)}, \qquad
  \operatorname{Ci}(x) = -\int_x^{\infty}\frac{\cos t}{t}\,dt = \gamma + \ln x + \sum_{n=1}^{\infty}\frac{(-1)^n x^{2n}}{(2n)!(2n)},
\end{equation}
with $\operatorname{Si}(0)=0$, $\operatorname{Si}(\infty)=\frac{\pi}{2}$, logarithmic singularity in $\operatorname{Ci}(x)$ as $x \to 0^+$, and large-$x$ auxiliary representations $\operatorname{Si}(x) = \frac{\pi}{2} - F_{\text{aux}}(x)\cos x - G_{\text{aux}}(x)\sin x$, $\operatorname{Ci}(x) = F_{\text{aux}}(x)\sin x - G_{\text{aux}}(x)\cos x$ with $F_{\text{aux}}(x) \sim \frac{1}{x}(1 - \frac{2!}{x^2} + \frac{4!}{x^4} - \cdots)$ and $G_{\text{aux}}(x) \sim \frac{1}{x^2}(1 - \frac{3!}{x^2} + \frac{5!}{x^4} - \cdots)$ truncated near $N^*(x) \approx \lfloor x/2 \rfloor$.

Fresnel integrals ($S(-x) = -S(x)$, $C(-x) = -C(x)$, $S(\infty) = C(\infty) = \frac{1}{2}\sqrt{\frac{\pi}{2}}$):
\begin{equation}
  S(x) = \int_0^x \sin(t^2)\,dt = \sum_{n=0}^{\infty}\frac{(-1)^n x^{4n+3}}{(2n+1)!(4n+3)}, \qquad
  C(x) = \int_0^x \cos(t^2)\,dt = \sum_{n=0}^{\infty}\frac{(-1)^n x^{4n+1}}{(2n)!(4n+1)},
\end{equation}
and for large $x$, via auxiliary functions $f(x) \sim \frac{1}{x\sqrt{2\pi}}$ and $g(x) \sim \frac{1}{x^3\sqrt{8\pi}}$:
\begin{equation}
  C(x) = \frac{1}{2}\sqrt{\frac{\pi}{2}} + f(x)\sin(x^2) - g(x)\cos(x^2), \qquad
  S(x) = \frac{1}{2}\sqrt{\frac{\pi}{2}} - f(x)\cos(x^2) - g(x)\sin(x^2).
\end{equation}

\section{Family 3: Gamma, Beta, Digamma, and Incomplete Functions}
For $\operatorname{Re}(z) > 0$, $\Gamma(z) = \int_0^{\infty} t^{z-1}e^{-t}\,dt$, $\Gamma(z+1) = z\Gamma(z)$, and $\Gamma(z)\Gamma(1-z) = \frac{\pi}{\sin(\pi z)}$ (simple poles at $z = 0, -1, -2, \dots$). Evaluate $\ln\Gamma(z)$ via Lanczos or Stirling's series to avoid \texttt{float64} overflow ($z \gtrsim 171.6$):
\begin{equation}
  \ln\Gamma(z) \sim \left(z - \frac{1}{2}\right)\ln z - z + \frac{1}{2}\ln(2\pi) + \sum_{k=1}^{M}\frac{B_{2k}}{2k(2k-1)z^{2k-1}}, \qquad
  \psi(z) = \frac{d}{dz}\ln\Gamma(z) \sim \ln z - \frac{1}{2z} - \sum_{k=1}^{M}\frac{B_{2k}}{2k\,z^{2k}},
\end{equation}
with $\psi(z+1) = \psi(z) + \frac{1}{z}$ and $\psi(1 - z) - \psi(z) = \pi\cot(\pi z)$. Lower $\gamma(s, x)$ uses power series for small $x$ ($x < s + 1$); upper $\Gamma(s, x)$ uses Lentz's continued fraction for large $x$ ($x \ge s + 1$), with $\gamma(s, x) + \Gamma(s, x) = \Gamma(s)$. For Beta and regularized incomplete Beta ($a, b > 0$, $x \in [0, 1]$), compute $\ln B(a, b) = \ln\Gamma(a) + \ln\Gamma(b) - \ln\Gamma(a+b)$ in log-space and apply symmetry $I_x(a, b) = 1 - I_{1-x}(b, a)$ across crossover $x = \frac{a+1}{a+b+2}$.

\section{Family 4: Elliptic Integrals and Jacobi Elliptic Functions}
Complete integrals $K(k), E(k)$ for $0 \le k < 1$ use AGM iteration ($a_{n+1} = \frac{1}{2}(a_n + b_n)$, $b_{n+1} = \sqrt{a_n b_n}$, $a_0 = 1$, $b_0 = \sqrt{1-k^2}$) with $K(k) = \frac{\pi}{2a_{\infty}}$ and Legendre's AGM sum for $E(k)$. Incomplete integrals $F(\phi, k), E(\phi, k), \Pi(n; \phi, k)$ use amplitude reduction $\phi = m\pi + \psi$ ($|\psi| \le \pi/2$), reciprocal modulus $\tilde{k} = 1/k < 1$ when $k > 1$, and Carlson's symmetric forms ($R_F, R_D, R_J, R_C$) via duplication loops ($\lambda_n = \sqrt{x_n y_n} + \sqrt{y_n z_n} + \sqrt{z_n x_n}$, dividing coordinates by $4$) plus symmetric polynomial evaluation. Jacobi elliptic functions $\operatorname{sn}(u, k), \operatorname{cn}(u, k), \operatorname{dn}(u, k)$ follow via descending Landen phase back-substitution.

\section{Family 5: Bessel, Modified Bessel, Airy, and Struve Functions}
Bessel functions $J_\nu(x)$ and $Y_\nu(x)$ solve $x^2 y'' + x y' + (x^2 - \nu^2)y = 0$ with Wronskian $W\{J_\nu, Y_\nu\} = \frac{2}{\pi x}$. Use Frobenius series near $x=0$ (log-space for large $\nu$; logarithmic singularity in $Y_\nu$ as $x \to 0^+$), Miller's backward recurrence with normalization $J_0(x) + 2\sum_{k=1}^{\infty}J_{2k}(x) = 1$, and Hankel asymptotics ($\mathcal{O}(x^{-1/2})$) for large $x$. Modified Bessel functions solve $x^2 y'' + x y' - (x^2 + \nu^2)y = 0$; use scaled $e^{-x}I_\nu(x)$ to avoid overflow and handle exponential decay/small-$x$ divergence in $K_\nu(x)$. Airy functions ($\operatorname{Ai}(x), \operatorname{Bi}(x)$) solve $y'' - xy = 0$, using Maclaurin series near $x=0$, exponential scaling for large $x > 0$ ($\exp(\mp\frac{2}{3}x^{3/2})$), and oscillatory asymptotics with phase $\frac{2}{3}(-x)^{3/2}$ for large $x < 0$. Struve functions $\mathbf{H}_\nu(x)$ use power series for small/moderate $x$ (log-space for large $\nu$) and $Y_\nu(x)$ plus asymptotic series for large $x$.

\section{Family 6: Quantum Statistical Integrals and Polylogarithms}
Fermi--Dirac $F_j(x) = \frac{1}{\Gamma(j+1)}\int_0^{\infty}\frac{t^j}{e^{t-x}+1}\,dt = -\operatorname{Li}_{j+1}(-e^x)$, Bose--Einstein $G_j(x) = \frac{1}{\Gamma(j+1)}\int_0^{\infty}\frac{t^j}{e^{t-x}-1}\,dt = \operatorname{Li}_{j+1}(e^x)$ ($x < 0$), polylogarithms $\operatorname{Li}_s(z) = \sum_{n=1}^{\infty}\frac{z^n}{n^s}$, and Debye functions $D_n(x) = \frac{n}{x^n}\int_0^x \frac{t^n}{e^t - 1}\,dt$ partition across:
\begin{itemize}
  \item \textbf{Non-Degenerate ($x \ll -1$):} Rapidly decaying series in $e^{nx}$ (with logarithmic singularity at $s=1$ as $z \to 1^-$ and analytical continuation needed for $x > 0$).
  \item \textbf{Crossover ($-1 \le x \le 5$):} Chebyshev/rational approximations or quadrature benchmarks.
  \item \textbf{Degenerate ($x \gg 5$):} Sommerfeld expansion $F_j(x) \sim \frac{x^{j+1}}{\Gamma(j+2)}\bigl[1 + \frac{\pi^2}{6}\frac{(j+1)j}{x^2} + \frac{7\pi^4}{360}\frac{(j+1)j(j-1)(j-2)}{x^4} + \cdots\bigr]$.
  \item \textbf{Debye $D_n(x)$:} Bernoulli series from $\frac{t}{e^t - 1} = \sum_{k=0}^{\infty}\frac{B_k}{k!}t^k$ for small $x$, and $\frac{n\,\Gamma(n+1)\zeta(n+1)}{x^n}$ (plus $\mathcal{O}(ne^{-x})$ tail) for large $x$.
\end{itemize}

\section{Truncation Rules, Stopping Criteria, and Audit Invariants}
\begin{regime}[Series, Asymptotic $N^*(x)$, Lentz, and Duplication Stopping]
\begin{itemize}
  \item \textbf{Alternating Decreasing Series:} For $\sum_{n=0}^{\infty}(-1)^n a_n$ with $a_n \downarrow 0$, $|R_N| \le a_{N+1}$.
  \item \textbf{Asymptotic Optimal Truncation:} For $f(x) \sim \sum_{n=0}^{\infty} c_n \phi_n(x)$, truncate at $N^*(x) = \arg\min_{n \ge 0}|c_n \phi_n(x)|$ (e.g., $n \approx \lfloor x \rfloor$ for $\operatorname{Ei}(x)$ or $n \approx \lfloor x/2 \rfloor$ for $\operatorname{Si}/\operatorname{Ci}$ auxiliary series); the minimum term sets the accuracy floor at that $x$.
  \item \textbf{Lentz & Duplication Loops:} In modified Lentz's algorithm, guard zero denominators ($\sim 10^{-300}$), stop when $|C_k D_k - 1| < \text{tol}$, and cap iterations. In AGM and Carlson duplication loops, stop when $|a_n - b_n| \le \text{tol}\cdot a_n$ or when coordinate deviations from their mean are small enough for the symmetric polynomial remainder to stay within \texttt{float64} precision.
\end{itemize}
\end{regime}

\begin{audit}[Pre-Implementation Verification for \texttt{special\_math/}]
Audit boundary continuity across $|x|=4.0$, $x=26.0$, $x=2.0$, $x=s+1$, $x=\frac{a+1}{a+b+2}$, and $x \in \{-1, 5\}$; verify symmetries, recurrences, reflections, ODEs/Wronskians ($F'+2xF=1$, $W\{J_\nu, Y_\nu\}=\frac{2}{\pi x}$, $y''-xy=0$); and cross-check limits against \texttt{mpmath}/\texttt{scipy} (including pendulum limits $T \to 2\pi\sqrt{L/g}$ as $\theta_0 \to 0$ and logarithmic growth as $\theta_0 \to \pi^-$).
\end{audit}

\section{Phase II Implementation Blueprint (\texttt{special\_math/})}
\begin{enumerate}
  \item \textbf{\texttt{core/polynomials.py}:} Horner's method and Chebyshev/Clenshaw evaluation.
  \item \textbf{\texttt{core/fractions.py}:} Modified Lentz's algorithm with zero-denominator and iteration guards.
  \item \textbf{\texttt{core/elliptic\_agm.py}:} AGM sequence and Carlson duplication loops ($R_F, R_D, R_J, R_C$).
  \item \textbf{\texttt{families/*.py}:} Regime-partitioned modules for all six function families.
  \item \textbf{\texttt{validation/}:} Reference checks against \texttt{mpmath}/\texttt{scipy}, symmetry/reflection/addition identities, Wronskians, and regime-boundary continuity audits.
\end{enumerate}

\end{document}
"""

with open("monograph.tex", "w", encoding="utf-8") as f:
    f.write(monograph.lstrip())
print("Wrote monograph.tex successfully.")
