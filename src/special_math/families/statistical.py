"""
special_math/families/statistical.py
Family 6: Quantum statistical integrals and polylogarithms.

Functions:
- polylog(s, z)              Li_s(z); real z <= 1, or complex s and/or z (any z off [1, inf))
- fermi_dirac(j, x)          F_j(x) = 1/Gamma(j+1) int_0^inf t^j/(e^{t-x}+1) dt
- bose_einstein(j, x)        G_j(x) = 1/Gamma(j+1) int_0^inf t^j/(e^{t-x}-1) dt, x < 0
- debye(n, x)                D_n(x) = n/x^n int_0^x t^n/(e^t-1) dt
- zeta(s)                    Riemann zeta for real s != 1, or complex s (|Im s| <~ 100)

Complex arguments go through a separate path (see "Complex arguments" below): real
float64 needs log-space and hand-restored signs because log_gamma returns log|Gamma|,
while complex cmath.log keeps the phase, so the same series are re-expressed rather
than extended.

Regime partitioning (monograph §Family 6):
  non-degenerate  x << -1   rapidly decaying series in e^{nx}
  crossover      -1 <= x <= 5   quadrature (Gauss-Legendre panels)
  degenerate      x >> 5     Sommerfeld expansion
  Debye           small/large x split at the point where the Bernoulli series and the
                  Gamma(n+1) zeta(n+1)/x^n tail overtake each other.

Fermi-Dirac and the polylogarithm are the same function on opposite sides of z = 0:
    F_j(x) = -Li_{j+1}(-e^x)
which is used to cross-check the two implementations against each other.
"""
from __future__ import annotations

import cmath
import functools
import math
from decimal import Decimal, getcontext, localcontext
from fractions import Fraction

import numpy as np

from .._scaling import EPS
from ..core.quadrature import gauss_legendre
from ..families.gamma import log_gamma

_BERN = (1.0 / 6.0, -1.0 / 30.0, 1.0 / 42.0, -1.0 / 30.0, 5.0 / 66.0,
         -691.0 / 2730.0, 7.0 / 6.0)

# Bernoulli numbers B_2, B_4, ... as exact rational strings, for the Decimal Stirling
# series.  Rational strings (not floats) keep the series exact at 50 digits.
_BERN_DEC = ("1/6", "-1/30", "1/42", "-1/30", "5/66", "-691/2730", "7/6",
             "-3617/510", "43867/798", "-174611/330")
_LN_SQRT_2PI = Decimal(
    "0.9189385332046727417803297364056176398613974736377831235559048003915"
)
_DEC_PREC = 50


# 200 digits: the working precision of the Decimal Hurwitz head is capped by the digits
# the constants carry, and the band above |s| = 34 works in up to 110 -- which the
# extension past |s| = 108 raises (see _HURWITZ_DEC_DIGITS_WIDE).
_PI_DEC = Decimal(
    "3.141592653589793238462643383279502884197169399375105820974944592307816406286208998620"
    "899862803482534211706798214808651328230664709384460955058223172535940812848111"
    "74502841027019385211055596446229489549303819"
)


@functools.lru_cache(maxsize=1)
def _ln_constants():
    """ln 2 and ln pi at 50 digits, computed once (each .ln() is tens of microseconds)."""
    with localcontext() as ctx:
        ctx.prec = _DEC_PREC
        return Decimal(2).ln(), _PI_DEC.ln()


# ---------------------------------------------------------------------------
# Exact values as Bernoulli polynomials
# ---------------------------------------------------------------------------

# B_2, B_4, ..., B_40 as exact rationals.  The Stirling series only needs the first ten
# (_BERN_DEC); the rest are here for the Bernoulli polynomial below, where every order
# up to |s| + 1 can appear.
_BERN_EXACT = ("1/6", "-1/30", "1/42", "-1/30", "5/66", "-691/2730", "7/6",
               "-3617/510", "43867/798", "-174611/330", "854513/138",
               "-236364091/2730", "8553103/6", "-23749461029/870",
               "8615841276005/14322", "-7709321041217/510", "2577687858367/6",
               "-26315271553053477373/1919190", "2929993913841559/6",
               "-261082718496449122051/13530",
               "1520097643918070802691/1806", "-27833269579301024235023/690",
               "596451111593912163277961/282",
               "-5609403368997817686249127547/46410",
               "495057205241079648212477525/66", "-801165718135489957347924991853/1590",
               "29149963634884862421418123812691/798",
               "-2479392929313226753685415739663229/870",
               "84483613348880041862046775994036021/354",
               "-1215233140483755572040304994079820246041491/56786730",
               "12300585434086858541953039857403386151/6",
               "-106783830147866529886385444979142647942017/510",
               "1472600022126335654051619428551932342241899101/64722",
               "-78773130858718728141909149208474606244347001/30",
               "1505381347333367003803076567377857208511438160235/4686",
               "-5827954961669944110438277244641067365282488301844260429/140100870",
               "34152417289221168014330073731472635186688307783087/6",
               "-24655088825935372707687196040585199904365267828865801/30",
               "414846365575400828295179035549542073492199375372400483487/3318",
               "-4603784299479457646935574969019046849794257872751288919656867/230010",
               # B_82 .. B_108, from the defining recurrence sum_k C(n+1,k) B_k = 0 and
               # checked against mpmath at 200 digits (exact to all of them).  The
               # recurrence reproduces every value above, so the table audits itself.
               "1677014149185145836823154509786269900207736027570253414881613/498",
               "-2024576195935290360231131160111731009989917391198090877281083932477/3404310",
               "660714619417678653573847847426261496277830686653388931761996983/6",
               "-1311426488674017507995511424019311843345750275572028644296919890574047/61410",
               "1179057279021082799884123351249215083775254949669647116231545215727922535/272118",
               "-1295585948207537527989427828538576749659341483719435143023316326829946247/1410",
               "1220813806579744469607301679413201203958508415202696621436215105284649447/6",
               "-211600449597266513097597728109824233673043954389060234150638733420050668349987259/4501770",
               "67908260672905495624051117546403605607342195728504487509073961249992947058239/6",
               "-94598037819122125295227433069493721872702841533066936133385696204311395415197247711/33330",
               "3204019410860907078243020782116241775491817197152717450679002501086861530836678158791/4326",
               "-319533631363830011287103352796174274671189606078272738327103470162849568365549721224053/1590",
               "36373903172617414408151820151593427169231298640581690038930816378281879873386202346572901/642",
               "-3469342247847828789552088659323852541399766785760491146870005891371501266319724897592306597338057/209191710",
               # B_110 .. B_120, same recurrence, same check; they buy the wider tail
               # margin the ceiling below needs.
               "7645992940484742892248134246724347500528752413412307906683593870759797606269585779977930217515/1518",
               "-2650879602155099713352597214685162014443151499192509896451788427680966756514875515366781203552600109/1671270",
               "21737832319369163333310761086652991475721156679090831360806110114933605484234593650904188618562649/42",
               "-309553916571842976912513458033841416869004128064329844245504045721008957524571968271388199595754752259/1770",
               "366963119969713111534947151585585006684606361080699204301059440676414485045806461889371776354517095799/6",
               "-51507486535079109061843996857849983274095170353262675213092869167199297474922985358811329367077682677803282070131/2328255930",
               # B_122 .. B_162, same recurrence, same check; they carry the band past
               # |s| = 108 (81 tail terms at the ceiling below).
               "49633666079262581912532637475990757438722790311060139770309311793150683214100431329033113678098037968564431/6",
               "-95876775334247128750774903107542444620578830013297336819553512729358593354435944413631943610268472689094609001/30",
               "5556330281949274850616324408918951380525567307126747246796782304333594286400508981287241419934529638692081513802696639/4357878",
               "-267754707742548082886954405585282394779291459592551740629978686063357792734863530145362663093519862048495908453718017/510",
               "1928215175136130915645299522271596435307611010164728458783733020528548622403504078595174411693893882739334735142562418015/8646",
               "-410951945846993378209020486523571938123258077870477502433469747962650070754704863812646392801863686694106805747335370312946831/4206930",
               "264590171870717725633635737248879015151254525593168688411918554840667765591690540727987316391252434348664694639349484190167/6",
               "-84290226343367405131287578060366193649336612397547435767189206912230442242628212786558235455817749737691517685781164837036649737/4110",
               "2694866548990880936043851683724113040849078494664282483862150893060478501559546243423633375693325757795709438325907154973590288136429/274386",
               "-3289490986435898803930699548851884006880537476931130981307467085162504802973618096693859598125274741604181467826651144393874696601946049/679470",
               "14731853280888589565870080442453214239804217023990642676194878997407546061581643106569966189211748270209483494554402556608073385149191/6",
               "-3050244698373607565035155836901726357405007104256566761884191852434851033744761276392695669329626855965183503295793517411526056244431024612640493/2381714790",
               "4120570026280114871526113315907864026165545608808541153973817680034790262683524284855810008621905238290240143481403022987037271683989824863/6",
               "-1691737145614018979865561095112166189607682852147301400816480675916957871178648433284821493606361235973346584667336181793937950344828557898347149/4470",
               "463365579389162741443284425811806264982233725425295799852299807325379315501572305760030594769688296308375193913787703707693010224101613904227979066275/2162622",
               "-3737018141155108502105892888491282165837489531488932951768507127182409731328472084456653639812530140212355374618917309552824925858430886313795805601/30",
               "10259718682038021051027794238379184461025738652460569233992776489750881337506863808448685054322627708245455888249006715516690124228801409697850408284121/138",
               "-81718086083262628510756459753673452313595710396116467582152090596092548699138346942995509488284650803976836337164670494733866559829768848363506624334818961419869/1794590070",
               "171672676901153210072183083506103395137513922274029564150500135265308148197358551999205867870374013289728260984269623579880772408522396975250682773558018919/6",
               "-4240860794203310376065563492361156949989398087086373214710625778458441940477839981850928830420029285687066701804645453159767402961229305942765784122421197736180867/230010",
               # B_162: the 81st term, the first one the ceiling of 150 asks for.  Order
               # -150 with it is bit-identical to mpmath at 300 dps on two a.
               "1584451495144416428390934243279426140836596476080786316960222380784239380974"
               "7998803643636479781686345904182158544197937165493888659053485343756299287320"
               "08786233507729/130074")


@functools.lru_cache(maxsize=None)
def _bern_ratio(j: int) -> tuple[int, int]:
    """(numerator, denominator) of B_j.  Parsing the rational string is what costs here
    (11 us a call against 1.5 with the integers in hand), so the exact integers are
    cached and only the rounding Decimal(num)/Decimal(den) is redone per call, at the
    caller's precision."""
    return Fraction(_BERN_EXACT[j // 2 - 1]).as_integer_ratio()


def _bern_dec(j: int) -> Decimal:
    """Bernoulli number B_j as an exact Decimal (0 for odd j > 1)."""
    if j == 0:
        return Decimal(1)
    if j == 1:
        return Decimal("-0.5")
    if j % 2:
        return Decimal(0)
    num, den = _bern_ratio(j)
    return Decimal(num) / Decimal(den)


def _dec_cadd(a: tuple, b: tuple) -> tuple:
    return a[0] + b[0], a[1] + b[1]


def _dec_cscale(a: tuple, k: Decimal) -> tuple:
    return a[0] * k, a[1] * k


def _dec_cmul(a: tuple, b: tuple) -> tuple:
    return a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]


def _dec_cdiv(a: tuple, b: tuple) -> tuple:
    d = b[0] * b[0] + b[1] * b[1]
    return (a[0] * b[0] + a[1] * b[1]) / d, (a[1] * b[0] - a[0] * b[1]) / d


def _dec_pow_int(base: tuple, k: int) -> tuple:
    """base ** k for a complex Decimal pair, by squaring."""
    result = (Decimal(1), Decimal(0))
    while k:
        if k & 1:
            result = _dec_cmul(result, base)
        base = _dec_cmul(base, base)
        k >>= 1
    return result


def _dec_atan(x: Decimal) -> Decimal:
    """arctan, to the current context precision."""
    if x < 0:
        return -_dec_atan(-x)
    if x > 1:
        return _PI_DEC / 2 - _dec_atan(1 / x)
    # atan(x) = 2 atan(x / (1 + sqrt(1 + x^2))); applied twice this pulls |x| below 0.2,
    # where the series needs ~20 terms for 30 digits instead of thousands near x = 1.
    for _ in range(2):
        x = x / (1 + (1 + x * x).sqrt())
    eps = Decimal(1).scaleb(-getcontext().prec - 8)
    xx = x * x
    term = total = x
    n = 1
    while True:
        term = -term * xx
        n += 2
        delta = term / n
        if abs(delta) <= eps:
            break
        total += delta
    return 4 * total


def _dec_sincos(v: Decimal) -> tuple[Decimal, Decimal]:
    """(sin v, cos v), to the current context precision."""
    two_pi = 2 * _PI_DEC
    v = v % two_pi
    if v > _PI_DEC:
        v -= two_pi
    elif v < -_PI_DEC:
        v += two_pi
    eps = Decimal(1).scaleb(-getcontext().prec - 8)
    # One pass for both sums: t_n = v^n/n! serves sin from the odd n and cos from the
    # even ones, which halves the loop (the two used to run separately).
    term = v
    sin_v = v
    cos_v = Decimal(1)
    n = 1
    while True:
        n += 1
        term = term * v / n
        half = n >> 1
        if n & 1:
            sin_v = sin_v - term if half & 1 else sin_v + term
        else:
            cos_v = cos_v - term if half & 1 else cos_v + term
        if abs(term) <= eps:
            break
    return sin_v, cos_v


def _dec_atan2(im: Decimal, re: Decimal) -> Decimal:
    """arg(im + i re) on (-pi, pi]."""
    if re > 0:
        return _dec_atan(im / re)
    if re < 0:
        return _dec_atan(im / re) + (_PI_DEC if im >= 0 else -_PI_DEC)
    if im > 0:
        return _PI_DEC / 2
    if im < 0:
        return -_PI_DEC / 2
    raise ZeroDivisionError("arg(0) is undefined")


def _dec_power(base: tuple, er: Decimal, ei: Decimal) -> tuple:
    """base ** (er + i ei) for a complex Decimal base, exp(e log base)."""
    if base[0] == 0 and base[1] == 0:
        raise ZeroDivisionError("0 to a power is undefined")
    # ln|base| from the square, not from its root: .sqrt() then .ln() costs a sqrt for
    # nothing (measured 7 us a call against a multiply here).
    ln_r = (base[0] * base[0] + base[1] * base[1]).ln() / 2
    arg = _dec_atan2(base[1], base[0])
    mag = (er * ln_r - ei * arg).exp()
    sin_p, cos_p = _dec_sincos(er * arg + ei * ln_r)
    return mag * cos_p, mag * sin_p


def _hurwitz_zeta_neg_int(n: int, a: complex) -> complex:
    """
    zeta(-n, a) = -B_{n+1}(a) / (n+1), exact: at a non-positive integer order the
    Hurwitz zeta IS a Bernoulli polynomial, so there is no series and no cancellation.

    This is the case Euler-Maclaurin cannot reach.  At s = -39 the head sum and its tail
    integral are each O(1e73) against an answer of O(1e17), and lengthening the head only
    makes it worse; even at 60 digits the formula measures 2e6 relative error there,
    while float64 with the old head measures 1e5.  The polynomial is assembled in
    Decimal because its terms still cancel by ~3 digits at n ~ 40 (4.9e19 against
    5.6e16) and the coefficients B_k grow, but there are no transcendentals in it, so
    it costs tens of microseconds rather than milliseconds.
    """
    m = n + 1
    with localcontext() as ctx:
        ctx.prec = _DEC_PREC

        a_dec = (Decimal(a.real), Decimal(a.imag))
        acc = (Decimal(0), Decimal(0))
        for j in range(m, -1, -1):                 # Horner in a
            coef = Decimal(math.comb(m, j)) * _bern_dec(m - j)
            acc = _dec_cadd(_dec_cmul(acc, a_dec), (coef, Decimal(0)))
        return complex(float(-acc[0] / m), float(-acc[1] / m))


def _hurwitz_zeta_dec(s: complex, a: complex, n_terms: int) -> complex:
    """
    The Euler-Maclaurin sum of _hurwitz_zeta_cplx, in Decimal, with a longer head.

    For Re s < 0 the truncation error of the sum falls like n_terms^{-|Re s|} while its
    cancellation grows like n_terms^{|Re s|}.  float64 can only afford the short head
    (three terms, measured 2e-9 at |s| = 9.2); with the cancellation digits added back
    the head can be lengthened to eight and the same points hold 1e-15.  The Bernoulli
    count is what sets the ceiling above (see _hurwitz_tail_terms), and the working
    precision follows |s| (55 digits to |s| = 34, 110 above it).  Recomputing the
    identical (N, K) in higher precision alone does nothing -- measured -- so both
    changes are needed at once, and both are needed for the Bernoulli coefficients too
    (see the exact-B_2k note below).
    """
    digits = 25 + int(abs(s.real) * math.log10(n_terms)) + 1
    with localcontext() as ctx:
        # 55 digits hold 5e-15 up to the band's old ceiling of |s| = 34; past it the head
        # cancels harder and the extra working digits are what buys the band.  _PI_DEC
        # carries 200 of them, so the cap below is the working precision, not pi.
        # Below the ceiling, asking for them would only cost time.
        wide = abs(s.real) > _HURWITZ_DEC_NARROW_MAX
        ctx.prec = min(digits, _HURWITZ_DEC_DIGITS_WIDE if wide
                       else _HURWITZ_DEC_DIGITS)
        sr, si = Decimal(s.real), Decimal(s.imag)
        ar, ai = Decimal(a.real), Decimal(a.imag)

        # Head terms by recurrence: (a+k+1)^{-s} = (a+k)^{-s} ((a+k)/(a+k+1))^{-s}.  The
        # ratio's argument is near zero, where the arctan series terminates long before
        # the one for a general base -- measured 148 us against 225 us per term.
        term = _dec_power((ar, ai), -sr, -si)
        total = term
        for k in range(n_terms - 1):
            num = (ar + k, ai)
            if num[0] == 0 and num[1] == 0:            # a = -k: no ratio to divide by
                term = _dec_power((ar + k + 1, ai), -sr, -si)
            else:
                ratio = _dec_cdiv(num, (ar + k + 1, ai))
                term = _dec_cmul(term, _dec_power(ratio, sr, si))
            total = _dec_cadd(total, term)

        # x^{-s}, and the two neighbours x^{1-s} and x^{-s-1} from it: one power of x
        # used to cost three (measured 600 us of the 8 ms call at |s| = 23.5).
        x = (ar + n_terms, ai)
        x_pow = _dec_power(x, -sr, -si)
        total = _dec_cadd(total, _dec_cdiv(_dec_cmul(x_pow, x), (sr - 1, si)))
        total = _dec_cadd(total, _dec_cscale(x_pow, Decimal("0.5")))

        # sum_k B_2k/(2k)! (s)_{2k-1} x^{-s-2k+1}
        rising = (sr, si)                 # (s)_{2k-1} at k = 1
        fac = Decimal(2)                  # (2k)!
        x_sq = _dec_cmul(x, x)
        x_pow = _dec_cdiv(x_pow, x)
        for k in range(1, _hurwitz_tail_terms(abs(s.real)) + 1):
            # exact B_2k: the float table below is only 17 digits, and these terms are
            # O(1e6) against an answer of O(1e-3) -- that pairing alone cost 2e-8 here.
            coef = (_bern_dec(2 * k) / fac, Decimal(0))
            total = _dec_cadd(total, _dec_cmul(_dec_cmul(coef, rising), x_pow))
            rising = _dec_cmul(_dec_cmul(rising, (sr + 2 * k - 1, si)),
                               (sr + 2 * k, si))
            fac *= (2 * k + 1) * (2 * k + 2)
            x_pow = _dec_cdiv(x_pow, x_sq)
        return complex(float(total[0]), float(total[1]))

# Monograph crossover band (audit checkpoints).
CROSSOVER_LO = -1.0
CROSSOVER_HI = 5.0

# Numerical regime edges.  The non-degenerate series converges only as e^{nx}, so it
# needs x <= -3 to reach 1e-15 in a few dozen terms; and for FRACTIONAL j the
# Sommerfeld asymptotic series is not yet usable at x = 5 (its terms still fail to
# decrease there -- e.g. j = 1/2 at x = 5 has successive terms 4.9e-2, 1.7e-4,
# 6.2e-5, ...).  It does become reliable near x = 40, so the quadrature band is
# widened to [-3, 40] and the documented -1 / 5 edges remain continuity checkpoints.
_SERIES_MAX_X = -3.0
_QUAD_MAX_X = 40.0

# Debye: switch from the small-x Bernoulli series to the large-x tail.
_DEBYE_SMALL_X = 1.0

__all__ = [
    "polylog",
    "fermi_dirac",
    "bose_einstein",
    "debye",
    "zeta",
    "CROSSOVER_LO",
    "CROSSOVER_HI",
]


# ---------------------------------------------------------------------------
# Riemann zeta (real s > 1) via Euler-Maclaurin
# ---------------------------------------------------------------------------

def _frac(text: str) -> Decimal:
    num, den = text.split("/")
    return Decimal(num) / Decimal(den)


def _loggamma_dec(z: Decimal) -> Decimal:
    """
    ln Gamma(z) for real z > 0 at 50 digits: recurrence up to z >= 40, then Stirling.

    Needed because exp(log_gamma(161.5)) in float carries the ulp of a 660-magnitude
    log, i.e. 1.5e-13 relative -- visible in zeta(-160.5).
    """
    # Shift up to z >= 40 by multiplying, then take ONE Decimal ln of the product.
    # (A per-factor .ln() costs ~40 us at 50 digits, which made a single
    # polylog(2, 0.9) call take 22 ms.)
    prod = Decimal(1)
    while z < 40:
        prod *= z
        z += 1
    inv = 1 / z
    inv2 = inv * inv
    term = inv
    series = Decimal(0)
    for k, btext in enumerate(_BERN_DEC, start=1):
        series += _frac(btext) / (2 * k * (2 * k - 1)) * term
        term *= inv2
    if prod != 1:
        series -= prod.ln()
    return (z - Decimal("0.5")) * z.ln() - z + _LN_SQRT_2PI + series


def _zeta_em(s: float) -> float:
    """Euler-Maclaurin for s > 1 (see zeta)."""
    N = 20
    total = math.fsum(n ** (-s) for n in range(1, N))
    total += N ** (1.0 - s) / (s - 1.0)
    total += 0.5 * N ** (-s)

    # Rising factorial (s)_{2k-1} = s(s+1)...(s+2k-2)
    rising = 1.0
    fac = 1.0
    for k, b in enumerate(_BERN, start=1):
        # build (s)_{2k-1} incrementally
        if k == 1:
            rising = s
        else:
            rising *= (s + 2.0 * k - 3.0) * (s + 2.0 * k - 2.0)
        fac *= (2 * k - 1) * (2 * k)
        total += b / fac * rising * N ** (-s - 2.0 * k + 1.0)
    return total


# ---------------------------------------------------------------------------
# Complex arguments
# ---------------------------------------------------------------------------
#
# The real implementations above are written for float64 with sign/branch bookkeeping
# done by hand (log_gamma returns log|Gamma|, log space is used to keep |zeta| ~ 1e78
# representable).  For complex arguments that bookkeeping disappears -- a complex
# cmath.log keeps the imaginary part -- so the complex path is a separate, shorter
# directed implementation over the same two mathematical series.

# Lanczos g = 7, n = 9 coefficients (Numerical Recipes): |error| < 1e-15 for Re z >= 0.5.
_LANCZOS_C = (
    0.99999999999980993, 676.5203681218851, -1259.1392167224028,
    771.32342877765313, -176.61502916214059, 12.507343278686905,
    -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7,
)

# B_2 .. B_20 as floats: 20 Bernoulli corrections keep the Euler-Maclaurin remainder
# below 1e-16 even at |Im s| = 100.
_BERN_C = tuple(float(Fraction(f)) for f in _BERN_DEC)

# Two more terms, used only by the Hurwitz tail.  Measured over the 56 (s, a) pairs the
# inversion formula produces: going from 10 to 12 terms gains a factor of 3, and 14, 15
# or 16 terms gain nothing further, because the floor there is the Euler-Maclaurin
# truncation for Re s < 0 rather than the tail series.  Kept separate from _BERN_DEC so
# the 50-digit Stirling series is unchanged.
_BERN_HURWITZ = _BERN_C + (float(Fraction("854513/138")),
                           float(Fraction("-236364091/2730")))

# Bernoulli terms the Decimal head sums.  Twelve (B_2..B_24) is where float64 stops
# benefiting, but the Decimal path is limited by this count rather than by the head:
# at |s| = 22.5 a 12-term tail truncates at 3e-10, a 16-term one at 3e-25 and a
# 20-term one at 5e-37 (measured at 90 digits).  _BERN_EXACT already carries B_2..B_40,
# so the extra terms cost only their own Decimal arithmetic.
_HURWITZ_TAIL_TERMS = 20

# Band of Re s < 0 where the Decimal head is used, and how many terms it takes.  All
# measured over |z| = 70 .. 1e7 with non-integer s: float64 with the short head holds
# 1e-16 below |s| = 4 and degrades to 3e-10 by |s| = 8.5, where it is out of digits.
# In Decimal the head count has to grow with |s| as well, since the cancellation grows
# like n_terms^{|Re s|}: 8 terms hold 1e-15 to |s| = 16.5, 12 terms hold 7e-15 at
# 17.5, 24 terms hold 4e-13 at 20.5.
#
# Lengthening the head past 24 makes the sum worse (at 40 terms it is 1e-11 already at
# |s| = 34.5), because the extra cancellation eats the digits the tail would have bought.
_HURWITZ_DEC_MIN = 5.0
# Ceiling of the Decimal band.  It is set by the Bernoulli TAIL COUNT, not by precision:
# at |s| = 40.5 a fixed 20-term tail is wrong by 5e-2 at 81 digits and identical at
# 120, because the corrections have not turned over yet (their ratio there is 6.5e-3 a
# term).  With _hurwitz_tail_terms below the sum is bit-identical to mpmath (300 dps)
# at every |s| = 70.5, 71.5, ... 108.5 on three complex a, and then at every
# |s| = 108.5, 109.0, ... 148.0 on two, including the orders the old four-term margin
# missed; it measured 1e5 relative error above the ceiling of 34, where the float64
# head was all that ran.  The ceiling is the tail table's last order: |s| = 150 takes
# 81 terms, i.e. B_162, and |s| = 152 would take 82, i.e. B_164.  The last half-step
# costs accuracy at the very top: |s| = 149.5 measures 1.2e-13 where 148.5 and 149.25
# measure 1.8e-14 and 1.9e-14.
# Working digits are not the limit -- the same readings hold from 110 upward (the
# measured error is truncation, identical at 110, 140, 170 and 200 digits).
_HURWITZ_DEC_MAX = 150.0


def _hurwitz_tail_terms(as_: float) -> int:
    """
    Bernoulli corrections for the Decimal sum.

    The truncation error is the size of the first omitted term, and the terms only turn
    over near k ~ pi|s|, so the count has to grow with |s|: the measured minimum for
    1e-14 on this band is |s|/2 + 1 against this rule, i.e. the rule keeps five terms of
    margin.  A fixed 20 is what set the old ceiling of 34: at |s| = 39 it is 4e-9 and no
    amount of working precision repairs that (measured the same at 82, 90, 100 and 120
    digits).      Four terms of margin was not enough at every order -- sweeping
    |s| = 70.5 .. 100.5 it left 5.2e-14 at |s| = 73.5, where the omitted term sits on a
    tail maximum -- and six is bit-identical to mpmath across that whole sweep.  The
    same margin holds to the table's end: |s| = 148.5, 149.25 and 149.5 measure
    1.8e-14, 1.9e-14 and 1.2e-13 against mpmath (300 dps) on three complex z, and the
    order -150 itself, the first that needs B_162, is bit-identical on two complex a.
    """
    return max(_HURWITZ_TAIL_TERMS, int(as_ / 2.0) + 6)


_HURWITZ_DEC_DIGITS = 55            # working digits up to |s| = 34 (measured 5e-15)
_HURWITZ_DEC_DIGITS_WIDE = 110      # ... and above it, unchanged out to |s| = 150
_HURWITZ_DEC_NARROW_MAX = 34.0

# Cancellation meter for the float64 head: its relative error is ~eps * scale/|total|
# (see the end of _hurwitz_zeta_cplx), so a ratio above this hands the sum to the
# Decimal head rather than returning the degraded value.
_HURWITZ_LOSS = 1e3


def _hurwitz_head_terms(as_: float) -> int:
    """Head length for the Decimal sum, from the measured ladder above."""
    if as_ <= 16.5:
        return 8
    if as_ <= 19.0:
        return 12
    return 24


# Term budget and edge of the complex Erdelyi expansion.  Its term ratio is |ln z|/(2pi),
# so at |ln z| = 5 convergence needs ~160 terms at 1e-16; the cap leaves room, and past
# the edge the sum is handed to the Jonquiere inversion (see _polylog_cplx).
_POLYLOG_ERDELYI_LN = 5.0
_POLYLOG_ERDELYI_TERMS = 400


def _loggamma_cplx(w: complex) -> complex:
    """
    log Gamma(w) on the principal branch.

    Lanczos for Re w >= 1/2; otherwise the reflection formula
    Gamma(w) Gamma(1-w) = pi/sin(pi w) maps the evaluation into that half-plane.
    """
    w = complex(w)
    if w.real < 0.5:
        return cmath.log(math.pi / cmath.sin(math.pi * w)) - _loggamma_cplx(1.0 - w)
    z = w - 1.0
    x = _LANCZOS_C[0] + sum(c / (z + i) for i, c in enumerate(_LANCZOS_C[1:], 1))
    t = z + 7.5
    return 0.5 * math.log(2.0 * math.pi) + (z + 0.5) * cmath.log(t) - t + cmath.log(x)


def _zeta_cplx(s: complex) -> complex:
    """
    Riemann zeta(s) for complex s != 1.

    Re s >= 1/2   Euler-Maclaurin with N ~ 2|s| terms and 20 Bernoulli corrections.
    Re s <  1/2   functional equation, mapping to Re(1-s) > 1/2.

    The functional equation is assembled as a sum of complex logarithms rather than a
    product of factors: for |Im s| ~ 100 the factor Gamma(1-s) alone is ~1e-68 while
    zeta(1-s) is ~1e68, and multiplying them in float64 would cancel two 17-digit
    numbers down to the few digits of the answer.
    """
    s = complex(s)
    if s == 1.0 + 0.0j:
        raise ValueError("zeta has a pole at s = 1")

    if s.real < 0.5:
        if s == 0.0 + 0.0j:
            return complex(-0.5)         # sin(pi s/2) = 0 here too, but zeta(0) != 0
        if s.imag == 0.0:
            # Same trap as the real path: sin(pi * -30) is -1.1e-15 in float, not 0, and
            # the functional equation turns that into ~1e19.  Catch the trivial zeros
            # exactly and reduce the angle modulo 2 before multiplying by pi.
            if s.real == math.floor(s.real) and int(s.real) % 2 == 0 and s.real < 0:
                return complex(0.0)
            sinpart = math.sin(math.pi * ((0.5 * s.real) % 2.0))
        else:
            sinpart = cmath.sin(0.5 * math.pi * s)
        if sinpart == 0:
            return complex(0.0)          # trivial zeros at s = -2, -4, ...
        return cmath.exp(
            s * math.log(2.0)
            + (s - 1.0) * math.log(math.pi)
            + cmath.log(sinpart)
            + _loggamma_cplx(1.0 - s)
            + cmath.log(_zeta_cplx(1.0 - s))
        )

    n_terms = max(24, int(2.0 * abs(s)) + 20)
    total = sum(n ** (-s) for n in range(1, n_terms))
    ln_n = math.log(n_terms)
    total += cmath.exp((1.0 - s) * ln_n) / (s - 1.0)
    total += 0.5 * cmath.exp(-s * ln_n)

    # Rising factorial (s)_{2k-1} = s(s+1)...(s+2k-2), built incrementally.
    rising = 1.0 + 0.0j
    fac = 1.0
    for k, b in enumerate(_BERN_C, start=1):
        if k == 1:
            rising = s
        else:
            rising *= (s + 2.0 * k - 3.0) * (s + 2.0 * k - 2.0)
        fac *= (2 * k - 1) * (2 * k)
        total += b / fac * rising * cmath.exp((-s - 2.0 * k + 1.0) * ln_n)
    return total


def _eta_euler(s: float, terms: int = 60) -> float:
    """
    Dirichlet eta eta(s) = sum (-1)^{n-1} n^-s for s > 0, by Euler's transformation:

        sum_{n>=0} (-1)^n a_n = sum_{k>=0} Delta^k a_0 / 2^{k+1},   a_n = (n+1)^-s.

    The plain eta series converges only like n^-s (useless for s < 1); the Euler
    transform converges geometrically, and this is what makes zeta usable on (0, 1).
    """
    # In-place difference table: the transform is O(terms^2), and rebuilding a fresh
    # list each level doubled the allocation cost for no reason.
    row = [(n + 1.0) ** (-s) for n in range(terms)]
    total = 0.0
    half = 0.5
    n = terms
    for _ in range(terms):
        total += row[0] * half
        half *= 0.5
        if n == 1:
            break
        n -= 1
        for i in range(n):
            row[i] -= row[i + 1]
        if abs(row[0] * half) <= EPS * abs(total):
            break
    return total


def zeta(s: float | complex) -> np.float64 | np.complex128:
    """
    Riemann zeta(s), real or complex, s != 1.

    Real s (np.float64 result):
      s > 1        Euler-Maclaurin
      0 < s < 1    eta(s)/(1 - 2^{1-s}), eta by the Euler-transformed alternating series
      s < 0        functional equation zeta(s) = 2^s pi^{s-1} sin(pi s/2) Gamma(1-s) zeta(1-s),
                   evaluated in log space because |zeta| reaches ~1e78 near s = -160
                   (the Erdelyi expansion in polylog needs exactly those arguments).
      s = 0        -1/2

    Complex s (np.complex128): _zeta_cplx; ~1e-14 relative for |Im s| <= 100.
    """
    if np.iscomplexobj(s):
        return np.complex128(_zeta_cplx(complex(s)))

    s = float(s)
    if s == 1.0:
        raise ValueError("zeta has a pole at s = 1")
    if s > 1.0:
        return np.float64(_zeta_em(s))
    if s == 0.0:
        return np.float64(-0.5)
    if s > 0.0:
        # eta(s) = (1 - 2^{1-s}) zeta(s)
        return np.float64(_eta_euler(s) / (1.0 - 2.0 ** (1.0 - s)))

    # s < 0: functional equation, log space.
    # Trivial zeros must be caught exactly: computing sin(pi s/2) in float for
    # s = -60 gives 1.1e-14 rather than 0, and that 1e-14 is then amplified by
    # exp(log Gamma(61) + ...) into an O(1e19) bogus value.
    if s == math.floor(s) and int(s) % 2 == 0:
        return np.float64(0.0)          # trivial zeros at s = -2, -4, ...

    # Reduce the angle modulo 2 in units of (s/2) before multiplying by pi: for
    # s = -160.5 the naive argument is -252.1, whose ulp is 5.7e-14 and which
    # therefore perturbs sin by ~6e-14 relative -- that dominates the whole result.
    sinpart = math.sin(math.pi * ((0.5 * s) % 2.0))
    if sinpart == 0.0:
        return np.float64(0.0)
    one_minus = 1.0 - s                 # > 1
    z_om = float(_zeta_em(one_minus))
    sign = (1.0 if sinpart > 0 else -1.0) * (1.0 if z_om > 0 else -1.0)

    # The log of the result is O(|s| log|s|); in float that alone costs ~1e-13
    # relative after exp, so the product is assembled in 50-digit decimal.
    ln2, lnpi = _ln_constants()
    with localcontext() as ctx:
        ctx.prec = _DEC_PREC
        ln_abs = (Decimal(s) * ln2
                  + Decimal(s - 1.0) * lnpi
                  + Decimal(str(abs(math.sin(math.pi * ((0.5 * s) % 2.0))))).ln()
                  + _loggamma_dec(Decimal(one_minus))
                  + Decimal(str(abs(z_om))).ln())
        # exp must also happen in Decimal: float(ln_abs) has a 5.7e-14 ulp at
        # ln_abs ~ 331, which exp turns straight into 5.7e-14 relative error.
        try:
            value = ln_abs.exp()
        except Exception:                                   # pragma: no cover
            return np.float64(sign * math.inf)
    return np.float64(sign * float(value))


# ---------------------------------------------------------------------------
# Quadrature for the crossover band
# ---------------------------------------------------------------------------

def _quad_panels(f, a: float, b: float, npanel: int = 24, npts: int = 16) -> float:
    """
    Composite Gauss-Legendre quadrature of f on [a, b], all panels evaluated at once.

    A per-panel Python loop with an np.dot each cost ~1500 us for the Fermi-Dirac
    crossover; evaluating the whole (panel x node) grid in one call is ~50 us and is
    bit-for-bit as accurate for the same node count.
    """
    nodes, weights = gauss_legendre(npts)
    h = (b - a) / npanel
    mids = a + (np.arange(npanel) + 0.5) * h
    xs = mids[:, None] + (0.5 * h) * nodes[None, :]
    vals = f(xs)
    return float(0.5 * h * np.dot(vals, weights).sum())


# ---------------------------------------------------------------------------
# Fermi-Dirac / Bose-Einstein
# ---------------------------------------------------------------------------

def _fermi_non_degenerate(j: float, x: float) -> float:
    """F_j(x) = sum_{n>=1} (-1)^{n+1} e^{nx} / n^{j+1}, valid for x << 0."""
    ex = math.exp(x)
    total = 0.0
    n = 1
    while True:
        term = (-1.0) ** (n + 1) * ex ** n / n ** (j + 1.0)
        total += term
        if abs(term) <= EPS * abs(total):
            break
        n += 1
        if n > 5000:
            break
    return total


def _sommerfeld(j: float, x: float) -> float:
    """
    F_j(x) ~ x^{j+1}/Gamma(j+2) * [1 + pi^2/6 (j+1)j/x^2
                                  + 7 pi^4/360 (j+1)j(j-1)(j-2)/x^4 + ...]
    """
    x2 = x * x
    # k-th correction: 2(1 - 2^{1-2k}) zeta(2k) * prod_{i=0}^{2k-2}(j+1-i) / x^{2k}
    ser = 1.0
    prod = 1.0
    for k in range(1, 5):
        prod *= (j + 1.0 - (2.0 * k - 2.0)) * (j + 1.0 - (2.0 * k - 1.0))
        coeff = 2.0 * (1.0 - 2.0 ** (1 - 2 * k)) * float(zeta(2 * k))
        ser += coeff * prod / (x2 ** k)
    return math.exp((j + 1.0) * math.log(x) - float(log_gamma(j + 2.0))) * ser


def fermi_dirac(j: float, x: float) -> np.float64:
    """
    Fermi-Dirac integral F_j(x) = 1/Gamma(j+1) int_0^inf t^j/(e^{t-x}+1) dt.

    Non-degenerate series for x < -1, Gauss-Legendre quadrature on the crossover band
    -1 <= x <= 5, Sommerfeld expansion above 5.
    """
    j = float(j)
    x = float(x)

    if x < _SERIES_MAX_X:
        return np.float64(_fermi_non_degenerate(j, x))

    if x > _QUAD_MAX_X:
        return np.float64(_sommerfeld(j, x))

    # Crossover: integrate t^j/(e^{t-x}+1) on [0, T]; beyond T the Fermi factor
    # decays like e^{-(t-x)} and the tail is negligible at float64.
    T = max(x, 0.0) + 60.0
    scale = math.exp(-float(log_gamma(j + 1.0)))

    # Substitute t = u^2 so that t^j = u^{2j} is smooth at the origin.  For fractional
    # j (e.g. j = 1/2) the raw integrand has an unbounded derivative at t = 0, which
    # costs Gauss-Legendre about six digits; the substitution removes it.
    def g(us):
        ts = us * us
        return 2.0 * us ** (2.0 * j + 1.0) / (np.exp(ts - x) + 1.0)

    val = _quad_panels(g, 0.0, math.sqrt(T))
    return np.float64(val * scale)


def bose_einstein(j: float, x: float) -> np.float64:
    """
    Bose-Einstein integral G_j(x) = 1/Gamma(j+1) int_0^inf t^j/(e^{t-x}-1) dt, x < 0.

    Defined only for x < 0 (the integrand has a pole at t = x otherwise).  For x < -1
    the series sum_{n>=1} e^{nx}/n^{j+1} is used; otherwise quadrature.
    """
    j = float(j)
    x = float(x)

    if x >= 0.0:
        raise ValueError("bose_einstein requires x < 0")

    if x < _SERIES_MAX_X:
        ex = math.exp(x)
        total = 0.0
        n = 1
        while True:
            term = ex ** n / n ** (j + 1.0)
            total += term
            if abs(term) <= EPS * abs(total):
                break
            n += 1
            if n > 5000:
                break
        return np.float64(total)

    T = 60.0
    scale = math.exp(-float(log_gamma(j + 1.0)))

    # Same t = u^2 substitution as in fermi_dirac (smooths t^j at the origin).
    def g(us):
        ts = us * us
        return 2.0 * us ** (2.0 * j + 1.0) / (np.exp(ts - x) - 1.0)

    val = _quad_panels(g, 0.0, math.sqrt(T))
    return np.float64(val * scale)


# ---------------------------------------------------------------------------
# Polylogarithm
# ---------------------------------------------------------------------------

# Order above which the Eulerian Horner moves to Decimal; see _polylog_neg_int_dec.
_EULER_DEC_MIN = 18


@functools.lru_cache(maxsize=64)
def _eulerian_row(n: int) -> tuple[int, ...]:
    """
    Eulerian numbers <n,0>, <n,1>, ..., <n,n-1>, as exact integers.

    A(n,k) = (n-k) A(n-1,k-1) + (k+1) A(n-1,k), A(1,0) = 1.
    """
    row = [1]
    for m in range(2, n + 1):
        row = [(m - k) * (row[k - 1] if k else 0)
               + (k + 1) * (row[k] if k < len(row) else 0)
               for k in range(m)]
    return tuple(row)


def _polylog_neg_int(n: int, z: float | complex):
    """
    Li_{-n}(z) = z A_n(z) / (1 - z)^{n+1}, with A_n the nth Eulerian polynomial.

    Exact for every z (it is a rational function), so it replaces the power series
    sum z^k k^n, which cancels catastrophically as soon as the terms grow before they
    decay: at z = -0.9, n = 50 the terms reach ~1e133 while the value is ~1e77, and
    the measured relative error of the series was 6e57 -- no digits survive.  The
    rational form also removes the 1/(1-z) stall approaching the z = 1 pole, because
    the numerator does not vanish there.  Past n = 18 the Horner itself runs out of
    float64 digits and is handed to _polylog_neg_int_dec.
    """
    row = _eulerian_row(n)
    if n > _EULER_DEC_MIN:
        return _polylog_neg_int_dec(n, row, z)
    acc = 0.0
    for coef in reversed(row):
        acc = acc * z + coef          # Horner; complex once z is complex
    return z * acc / (1.0 - z) ** (n + 1)


def _polylog_neg_int_dec(n: int, row: tuple, z: float | complex):
    """
    The same rational form, with the Horner sum in Decimal.

    The rational form is exact in principle but the numerator's intermediate values
    grow far past the answer (at n = 200 the Horner sum reaches ~1e380 against a value
    of ~1e274), and float64 loses the cancelled digits: measured over z in
    [-0.99, 0.99], the worst relative error is 5e-15 at n = 15, 1.2e-13 at n = 20 and
    1e-7 at n = 50.  Float64 also cannot hold the row itself past n = 171 -- the
    Eulerian numbers leave the exponent range and the conversion raises OverflowError.
    The working precision has to grow with n as well: 25 digits hold n = 50, 40 hold
    n = 120 and 55 hold n = 200 (measured against exact Fraction arithmetic), so the
    20 + n/3 below clears all three.
    """
    if isinstance(z, complex):
        zr, zi = z.real, z.imag
    else:
        zr, zi = float(z), 0.0
    with localcontext() as ctx:
        ctx.prec = 20 + n // 3
        # from_float, not Decimal(z): the repr round-trip would move z off the float
        # the caller passed, and at (1 - z) ~ 1e-9 that shift amplifies by n/(1-z).
        zd = (Decimal.from_float(zr), Decimal.from_float(zi))
        acc = (Decimal(0), Decimal(0))
        for coef in reversed(row):
            acc = _dec_cadd(_dec_cmul(acc, zd), (Decimal(coef), Decimal(0)))
        one_minus = (Decimal(1) - zd[0], -zd[1])
        q = _dec_cdiv(_dec_cmul(zd, acc), _dec_pow_int(one_minus, n + 1))
        # Past n ~ 200 the value exceeds 1e308 and float() gives inf, which is how the
        # rest of the library reports overflow (gamma(1000), ei(800), i0(800)).
        out = complex(float(q[0]), float(q[1]))
    return out if isinstance(z, complex) else out.real


def _polylog_series(s: float, z: float) -> float:
    """
    Li_s(z) = sum z^n/n^s by direct summation.

    The stopping test accounts for the geometric tail: for z > 0 the remaining sum is
    ~ z^N/(N^s (1-z)), i.e. 1/(1-z) times the last term.  So the last term must be
    smaller than eps*|total|*(1-z), not just eps*|total| -- otherwise the truncation
    error at z = 0.9999 is ~2e-8 relative, which is exactly what was measured before
    this fix.
    """
    total = 0.0
    comp = 0.0            # Neumaier compensation: at z = 0.9999 this loop runs ~4e5
    term_pow = z          # terms, and naive summation leaves ~1e-12 relative error.
    n = 1
    gap = max(1.0 - abs(z), 1e-16)
    while True:
        term = term_pow / n ** s
        t = total + term
        if abs(total) >= abs(term):
            comp += (total - t) + term
        else:
            comp += (term - t) + total
        total = t
        if abs(term) <= EPS * abs(total) * gap:
            break
        n += 1
        term_pow *= z
        if n > 4000000:
            break
    return total + comp


def _harmonic(n: int) -> float:
    return math.fsum(1.0 / k for k in range(1, n + 1))


def _polylog_erdelyi(s: float, z: float) -> float:
    """
    Jonquiere/Erdelyi expansion, convergent for |ln z| < 2 pi (i.e. z > e^{-2pi}):

        Li_s(z) = sum_{k>=0} zeta(s-k) (ln z)^k / k! + Gamma(1-s) (-ln z)^{s-1}.

    For integer n = s >= 1 the Gamma factor and the k = n-1 term of the sum are each
    poles whose combination is finite (DLMF 25.12.12):

        Li_n(z) = sum_{k != n-1} zeta(n-k) L^k/k! + L^{n-1}/(n-1)! (H_{n-1} - ln(-L)).

    Each term is assembled in log space: zeta(s-k) reaches ~1e78 at k ~ 60, and the
    product zeta(s-k) L^k/k! would otherwise overflow or cancel badly.
    """
    L = math.log(z)                 # negative for 0 < z < 1
    absL = -L
    log_absL = math.log(absL)

    n_int = int(round(s))
    is_int = abs(s - n_int) < 1e-12 and n_int >= 1
    pole_k = n_int - 1 if is_int else -1

    # For sk = s - k < 0 the functional equation is needed for zeta(sk), and its
    # log|Gamma(1-sk)| factor grows by exactly one unit of argument per k.  Walk it
    # incrementally (one Decimal log-gamma for the whole sum) instead of calling
    # _loggamma_dec per term, which cost ~150 us each and made a single
    # polylog(2, 0.6) take 4 ms.
    ln2, lnpi = _ln_constants()
    # ... and then used as floats.  Every term of the sum is assembled in log space and
    # exponentiated at the end, so the Decimal copy bought no digits the float64 inputs
    # (zeta, sin, and the 17-digit log-gamma) do not already limit: it cost one 50-digit
    # .ln() per order (measured 400 of the 670 us in polylog(2, 0.9)).
    ln2 = float(ln2)
    lnpi = float(lnpi)
    k_neg = max(0, int(math.ceil(s)))          # first k with s - k < 0
    x_neg = 1.0 - s + k_neg                    # = 1 - (s - k_neg), always > 1
    if k_neg < 200:
        with localcontext() as ctx:
            ctx.prec = _DEC_PREC
            ln_gamma_x = float(_loggamma_dec(Decimal(x_neg)))
    else:
        ln_gamma_x = 0.0

    total = 0.0
    log_fac = 0.0                   # ln k!
    small_streak = 0
    for k in range(0, 200):
        sk = s - k
        if k == pole_k:
            # skip: handled below via the (H_{n-1} - ln(-L)) combination
            log_fac += math.log(k + 1)
            continue

        if abs(sk - 1.0) < 1e-13:
            # zeta pole from a non-integer s landing exactly on 1; cannot occur for
            # the k values we reach, but skip rather than divide by zero.
            log_fac += math.log(k + 1)
            continue

        if sk > 0.0:
            zk = float(zeta(sk))
            if zk == 0.0:
                sign, log_abs_zk = 0.0, 0.0
            else:
                sign, log_abs_zk = math.copysign(1.0, zk), math.log(abs(zk))
        elif sk == 0.0:
            sign, log_abs_zk = -1.0, math.log(0.5)
        else:
            # functional equation in log space, with ln Gamma(x) already at hand
            x = 1.0 - sk
            sinp = math.sin(math.pi * ((0.5 * sk) % 2.0))
            if sinp == 0.0 or sk == math.floor(sk) and int(sk) % 2 == 0:
                sign, log_abs_zk = 0.0, 0.0
            else:
                zom = _zeta_em(x)          # > 0 for x > 1
                log_abs_zk = (sk * ln2 + (sk - 1.0) * lnpi
                              + math.log(abs(sinp)) + ln_gamma_x + math.log(zom))
                sign = 1.0 if sinp > 0 else -1.0

        if sign == 0.0:
            term = 0.0
        else:
            log_term = log_abs_zk + k * log_absL - log_fac
            if log_term < -745.0:
                term = 0.0
            else:
                term = math.copysign(math.exp(log_term), sign * (-1.0) ** k)
        total += term
        # Trivial zeta zeros interleave the series, and zeta(-2) evaluates to ~2e-18
        # rather than exactly 0, so a single small term is not evidence of
        # convergence: breaking on it truncates at k = 4 and costs ~2e-6 at z = 0.6.
        # Require a streak of small terms instead.
        if k > 2 and abs(term) <= EPS * abs(total):
            small_streak += 1
            if small_streak >= 4:
                break
        else:
            small_streak = 0
        log_fac += math.log(k + 1)
        # advance ln Gamma(x) -> ln Gamma(x + 1) for the next k
        if sk < 0.0:
            ln_gamma_x += math.log(1.0 - sk)

    if is_int:
        log_coef = pole_k * log_absL - float(log_gamma(n_int))
        # L^{n-1} = (-1)^{n-1} |L|^{n-1}, and L < 0 here: the sign must be restored.
        coef = math.exp(log_coef) * (-1.0 if pole_k % 2 else 1.0)
        # (-ln z) is positive here, so ln(-L) is real
        total += coef * (_harmonic(pole_k) - log_absL)
    else:
        # Gamma(1-s) (-ln z)^{s-1}, valid for non-integer s.  log_gamma gives log|Gamma|,
        # so the sign of Gamma(1-s) has to be restored by hand: Gamma is negative on
        # (-1,0), (-3,-2), (-5,-4), ... i.e. where floor(x) is odd.  Dropping it makes
        # Li_{1.5}(0.6) come out 5.87 instead of 0.798.
        x = 1.0 - s
        sign = -1.0 if (x < 0.0 and int(math.floor(x)) % 2 == 1) else 1.0
        log_coef = float(log_gamma(x)) + (s - 1.0) * log_absL
        if log_coef > -745.0:
            total += sign * math.exp(log_coef)
    return total


def _hurwitz_zeta_cplx(s: complex, a: complex) -> complex:
    """
    Hurwitz zeta(s, a) for complex s != 1 by Euler-Maclaurin.

    The tail is summed with 12 Bernoulli corrections (B_2..B_24) over a short head sum
    whose length is chosen by the rule below.  At a non-positive integer order the sum
    is not used at all: the value is an exact Bernoulli polynomial (_hurwitz_zeta_neg_int),
    which is the only case that needed more than float64.  Elsewhere the loss is
    cancellation between head and tail, and here more Bernoulli terms do not help it
    (10 -> 12 is a factor 3, 14 or 16 nothing at all); the Decimal path below is the
    other regime, where the tail is what limits the accuracy and 20 terms are used.

    a is taken as the REPRESENTATIVE of its class modulo 1 that lies in (0, 1] -- not as
    the analytic continuation.  Jonquiere's argument is a = ln z/(2 pi i), so
    Re a = arg(z)/(2 pi) always lies in (-1/2, 1/2]; the cut of Li_s (arg z = 0) maps to
    Re a = 0, and the representative has to claim those points for one side.  Taking
    (0, 1] claims them from above, which is the lower side of the cut, the value mpmath
    returns for real z > 1.

    Do NOT "fix" this by using the continuation zeta(s,a) = zeta(s,a+1) + a^-s: that is
    a different function, and it changes the inverted value by an O(1) factor
    (measured: relative error 1.8 at z = 70) rather than by rounding.
    """
    s = complex(s)
    while a.real <= 0.0:
        a += 1.0
    while a.real > 1.0:
        a -= 1.0

    if s.real <= 0.0 and s.imag == 0.0 and s.real == math.floor(s.real):
        return _hurwitz_zeta_neg_int(int(-s.real), a)

    # Head-sum length, and the two regimes pull in opposite directions.
    # For Re s >= 0 the head terms decay or hold still, so the only cost of a longer
    # head is the truncation error it removes: N ~ 2|s|, at least 8.
    # For non-integer Re s < 0 the head grows like N^{1-Re s} and then cancels against
    # the tail integral, so a longer head is worse, not better: measured on
    # |z| = 1e3..1e7, at s = 6 the error is 9e-13 with N = 3 but 2e-10 with N = 6.  The
    # three-way split below is measured, and it is not monotone in |s| -- scanning
    # N = 2..6 per order puts the optimum at 5 for |s| <= 3.6, at 2 around |s| = 5..9 and
    # back at 4 by |s| = 19 -- so it is kept as measured rather than "simplified" to one
    # value.  Integer orders never reach this choice: they return before it.
    as_ = abs(s)
    if s.real >= 0.0:
        n_terms = max(8, int(2.0 * as_))
    else:
        n_terms = 6 if as_ < 1.25 else 4 if as_ < 3.5 else 3

    if s.real < 0.0 and _HURWITZ_DEC_MIN < as_ <= _HURWITZ_DEC_MAX:
        # Longer head in Decimal, for the band where float64 spends its 16 digits on
        # cancellation: 2e-9 -> 1e-15 at |s| = 9.2, at ~3 ms a call (more terms higher up).
        return _hurwitz_zeta_dec(s, a, _hurwitz_head_terms(as_))

    total = 0.0j
    scale = 0.0                      # sum of |term|: the cancellation meter below
    for k in range(n_terms):
        term = cmath.exp(-s * cmath.log(a + k))
        total += term
        scale += abs(term)
    x = a + n_terms
    ln_x = cmath.log(x)
    term = cmath.exp((1.0 - s) * ln_x) / (s - 1.0)
    total += term
    scale += abs(term)
    term = 0.5 * cmath.exp(-s * ln_x)
    total += term
    scale += abs(term)

    # sum_k B_2k/(2k)! (s)_{2k-1} x^{-s-2k+1}
    rising = s                       # (s)_{2k-1} at k = 1
    fac = 2.0                        # (2k)!
    x_pow = cmath.exp((-s - 1.0) * ln_x)
    for k, b in enumerate(_BERN_HURWITZ, start=1):
        term = b / fac * rising * x_pow
        total += term
        scale += abs(term)
        rising *= (s + 2.0 * k - 1.0) * (s + 2.0 * k)
        fac *= (2.0 * k + 1.0) * (2.0 * k + 2.0)
        x_pow /= x * x
    # This sum is only as accurate as |total| / scale says: each term carries eps of
    # its own size, so the relative error is ~eps*scale/|total| whatever the head and
    # tail lengths are.  Where that is worse than the band the Decimal head provides,
    # redo it there instead of returning the degraded value -- this is what the
    # inversion needed at |ln z| ~ 5 and |1 - s| ~ 4, where it measured 2e-12.
    # Only below Re s = 0, and only up to the band's ceiling: the Decimal routine's head
    # length rule is the non-integer negative-order one, and above the ceiling the
    # digits it works in are no longer enough (measured 1e5 relative error at s = 40).
    if (s.real < 0.0 and as_ <= _HURWITZ_DEC_MAX
            and scale > _HURWITZ_LOSS * abs(total)):
        return _hurwitz_zeta_dec(s, a, _hurwitz_head_terms(as_))
    return total


def _polylog_jonquiere(s: complex, z: complex) -> complex:
    """
    Li_s(z) = (2 pi)^s e^(i pi s/2)/Gamma(s) zeta(1-s, ln z/(2 pi i)) - e^(i pi s) Li_s(1/z)

    DLMF 25.12.13, valid for every z outside [0, inf).  This is the continuation that
    covers |z| -> infinity: it reduces the argument to 1/z, which is inside the power
    series, at the price of one Hurwitz zeta evaluation.

    Accuracy is limited by the Hurwitz zeta it contains.  For an integer order that is
    exact (the Bernoulli polynomial), so the whole inversion measures 1e-15 at |s| = 40;
    a non-integer order is carried by the Decimal head over the whole band, |1 - s| <=
    150, and measures 1.8e-14 .. 1.2e-13 there (worst at the top half-step) against a
    limit of |s| * eps in this
    float64 prefactor; the float64 sum it falls back to outside that band measures its
    own cancellation and hands over to Decimal when it has spent more than ~1e3 of its
    1e16 margin.  The
    Gamma prefactor and the rest term are both ~1e-15; the Erdelyi branch has no such
    loss and is preferred wherever it converges (|ln z| < 5).
    """
    a = cmath.log(z) / (2.0j * math.pi)
    rest = cmath.exp(1j * math.pi * s) * _polylog_cplx(s, 1.0 / z)
    if s.imag == 0.0 and s.real == math.floor(s.real) and s.real <= 0.0:
        # 1/Gamma(s) = 0 at the non-positive integers.  Returning before the Hurwitz
        # call also avoids both _loggamma_cplx's sin(0) and zeta(1, .) at s = 0.
        return -rest
    lead = cmath.exp(s * math.log(2.0 * math.pi) + 0.5j * math.pi * s
                     - _loggamma_cplx(s))
    return lead * _hurwitz_zeta_cplx(1.0 - s, a) - rest


def _polylog_cplx(s: complex, z: complex) -> complex:
    """
    Li_s(z) for complex s and z, principal branch (cut along [1, inf)).

    |z| < 1/2         power series, |z|^n geometric convergence
    |ln z| < 5        Erdelyi expansion in powers of ln z
    |ln z| >= 5       Jonquiere inversion, then the power series at 1/z

    Together these cover the whole plane except the cut itself, without a domain bound
    on |z| (before the inversion was added, |z| > ~90 raised ValueError).  The first two pieces
    are the same series the real path uses; only the branch bookkeeping is simpler,
    since cmath.log keeps the imaginary part that log|z| throws away.
    """
    s = complex(s)
    z = complex(z)

    if z == 0.0:
        return complex(0.0)
    if z == 1.0:
        # Li_s(1) = zeta(s); the series itself diverges for Re s <= 1 but the analytic
        # continuation to z -> 1 from below lands on zeta(s) for Re s > 1 only.
        return _zeta_cplx(s)

    if s.imag == 0.0 and s.real <= -1.0 and s.real == math.floor(s.real):
        # Negative integer order: the rational form, exact for every z and unaffected
        # by the cut (see _polylog_neg_int).
        return complex(_polylog_neg_int(int(-s.real), z))

    if abs(z) < 0.5:
        total = 0.0j
        zp = z                      # z^n
        n = 1
        az = abs(z)
        while n <= 20000:
            term = zp / n ** s
            total += term
            # Geometric tail: the remaining mass is ~1/(1-|z|) times the last term.
            if abs(term) <= EPS * abs(total) * (1.0 - az):
                break
            n += 1
            zp *= z
        return total

    L = cmath.log(z)
    # The Erdelyi series converges for |ln z| < 2 pi -- its term ratio is |ln z|/2 pi --
    # and it has no cancellation, so it is the accurate route everywhere it converges:
    # measured 1e-16 out to |ln z| = 5 (z ~ 150).  Past that the ratio approaches 1 and
    # the terms stop converging, so fall back to the inversion, which converges the other
    # way and covers the rest of the plane.
    if abs(L) < _POLYLOG_ERDELYI_LN:
        total = _polylog_erdelyi_cplx(s, z, L, _POLYLOG_ERDELYI_TERMS)
        if total is not None:
            return total
    return _polylog_jonquiere(s, z)


def _polylog_erdelyi_cplx(s: complex, z: complex, L: complex,
                          max_terms: int) -> complex | None:
    """
    Li_s(z) = sum_k zeta(s-k) L^k/k! + Gamma(1-s)(-L)^(s-1), the Erdelyi expansion,
    or None if it has not converged after max_terms terms.
    """
    # An integer s >= 1 puts a pole of the Gamma factor on top of the k = s-1 term of
    # the sum; the finite combination is the DLMF 25.12.12 limit.
    n_int = None
    if s.imag == 0.0:
        n = int(round(s.real))
        if n >= 1 and abs(s.real - n) < 1e-12:
            n_int = n
    pole_k = n_int - 1 if n_int is not None else -1

    # For real z > 1 the point sits on the branch cut.  The principal log(-L) puts it on
    # the upper side; conjugating that logarithm moves the whole sum to the lower side,
    # which is the convention mpmath and DLMF use for real arguments above the cut.
    ln_negL = cmath.log(-L)
    if z.imag == 0.0 and z.real > 1.0:
        ln_negL = ln_negL.conjugate()

    total = 0.0j
    lpow = 1.0 + 0.0j           # L^k
    log_fac = 0.0               # ln k!
    small_streak = 0
    for k in range(0, max_terms):
        if k != pole_k:
            try:
                # The order matters: zeta(s-k) grows like (k/2 pi e)^k while 1/k!
                # decays faster, so multiplying zeta by L^k first overflows at
                # k ~ 178 -- the last term the series needs near the window edge,
                # where it is already ~1e-15 and the old order bailed out with None
                # instead of converging.  Applying the factorial first keeps every
                # intermediate inside float64, and lets 1/k! underflow to zero there.
                term = _zeta_cplx(s - k) * math.exp(-log_fac) * lpow
            except (OverflowError, ZeroDivisionError):
                return None         # zeta(s-k) left float64: the sum cannot proceed
            if not (math.isfinite(term.real) and math.isfinite(term.imag)):
                return None         # same, for the intermediate products that overflow
            total += term
            # Trivial zeta zeros interleave the series, so one small term is not
            # convergence: at s = 1, z = 1/2 the k = 3 term is ~1e-19 because
            # zeta(-2) = 0, and breaking there costs 1e-4 relative.
            if k > 2 and abs(term) <= EPS * abs(total):
                small_streak += 1
                if small_streak >= 4:
                    break
            else:
                small_streak = 0
        lpow *= L
        log_fac += math.log(k + 1)
    else:
        return None                 # max_terms exhausted without convergence

    if n_int is not None:
        # L^{n-1}/(n-1)! * (H_{n-1} - ln(-L)).  The ratio is accumulated as a product:
        # (n-1)! leaves float64 at n = 172, and forming it first made every integer
        # order above that raise OverflowError instead of returning a value.
        ratio = 1.0 + 0.0j
        for i in range(1, pole_k + 1):
            ratio *= L / i
        if not (math.isfinite(ratio.real) and math.isfinite(ratio.imag)):
            return None             # the pole term overflowed: let the inversion try
        total += ratio * (_harmonic(pole_k) - ln_negL)
    else:
        total += cmath.exp(_loggamma_cplx(1.0 - s) + (s - 1.0) * ln_negL)
    return total


def polylog(s: float | complex, z: float | complex) -> np.float64 | np.complex128:
    """
    Polylogarithm Li_s(z).

    s a negative integer (any real z, including z > 1): the exact rational form
    z A_n(z)/(1-z)^{n+1}, which has no cut and no cancellation.

    Real z <= 1 (np.float64 result):
      |z| <= 1/2 and z < 0      direct power series
      |z| > 1/2 (z < 1)         Erdelyi expansion in ln z
      z = 1                     zeta(s) (s > 1)
      z <= -1                   Li_s(z) = -F_{s-1}(ln(-z)) (Fermi-Dirac crossing)

    Any complex argument (np.complex128 result): _polylog_cplx, which covers every z
    outside the cut [1, inf).
    """
    if np.iscomplexobj(s) or np.iscomplexobj(z):
        return np.complex128(_polylog_cplx(complex(s), complex(z)))

    s = float(s)
    z = float(z)

    if s == math.floor(s) and s <= -1.0:
        # Negative integer order is a rational function, so it has no branch cut and
        # is real for every real z -- including z > 1, hence this check comes first.
        return np.float64(_polylog_neg_int(int(-s), z))

    if z > 1.0:
        # Li_s(x) is genuinely complex for real x > 1, so this cannot stay a float64
        # result; the caller has to opt into the complex branch by passing a complex z.
        raise ValueError(
            "polylog: real z > 1 lies on the branch cut; pass a complex z (e.g. z + 0j) "
            "to get the principal complex value"
        )

    if z == 1.0:
        return np.float64(float(zeta(s)))

    if z <= -1.0:
        # Li_s(-e^t) = -F_{s-1}(t)
        return np.float64(-float(fermi_dirac(s - 1.0, math.log(-z))))

    # -1 < z < 0: the power series converges geometrically (|z| < 1) and the
    # Erdelyi expansion is unavailable because ln z is not real.
    # For z above ~1/2 the Erdelyi expansion in powers of ln z converges very fast
    # (ln z -> 0), so it covers z arbitrarily close to 1 without the 1/(1-z) stall of
    # the power series.  Below 1/2 the plain series wins.
    if z > 0.5:
        return np.float64(_polylog_erdelyi(s, z))

    return np.float64(_polylog_series(s, z))


# ---------------------------------------------------------------------------
# Debye
# ---------------------------------------------------------------------------

def debye(n: int, x: float) -> np.float64:
    """
    Debye function D_n(x) = n/x^n int_0^x t^n/(e^t - 1) dt.

    Small x: Bernoulli series from t/(e^t-1) = sum_k B_k t^k/k!
             D_n(x) = 1 - n x/(2(n+1)) + n x^2/(...) ... evaluated by expanding the
             integrand and integrating term by term.
    Large x: D_n(x) -> n Gamma(n+1) zeta(n+1)/x^n (plus an O(n e^{-x}) tail).
    """
    n = int(n)
    x = float(x)
    if n < 1:
        raise ValueError("debye requires n >= 1")
    if x < 0.0:
        raise ValueError("debye requires x >= 0")
    if x == 0.0:
        return np.float64(1.0)

    if x > 50.0:
        # Gamma(n+1) zeta(n+1) = int_0^inf t^n/(e^t-1) dt
        g = math.exp(float(log_gamma(n + 1.0)))
        return np.float64(n * g * float(zeta(n + 1.0)) / x ** n)

    # Quadrature with the removable singularity handled at t = 0.
    def f(ts):
        # t^n/(e^t - 1) -> t^{n-1} as t -> 0; np.where avoids 0/0 on the first node.
        with np.errstate(divide="ignore", invalid="ignore"):
            val = np.where(ts == 0.0, 0.0, ts ** n / np.expm1(ts))
        return val

    val = _quad_panels(f, 0.0, x, npanel=max(8, int(x * 4)), npts=20)
    return np.float64(n * val / x ** n)
