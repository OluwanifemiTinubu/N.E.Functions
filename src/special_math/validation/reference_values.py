"""
Reference decimals copied from published tables, independent of mpmath.

Every other accuracy check in this directory compares one engine's float64 answer with
mpmath's high-precision one.  That catches a bug in this library, but the two share all
the conventions the code was written from: a wrong branch, swapped arguments, or a
constant copied from the wrong line would pass both.  The values below are copied as
printed by their source and converted to the nearest float64 here, so the comparison is
against a number this library did not compute.

Each source is an OEIS entry that prints the decimal expansion of the constant in its
title, so the number can be checked against the page without a second engine.  The
tolerance in the suites is 1e-14: the printed values carry 19 or more significant
digits, so the last printed digit cannot move the float by more than a few 1e-16, and
anything larger is a real disagreement.
"""

# name: (printed value, source)
PINNED = {
    # --- zeta and related (family 6) ---
    "zeta(3)": ("1.2020569031595942853997", "OEIS A002117, Apery's constant"),
    "zeta(5)": ("1.036927755143369926331365486457", "OEIS A013663, zeta(5)"),
    # --- gamma (family 3) ---
    "gamma(1/3)": ("2.6789385347077476336556929409746776441286893779573011009",
                   "OEIS A073005, Gamma(1/3)"),
    "gamma(1/4)": ("3.6256099082219083119306851558676720029951676828800654674333",
                   "OEIS A068466, Gamma(1/4)"),
    "euler_gamma": ("0.57721566490153286060651209008240243104215933593992",
                    "OEIS A001620, Euler's constant"),
    # --- elliptic (family 4) and the AGM it is built on ---
    "K(1/sqrt2)": ("1.854074677301371918433850347195260046217598823521766905585928045056021",
                   "OEIS A093341, the lemniscate case, ellipticK(1/sqrt 2)"),
    "E(1/sqrt2)": ("1.3506438810476755025201747353387258413495223669243545453232537",
                   "OEIS A257407, ellipticE(1/sqrt 2)"),
    "agm(1,sqrt2)": ("1.19814023473559220743992249228", "OEIS A053004, AGM(1,sqrt 2)"),
    # --- bessel (family 5) ---
    "Ai(0)": ("0.35502805388781723926006318600418317639797917419917724058332651030081",
              "OEIS A284867, Ai(0)"),
    "J0(1)": ("0.765197686557966551449717526", "OEIS A334380, BesselJ(0,1)"),
    # --- gaussian (family 1) ---
    "erf(1)": ("0.84270079294971486934122063508260925929606699796630290845993789783",
               "OEIS A099286, erf(1)"),
    "dawson(1)": ("0.5380795069127684191363874204075567547919750017539",
                  "OEIS A087654, Dawson's integral at 1"),
    # --- exponential (family 2) ---
    "Ei(1)": ("1.89511781635593675546652", "OEIS A091725, Ei(1)"),
}


def ref(name):
    """The pinned value as the nearest float64."""
    return float(PINNED[name][0])


def source(name):
    """Where the pinned value was printed."""
    return PINNED[name][1]
