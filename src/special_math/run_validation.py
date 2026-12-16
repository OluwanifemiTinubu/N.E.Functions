#!/usr/bin/env python3
"""
Run every validation suite for special_math/ with src/ on sys.path.

    python3 src/special_math/run_validation.py            # full sweep
    python3 src/special_math/run_validation.py gaussian   # only suites whose name matches

Each suite prints its own summary; this driver prints a final table and exits non-zero
if any suite failed, so it can gate CI.
"""
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SUITES = [
    ("polynomials", "core/polynomials.py"),
    ("fractions", "core/fractions.py"),
    ("elliptic_agm", "core/elliptic_agm.py"),
    ("api", "families (API contract)"),
    ("gaussian", "families/gaussian.py"),
    ("exponential", "families/exponential.py"),
    ("gamma", "families/gamma.py"),
    ("elliptic", "families/elliptic.py"),
    ("bessel", "families/bessel.py"),
    ("statistical", "families/statistical.py"),
]


def main(argv):
    pattern = argv[1] if len(argv) > 1 else None
    from importlib import import_module

    rows = []
    hard_failure = False
    for name, target in SUITES:
        if pattern and pattern not in name:
            continue
        started = time.time()
        try:
            module = import_module(f"special_math.validation.test_{name}")
            ok = module.run_all()
        except Exception:
            traceback.print_exc()
            ok = False
            hard_failure = True
        rows.append((name, target, ok, time.time() - started))

    if not rows:
        print(f"no suite matched {pattern!r}")
        return 2

    print()
    print("=" * 72)
    print("FULL VALIDATION SWEEP")
    print("=" * 72)
    print(f"{'suite':<14}{'module':<26}{'result':<9}{'time':>8}")
    print("-" * 72)
    for name, target, ok, secs in rows:
        print(f"{name:<14}{target:<26}{'PASS' if ok else 'FAIL':<9}{secs:>7.2f}s")
    print("-" * 72)
    npass = sum(1 for r in rows if r[2])
    print(f"{npass}/{len(rows)} suites passed")
    print("=" * 72)
    return 0 if (npass == len(rows) and not hard_failure) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
