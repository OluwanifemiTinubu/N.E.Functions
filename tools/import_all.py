"""Import every module the installed distribution ships, from outside the checkout.

Run after a non-editable install.  This is the packaging gate: a subpackage that the
packaging metadata forgets cannot pass by being found on the source tree, because the
working directory is unrelated to it and the import has to resolve through the install.
CI runs it in the packaging job; `make packaging` runs it in a throwaway venv.
"""

import importlib
import pathlib
import pkgutil
import sys

import special_math


def main() -> int:
    root = pathlib.Path(special_math.__file__).resolve().parent
    if "site-packages" not in str(root):
        raise SystemExit(f"imported the checkout, not the install: {root}")

    names = ["special_math"] + [
        m.name for m in pkgutil.walk_packages(special_math.__path__,
                                              prefix="special_math.")
    ]
    for name in names:
        importlib.import_module(name)
    print(f"imported {len(names)} modules from {root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
