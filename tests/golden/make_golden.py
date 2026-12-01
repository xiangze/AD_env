"""Write the golden outputs of the four reference-generation implementations (TODO.md B3).

Run ONCE, at the start of B3, with the implementations as they are:

    python tests/golden/make_golden.py

Writes tests/golden/reference_<impl>.npz (one array per case). Do not re-run to make a
failing test pass: if a golden has to change, write the reason in TODO.md and stop.
"""
from __future__ import annotations

import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "src")))   # adenv

from tests.golden.cases import N, make_cases  # noqa: E402
from tests.golden.impls import IMPLS, reference  # noqa: E402


def main():
    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=HERE, text=True).strip()
    except Exception:  # noqa: BLE001
        commit = "unknown"
    cases = make_cases()
    for name in IMPLS:
        out = {case: reference(name, c, N) for case, c in cases.items()}
        path = os.path.join(HERE, "reference_%s.npz" % name)
        if os.path.exists(path):
            sys.exit("%s already exists; golden files are made once (see the docstring)" % path)
        np.savez(path, _commit=np.array(commit), **out)
        print("wrote", path)


if __name__ == "__main__":
    main()
