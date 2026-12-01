"""Write the golden output of adenv.control.plan_reference (TODO.md B4). Run ONCE, at the start of B4:

    python tests/golden/make_golden_unified.py

Writes tests/golden/reference_unified.npz (one array per case; cases that are rejected, e.g.
contains_nan, are not stored). Do not re-run to make a failing test pass: if this golden has to
change, write the reason in TODO.md and stop. The B3 goldens (reference_<impl>.npz) stay as they are.
"""
from __future__ import annotations

import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "src")))   # adenv

from adenv.control import plan_reference  # noqa: E402
from tests.golden.cases import N, make_cases  # noqa: E402


def main():
    path = os.path.join(HERE, "reference_unified.npz")
    if os.path.exists(path):
        sys.exit("%s already exists; golden files are made once (see the docstring)" % path)
    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=HERE, text=True).strip()
    except Exception:  # noqa: BLE001
        commit = "unknown"
    out = {}
    for name, c in make_cases().items():
        tf = c.get("tf", c["dt"] * (len(c["pts"]) - 1))
        try:
            out[name] = plan_reference(c["pts"], c["dt"], N, tf, c["v_now"])
        except ValueError as e:
            print("skip %s: %s" % (name, e))
    np.savez(path, _commit=np.array(commit), **out)
    print("wrote", path)


if __name__ == "__main__":
    main()
