"""Print the differences between the four reference implementations as Markdown (for docs/reference_diff.md).

    python tests/golden/diff_report.py
"""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "src")))   # adenv

from tests.golden.cases import make_cases  # noqa: E402
from tests.golden.impls import IMPLS  # noqa: E402

COLS = ("X", "Y", "psi", "v")


def fmt(x):
    if not np.isfinite(x):
        return "NaN"
    return "0" if x == 0 else ("%.2e" % x if x < 1e-3 else "%.3f" % x)


def main():
    g = {i: np.load(os.path.join(HERE, "reference_%s.npz" % i)) for i in IMPLS}
    cases = sorted(make_cases())
    for base, other in (("acados_mpc", "lqr"), ("acados_mpc", "b2d"), ("acados_mpc", "rollout")):
        print("\n#### %s vs %s（最大絶対差）\n" % (other, base))
        print("| case | " + " | ".join(COLS) + " |")
        print("|---|" + "---|" * len(COLS))
        for c in cases:
            a, b = g[base][c], g[other][c]
            d = np.abs(a - b)
            row = []
            for k in range(4):
                both_nan = np.isnan(a[:, k]) & np.isnan(b[:, k])
                one_nan = np.isnan(a[:, k]) ^ np.isnan(b[:, k])
                if one_nan.any():
                    row.append("NaN の位置が違う")
                else:
                    dk = d[~both_nan, k]
                    row.append(fmt(dk.max()) if dk.size else "両方 NaN")
            print("| %s | %s |" % (c, " | ".join(row)))
    print("\n#### NaN を含む行の数（contains_nan）\n")
    print("| impl | NaN 行 / 21 |")
    print("|---|---|")
    for i in IMPLS:
        print("| %s | %d |" % (i, int(np.isnan(g[i]["contains_nan"]).any(axis=1).sum())))


if __name__ == "__main__":
    main()
