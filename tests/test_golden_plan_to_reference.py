"""Golden tests for the four reference-generation implementations (TODO.md B3).

Each implementation is compared with its own golden (tests/golden/reference_<impl>.npz),
written once by tests/golden/make_golden.py. The implementations are NOT compared with each
other here; their differences are described in docs/reference_diff.md.
Tolerances are fixed (rtol=1e-6, atol=1e-9) and must not be widened.
"""
import os

import numpy as np
import pytest

from tests.golden.cases import N, make_cases
from tests.golden.impls import IMPLS, reference

GOLDEN = os.path.join(os.path.dirname(__file__), "golden")
CASES = make_cases()


@pytest.mark.parametrize("case", sorted(CASES))
@pytest.mark.parametrize("impl", IMPLS)
def test_reference_matches_golden(impl, case):
    golden = np.load(os.path.join(GOLDEN, "reference_%s.npz" % impl))
    got = reference(impl, CASES[case], N)
    assert got.shape == (N + 1, 4)
    np.testing.assert_allclose(got, golden[case], rtol=1e-6, atol=1e-9)


def test_golden_covers_all_cases():
    for impl in IMPLS:
        golden = np.load(os.path.join(GOLDEN, "reference_%s.npz" % impl))
        assert set(CASES) <= set(golden.files), impl
