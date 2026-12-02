"""Golden tests for reference generation (TODO.md B3 / B4).

B3 fixed the outputs of the four implementations (tests/golden/reference_<impl>.npz). In B4 all
four call adenv.control.plan_reference, whose behaviour was decided on 2026-12-02
(docs/reference_diff.md "決定"). The B3 goldens are NOT regenerated:
  - every (implementation, case) pair not listed in CHANGED must still match its B3 golden;
  - every pair listed in CHANGED must differ from it (so the list cannot go stale), and the
    reason is the decision named there;
  - the shared function is fixed by its own golden (reference_unified.npz, written once in B4),
    and every implementation must agree with it.
Tolerances are fixed (rtol=1e-6, atol=1e-9) and must not be widened.
"""
import os

import numpy as np
import pytest

from adenv.control import plan_reference
from tests.golden.cases import N, make_cases
from tests.golden.impls import IMPLS, reference

GOLDEN = os.path.join(os.path.dirname(__file__), "golden")
CASES = make_cases()
TOL = dict(rtol=1e-6, atol=1e-9)
REJECTED = {"contains_nan"}   # decision: non-finite input raises ValueError

_STOP = "停止中は直前の向きを保つ"
_UNWRAP = "psi を unwrap する"
_EXTRAP = "Tf は予測ホライズンのみ。計画より先は外挿"
_V0 = "v[0] を現在速度で上書き"
CHANGED = {
    ("acados_mpc", "arc_then_stop"): _STOP,
    ("acados_mpc", "u_turn"): _UNWRAP,
    ("acados_mpc", "horizon_mismatch"): _EXTRAP,
    ("lqr", "arc_then_stop"): _STOP,
    ("lqr", "u_turn"): _UNWRAP,
    ("lqr", "horizon_mismatch"): _EXTRAP,
    ("b2d", "arc_then_stop"): _STOP,
    ("rollout", "arc_then_stop"): _V0,
    ("rollout", "hard_decel"): _V0,
    ("rollout", "left_arc"): _V0,
    ("rollout", "right_arc"): _V0,
    ("rollout", "tight_left_arc"): _V0,
    ("rollout", "noisy_left_arc"): _V0,
    ("rollout", "u_turn"): _V0,
}
PAIRS = [(i, c) for i in IMPLS for c in sorted(CASES) if c not in REJECTED]


def _legacy(impl):
    return np.load(os.path.join(GOLDEN, "reference_%s.npz" % impl))


def _tf(case):
    c = CASES[case]
    return c.get("tf", c["dt"] * (len(c["pts"]) - 1))


@pytest.mark.parametrize("impl,case", [p for p in PAIRS if p not in CHANGED])
def test_unchanged_cases_match_b3_golden(impl, case):
    got = reference(impl, CASES[case], N)
    assert got.shape == (N + 1, 4)
    np.testing.assert_allclose(got, _legacy(impl)[case], **TOL)


@pytest.mark.parametrize("impl,case", sorted(CHANGED))
def test_changed_cases_differ_from_b3_golden(impl, case):
    got = reference(impl, CASES[case], N)
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(got, _legacy(impl)[case], **TOL)


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("case", sorted(REJECTED))
def test_non_finite_plan_is_rejected(impl, case):
    with pytest.raises(ValueError):
        reference(impl, CASES[case], N)


@pytest.mark.parametrize("case", sorted(set(CASES) - REJECTED))
def test_shared_function_matches_unified_golden(case):
    c = CASES[case]
    got = plan_reference(c["pts"], c["dt"], N, _tf(case), c["v_now"])
    np.testing.assert_allclose(got, np.load(os.path.join(GOLDEN, "reference_unified.npz"))[case], **TOL)


@pytest.mark.parametrize("impl,case", PAIRS)
def test_every_implementation_agrees_with_shared_function(impl, case):
    c = CASES[case]
    # b2d has no Tf parameter: its horizon is always the plan duration
    tf = c["dt"] * (len(c["pts"]) - 1) if impl == "b2d" else _tf(case)
    want = plan_reference(c["pts"], c["dt"], N, tf, c["v_now"])
    np.testing.assert_allclose(reference(impl, c, N), want, **TOL)


def test_golden_files_cover_all_cases():
    for impl in IMPLS:
        assert set(CASES) <= set(_legacy(impl).files), impl
    assert set(CASES) - REJECTED <= set(np.load(os.path.join(GOLDEN, "reference_unified.npz")).files)
