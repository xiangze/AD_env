"""C4: traffic_rollout.py with a stand-in tracker (no acados, no scipy needed for the core)."""
import numpy as np

from tools_cosim import traffic_rollout as tr
from adenv.traffic import StopArea

DT = 0.5


def speed_tracker(ctrl, x, ref, N):
    """Follows the reference speed and heading of the first reference stage (perfect-ish tracker)."""
    a = np.clip((ref[1, 3] - x[3]) / 0.2, -4.0, 2.0)
    return np.array([a, 0.0]), 0


def plan(v, n=6):
    return np.column_stack([v * DT * np.arange(n + 1), np.zeros(n + 1)])


def box(x0, x1):
    return StopArea([(x0, -2), (x1, -2), (x1, 2), (x0, 2)], "TRAFFIC_LIGHT")


def test_constraint_prevents_feasible_violation_and_flags_infeasible():
    plans = [plan(5.0), plan(8.5)]
    v0s = np.array([5.0, 8.5])
    areas = [[box(12, 14)], [box(3.5, 5)]]             # 2nd: 2.5 m stop point at 8.5 m/s: infeasible
    rows = tr.evaluate(plans, v0s, areas, None, speed_tracker, dt=DT, margin=1.0, a_brake=3.0,
                       N=20, Tf=2.0, L=2.9)
    assert [r["feasible"] for r in rows] == [True, False]
    ok = rows[0]
    assert ok["raw_violation"] and ok["raw_plan_violation"]
    assert not ok["constrained_violation"] and not ok["constrained_plan_violation"]
    # the stand-in tracker lags the reference a little; staying within the 1 m margin = not entering
    assert -1.0 < ok["constrained_stop_error"] < 1.0
    s = tr.summarize(rows)
    assert s["n_frames_with_stop"] == 2 and s["n_feasible"] == 1
    assert s["constrained"]["violations_feasible"] == 0 and s["raw"]["violations_feasible"] == 1


def test_frames_without_active_stop_are_skipped():
    inactive = StopArea([(12, -2), (14, -2), (14, 2), (12, 2)], "TURN_STOP", active=False)
    rows = tr.evaluate([plan(5.0)], np.array([5.0]), [[inactive]], None, speed_tracker, dt=DT,
                       margin=1.0, a_brake=3.0, N=20, Tf=2.0, L=2.9)
    assert rows == [] and tr.summarize(rows)["n_frames_with_stop"] == 0


def test_load_areas_round_trip(tmp_path):
    p = tmp_path / "a.npz"
    np.savez(p, token=np.array(["t0", "t1"]), area_frame=np.array([1, 1]),
             area_kind=np.array(["STOP_SIGN", "PED_CROSSING"]), area_offsets=np.array([0, 3, 7]),
             vertices=np.arange(14, dtype=float).reshape(7, 2))
    per, toks = tr.load_areas(str(p), 2)
    assert toks == ["t0", "t1"] and per[0] == [] and len(per[1]) == 2
    assert per[1][0].active and not per[1][1].active and len(per[1][1].polygon) == 4
