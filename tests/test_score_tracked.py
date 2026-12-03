"""C2: score_tracked.py — the numpy core (no torch, no upstream code).

The upstream metrics run only inside the uniad2 / vad containers. Here a stand-in backend with
the same contract (inputs, trajectories in the LiDAR frame -> {metric: value}) checks:
  - the frame conversion is the exact inverse of extract_plan.py's [X, Y] = [y, -x],
  - with the identity tracker the re-scored metrics equal the original ones (delta exactly 0),
  - mismatched runs / shuffled frames / wrong frame conversion are refused, not scored.
The in-container check that identity reproduces the real A2 / A3 numbers is in docs/baseline.md (C2).
"""
import numpy as np
import pytest

from tools_cosim import score_tracked as st

rng = np.random.default_rng(0)
T, M = 12, 6
PRED = np.cumsum(rng.normal([0.3, 2.0], 0.4, size=(T, M, 2)), axis=1).astype(np.float32).astype(np.float64)
GT = PRED + rng.normal(0, 0.5, size=PRED.shape)


def extract_plan_lidar(traj):
    """What src/tools_cosim/extract_plan.py does (--frame lidar), with the origin prepended."""
    xy = np.stack([traj[..., 1], -traj[..., 0]], axis=-1)
    return np.concatenate([np.zeros(xy.shape[:-2] + (1, 2)), xy], axis=-2)


PLAN_WPS = extract_plan_lidar(PRED)


def l2_backend(inputs, trajs):
    """Stand-in metric with the backends' contract: per-time L2 (UniAD style) averaged over samples."""
    e = np.linalg.norm(trajs - inputs["gt"], axis=-1).mean(axis=0)
    return {f"l2_at_{t}s": float(v) for t, v in zip(st.UNIAD_TIMES, e)}


def rollout_npz(tmp_path, tracked_ctrl_xy, plan_ctrl_xy):
    p = tmp_path / "tracked.npz"
    pt = np.concatenate([tracked_ctrl_xy, np.zeros(tracked_ctrl_xy.shape[:-1] + (1,))], axis=-1)
    pp = np.concatenate([plan_ctrl_xy, np.zeros(plan_ctrl_xy.shape[:-1] + (1,))], axis=-1)
    np.savez(p, token=np.array([""] * len(pt)), poses_tracked=pt, poses_plan=pp, controller="lqr")
    return str(p)


def test_conversion_is_exact_inverse_of_extract_plan():
    back = st.control_to_lidar(PLAN_WPS[:, 1:])
    assert np.array_equal(back, PRED)          # a swap and a sign change: exact, not approximate


def test_uniad_metric_frame_undoes_the_in_place_negation():
    """UniAD: the pkl holds the model output with x negated (PlanningMetric.update does it in place)."""
    model_out = PRED
    pkl = model_out * np.array([-1.0, 1.0])
    plan_wps = extract_plan_lidar(pkl)
    assert np.array_equal(st.control_to_uniad_metric(plan_wps[:, 1:]), model_out)
    tracked, checks = st.load_tracked("identity", plan_wps, model_out, to_metric=st.TO_METRIC_FRAME["uniad"])
    assert np.array_equal(tracked, model_out) and checks["plan_vs_recorded_max_abs"] == 0.0
    with pytest.raises(ValueError, match="does not match"):           # the VAD conversion would be wrong here
        st.load_tracked("identity", plan_wps, model_out, to_metric=st.TO_METRIC_FRAME["vad"])


def test_identity_tracker_reproduces_open_loop_metrics_exactly():
    tracked, checks = st.load_tracked("identity", PLAN_WPS, PRED)
    res = st.score(l2_backend, {"gt": GT}, tracked, PRED)
    assert res["plan"] == l2_backend({"gt": GT}, PRED)
    assert res["tracked"] == res["plan"]
    assert all(v == 0.0 for v in res["delta"].values())
    assert checks["plan_vs_recorded_max_abs"] == 0.0


def test_rollout_that_follows_the_plan_exactly_is_identity(tmp_path):
    path = rollout_npz(tmp_path, PLAN_WPS[:, 1:], PLAN_WPS[:, 1:])
    tracked, _ = st.load_tracked(path, PLAN_WPS, PRED)
    assert np.array_equal(tracked, PRED)


def test_tracking_error_changes_the_metric(tmp_path):
    shifted = PLAN_WPS[:, 1:] + np.array([0.0, 0.5])          # 0.5 m to the left in X-fwd / Y-left
    tracked, _ = st.load_tracked(rollout_npz(tmp_path, shifted, PLAN_WPS[:, 1:]), PLAN_WPS, PRED)
    np.testing.assert_allclose(tracked - PRED, np.broadcast_to([-0.5, 0.0], PRED.shape))  # = 0.5 m left in LiDAR
    res = st.score(l2_backend, {"gt": GT}, tracked, PRED)
    assert any(v != 0 for v in res["delta"].values())


def test_shuffled_frames_are_refused():
    with pytest.raises(ValueError, match="does not match"):
        st.load_tracked("identity", PLAN_WPS[::-1].copy(), PRED)


def test_wrong_frame_convention_is_refused():
    as_if_ego = np.concatenate([np.zeros((T, 1, 2)), PRED], axis=1)      # extract_plan --frame ego
    with pytest.raises(ValueError, match="does not match"):
        st.load_tracked("identity", as_if_ego, PRED)


def test_different_run_lengths_are_refused(tmp_path):
    with pytest.raises(ValueError, match="not the same run"):
        st.load_tracked("identity", PLAN_WPS[:5], PRED)
    path = rollout_npz(tmp_path, PLAN_WPS[:5, 1:], PLAN_WPS[:5, 1:])
    with pytest.raises(ValueError, match="rollout has"):
        st.load_tracked(path, PLAN_WPS, PRED)


def test_rollout_from_another_plan_is_refused(tmp_path):
    other = PLAN_WPS[:, 1:] + 1.0
    with pytest.raises(ValueError, match="poses_plan does not match"):
        st.load_tracked(rollout_npz(tmp_path, other, other), PLAN_WPS, PRED)
