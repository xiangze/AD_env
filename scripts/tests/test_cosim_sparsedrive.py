"""SparseDrive / SparseDriveV2 協調シミュレーション用ツールのテスト(navsim・GPU 不要)

  src/tools_cosim/rollout_tracking.py   計画を LQR で走らせた軌跡(scipy が要る)
  src/tools_cosim/navsim_plan_io.py     NAVSIM Trajectory 形式 ⇄ plan npz、スコア差分の要約
  src/tools_cosim/summarize_cosim.py    control/ の要約表

    python3 -m pytest -q scripts/tests
"""
import csv
import json
import math
import os
import subprocess
import sys

import numpy as np
import pytest

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TOOLS = os.path.join(REPO, "src", "tools_cosim")
sys.path.insert(0, TOOLS)
import navsim_plan_io as io_  # noqa: E402


def arc_poses(v=8.0, R=60.0, K=8, dt=0.5, left=True):
    """NAVSIM 形式 (K,3) [x 前, y 左, heading]。半径 R の円弧(left=True で左旋回)。"""
    s = v * dt * np.arange(1, K + 1)
    th = s / R
    sign = 1.0 if left else -1.0
    return np.stack([R * np.sin(th), sign * R * (1 - np.cos(th)), sign * th], axis=1)


def write_plan(tmp_path, poses_list, speeds, name="plan.npz"):
    p = tmp_path / name
    io_.poses_to_plan_npz(p, [f"tok{i}" for i in range(len(poses_list))], np.stack(poses_list), speeds)
    return p


# ---------------------------------------------------------------- navsim_plan_io
def test_poses_to_plan_npz_roundtrip(tmp_path):
    P = arc_poses()
    p = write_plan(tmp_path, [P, P], [8.0, 8.0])
    d = np.load(p, allow_pickle=True)
    assert d["waypoints"].shape == (2, 9, 2)
    np.testing.assert_allclose(d["waypoints"][0, 0], [0, 0])
    np.testing.assert_allclose(d["waypoints"][0, 1:], P[:, :2])
    plan = io_.load_plan_poses(p)
    np.testing.assert_allclose(plan["tok1"], P, rtol=1e-6)        # 元の heading を保持


def test_load_plan_poses_without_heading_derives_it(tmp_path):
    wps = np.zeros((1, 4, 2))
    wps[0, 1:, 0] = [1.0, 2.0, 3.0]                               # 直進
    p = tmp_path / "p.npz"
    np.savez(p, waypoints=wps, token=np.asarray(["a"]))
    np.testing.assert_allclose(io_.load_plan_poses(p)["a"][:, 2], 0.0)


def test_summarize_scores():
    a = {"t1": {"score": 0.9}, "t2": {"score": 0.5}, "t3": {"score": 1.0}}
    b = {"t1": {"score": 0.8}, "t2": {"score": 0.7}, "t4": {"score": 0.0}}
    s = io_.summarize_scores(a, b)
    assert s["n_tokens"] == 2 and s["n_worse"] == 1 and s["n_better"] == 1
    assert math.isclose(s["plan_score"], 0.7) and math.isclose(s["delta_score"], 0.05)


# ---------------------------------------------------------------- rollout_tracking
def run_rollout(tmp_path, plan, *extra):
    out, csv_ = tmp_path / "tracked.npz", tmp_path / "tracked.csv"
    r = subprocess.run([sys.executable, os.path.join(TOOLS, "rollout_tracking.py"), "--plan", str(plan),
                        "--out", str(out), "--csv", str(csv_), "--controller", "lqr", *extra],
                       capture_output=True, text=True, env={**os.environ, "MPC_DIR": os.path.join(REPO, "src", "control")})
    assert r.returncode == 0, r.stderr + r.stdout
    return np.load(out, allow_pickle=True), list(csv.DictReader(open(csv_))), r.stdout


def test_rollout_follows_feasible_plan(tmp_path):
    pytest.importorskip("scipy")
    plan = write_plan(tmp_path, [arc_poses(left=True), arc_poses(left=False), arc_poses(R=1e6)], [8.0, 8.0, 8.0])
    d, rows, out = run_rollout(tmp_path, plan, "--wheelbase", "3.089")
    tr = d["poses_tracked"]
    assert tr.shape == (3, 8, 3) and d["poses_plan"].shape == (3, 8, 3)
    assert (d["err_max"] < 1.0).all(), d["err_max"]               # 緩い円弧は 1 m 以内で追える
    assert tr[0, -1, 1] > 1.0 and tr[1, -1, 1] < -1.0              # 左旋回 / 右旋回の向き
    assert tr[0, -1, 2] > 0 and tr[1, -1, 2] < 0
    assert abs(tr[2, -1, 1]) < 0.1 and abs(tr[2, -1, 0] - 32.0) < 1.5
    assert [r["token"] for r in rows] == ["tok0", "tok1", "tok2"] and "err_max mean" in out


def test_rollout_reports_saturation_on_infeasible_plan(tmp_path):
    pytest.importorskip("scipy")
    # 半径 3.5 m の旋回は L=2.9 m では δ = atan(2.9/3.5) ≈ 0.69 rad が要り、上限 0.6 rad を超える
    # → 舵角が張り付き、追従誤差が残る
    plan = write_plan(tmp_path, [arc_poses(v=4.0, R=3.5)], [4.0])
    d, _, _ = run_rollout(tmp_path, plan)
    assert d["sat_delta"][0] > 0.2 and d["err_max"][0] > 0.5


def test_rollout_from_stop_and_limit(tmp_path):
    pytest.importorskip("scipy")
    stop = np.zeros((8, 3))
    plan = write_plan(tmp_path, [stop, arc_poses()], [0.0, 8.0])
    d, rows, _ = run_rollout(tmp_path, plan, "--limit", "1")
    assert len(rows) == 1 and np.abs(d["poses_tracked"][0]).max() < 0.05   # 停止計画なら動かない


def test_rollout_rejects_plan_without_origin(tmp_path):
    p = tmp_path / "bad.npz"
    np.savez(p, waypoints=np.ones((1, 7, 2)), v=np.ones(1), token=np.asarray(["x"]))
    r = subprocess.run([sys.executable, os.path.join(TOOLS, "rollout_tracking.py"), "--plan", str(p),
                        "--out", str(tmp_path / "o.npz")], capture_output=True, text=True,
                       env={**os.environ, "MPC_DIR": os.path.join(REPO, "src", "control")})
    assert r.returncode != 0 and "現在位置 (0,0)" in r.stderr


# ---------------------------------------------------------------- summarize_cosim
def test_summarize_cosim_table(tmp_path):
    with open(tmp_path / "sv2_control_trace_lqr.csv", "w") as f:
        f.write("frame,a_mps2,delta_rad,solver_status,controller\n0,0.5,0.01,0,lqr\n1,-1.0,0.02,1,lqr\n")
    with open(tmp_path / "sv2_tracked_lqr.csv", "w") as f:
        f.write("token,err_max_m,err_mean_m,err_final_m,fail_rate,sat_delta,sat_accel\nt0,0.2,0.1,0.2,0,0,0\n")
    json.dump({"n_tokens": 5, "plan_score": 0.9, "tracked_score": 0.88, "delta_score": -0.02,
               "n_worse": 2, "n_better": 1}, open(tmp_path / "sv2_score_lqr.json", "w"))
    r = subprocess.run([sys.executable, os.path.join(TOOLS, "summarize_cosim.py"), str(tmp_path)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "| sv2_control_trace_lqr.csv | 2 | 50.0% |" in r.stdout
    assert "| sv2_tracked_lqr.csv | 1 | 0.200 |" in r.stdout
    assert "| sv2_score_lqr.json | 5 | 0.9000 | 0.8800 | -0.0200 | 2 / 1 |" in r.stdout
