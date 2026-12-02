"""src/tools_cosim/extract_plan.py → src/control/run_cosim.py(LQR)の通しテスト。合成した UniAD / VAD 形式の pkl を使う。

    python3 -m pytest -q scripts/tests
"""
import os
import pickle
import subprocess
import sys

import numpy as np
import pytest

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EXTRACT = os.path.join(REPO, "src", "tools_cosim", "extract_plan.py")


def straight_left_turn_lidar(n=6, v=5.0, dt=0.5):
    """LiDAR 座標系 [x 右, y 前] で、前進しながら左へ寄る累積軌道 (n,2)。"""
    s = v * dt * np.arange(1, n + 1)
    return np.stack([-0.02 * s ** 2, s], axis=1)


def run_extract(tmp_path, obj, *extra):
    pkl = tmp_path / "res.pkl"
    pickle.dump(obj, open(pkl, "wb"))
    out = tmp_path / "plan.npz"
    r = subprocess.run([sys.executable, EXTRACT, "--in", str(pkl), "--out", str(out), *extra],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return np.load(out, allow_pickle=True), out


def test_uniad_format(tmp_path):
    traj = straight_left_turn_lidar()
    res = {"bbox_results": [{"planning_traj": traj[None], "token": f"t{i}", "command": np.array([0, 0, 1])}
                            for i in range(4)]}
    d, _ = run_extract(tmp_path, res)
    wp = d["waypoints"]
    assert wp.shape == (4, 7, 2)
    np.testing.assert_allclose(wp[0, 0], [0, 0])                  # 現在位置を先頭に追加
    np.testing.assert_allclose(wp[0, 1:, 0], traj[:, 1])          # 前方 = LiDAR y
    np.testing.assert_allclose(wp[0, 1:, 1], -traj[:, 0])         # 左 = -LiDAR x → 左折で正
    assert (wp[0, 1:, 1] > 0).all()
    np.testing.assert_allclose(d["v"], 5.0, atol=0.1)
    assert list(d["token"]) == ["t0", "t1", "t2", "t3"] and list(d["command"]) == [2] * 4


def test_vad_format_selects_command_and_cumsums(tmp_path):
    traj = straight_left_turn_lidar()
    deltas = np.diff(np.vstack([np.zeros((1, 2)), traj]), axis=0)
    preds = np.stack([deltas * 0 + [1.0, 0.0], deltas, deltas * 0 + [-1.0, 0.0]])   # (3,6,2): 右/左/直進
    res = [{"pts_bbox": {"ego_fut_preds": preds, "ego_fut_cmd": np.array([[[[0, 1, 0]]]])}} for _ in range(3)]
    d, _ = run_extract(tmp_path, res)
    np.testing.assert_allclose(d["waypoints"][0, 1:, 0], traj[:, 1])
    assert list(d["command"]) == [1] * 3 and list(d["token"]) == [""] * 3


def test_ego_frame_and_no_origin(tmp_path):
    traj = np.stack([np.arange(1, 7) * 2.0, np.zeros(6)], axis=1)       # すでに [前, 左]
    d, _ = run_extract(tmp_path, {"bbox_results": [{"planning_traj": traj}]}, "--frame", "ego", "--no-origin")
    np.testing.assert_allclose(d["waypoints"][0], traj)


def test_unknown_format_fails(tmp_path):
    pkl = tmp_path / "x.pkl"
    pickle.dump({"foo": 1}, open(pkl, "wb"))
    r = subprocess.run([sys.executable, EXTRACT, "--in", str(pkl), "--out", str(tmp_path / "o.npz")],
                       capture_output=True, text=True)
    assert r.returncode != 0 and "どの結果形式でもありません" in r.stderr


def test_end_to_end_with_run_cosim_lqr(tmp_path):
    pytest.importorskip("scipy")
    res = {"bbox_results": [{"planning_traj": straight_left_turn_lidar()[None]} for _ in range(5)]}
    _, npz = run_extract(tmp_path, res)
    csv = tmp_path / "trace.csv"
    r = subprocess.run([sys.executable, os.path.join(REPO, "src", "control", "run_cosim.py"), "--controller", "lqr",
                        "--plan", str(npz), "--out", str(csv)], capture_output=True, text=True, cwd=REPO)
    assert r.returncode == 0, r.stderr
    rows = csv.read_text().strip().splitlines()
    assert rows[0] == "frame,a_mps2,delta_rad,solver_status,controller" and len(rows) == 6
    deltas = [float(x.split(",")[2]) for x in rows[1:]]
    assert deltas[0] > 0                                  # 左に寄る計画 → 左操舵(+)
    # 各フレームは独立に解く(状態を持ち越さない)ので、同じ計画が続けば入力も同じ
    accels = [float(x.split(",")[1]) for x in rows[1:]]
    assert max(deltas) - min(deltas) < 1e-9 and max(accels) - min(accels) < 1e-9


def test_sparsedrive_format(tmp_path):
    traj = straight_left_turn_lidar()
    res = [{"img_bbox": {"final_planning": traj, "planning_score": np.zeros((3, 6))}} for _ in range(2)]
    d, _ = run_extract(tmp_path, res)
    assert d["waypoints"].shape == (2, 7, 2)
    np.testing.assert_allclose(d["waypoints"][1, 1:, 0], traj[:, 1])
    assert (d["waypoints"][0, 1:, 1] > 0).all() and list(d["command"]) == [-1, -1]
