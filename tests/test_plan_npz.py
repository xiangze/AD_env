"""Tests for adenv.plan_npz (spec: docs/plan_npz_spec.md, TODO.md B5)."""
import os
import subprocess
import sys

import numpy as np
import pytest

from adenv.plan_npz import load_plan_npz, save_plan_npz, validate_plan_arrays

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _wps(T=3, M=6):
    x = np.linspace(0.0, 15.0, M + 1)
    w = np.zeros((T, M + 1, 2))
    w[:, :, 0] = x
    return w


def test_roundtrip_all_keys(tmp_path):
    T, M = 3, 6
    poses = np.concatenate([_wps(T, M)[:, 1:], np.zeros((T, M, 1))], axis=2)
    path = str(tmp_path / "plan.npz")
    save_plan_npz(path, waypoints=_wps(T, M), v=[5.0, 5.0, 4.0], token=["a", "b", "c"],
                  command=np.array([0, 1, 2]), dt_wp=0.5, poses=poses, extra_key=np.arange(3))
    p = load_plan_npz(path)
    np.testing.assert_array_equal(p["waypoints"], _wps(T, M))
    np.testing.assert_array_equal(p["v"], [5.0, 5.0, 4.0])
    assert list(p["token"]) == ["a", "b", "c"]
    assert p["command"].tolist() == [0, 1, 2] and p["dt_wp"] == 0.5
    np.testing.assert_array_equal(p["poses"], poses)
    assert "extra_key" in np.load(path).files          # extra keys are kept, readers ignore them


def test_only_waypoints_uses_defaults(tmp_path):
    path = str(tmp_path / "plan.npz")
    np.savez(path, waypoints=_wps())
    p = load_plan_npz(path)
    assert p["v"] is None and p["token"] is None and p["command"] is None and p["poses"] is None
    assert p["dt_wp"] == 0.5


@pytest.mark.parametrize("kw,msg", [
    (dict(waypoints=np.zeros((3, 7))), "waypoints must be"),
    (dict(waypoints=np.zeros((3, 1, 2))), "waypoints must be"),
    (dict(waypoints=np.zeros((3, 7, 3))), "waypoints must be"),
    (dict(v=[5.0, 5.0]), "v must be"),
    (dict(v=[5.0, -1.0, 5.0]), "v must be finite and >= 0"),
    (dict(v=[5.0, np.nan, 5.0]), "v must be finite and >= 0"),
    (dict(token=["a"]), "token must be"),
    (dict(command=[0, 1]), "command must be"),
    (dict(command=[0.0, 1.0, 2.0]), "command must be integers"),
    (dict(command=[0, 1, 5]), "command values must be in"),
    (dict(dt_wp=0.0), "dt_wp must be"),
    (dict(dt_wp=[0.5, 0.5]), "dt_wp must be"),
    (dict(poses=np.zeros((3, 6, 2))), "poses must be"),
    (dict(poses=np.zeros((3, 6, 3))), "poses\\[:, :, :2\\] must equal"),
])
def test_invalid_inputs_are_rejected(kw, msg):
    args = dict(waypoints=_wps())
    args.update(kw)
    with pytest.raises(ValueError, match=msg):
        validate_plan_arrays(**args)


def test_non_finite_waypoints_are_rejected():
    w = _wps()
    w[1, 3, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite values in frames \\[1\\]"):
        validate_plan_arrays(w)


def test_origin_is_required_unless_disabled():
    w = _wps() + 1.0
    with pytest.raises(ValueError, match="must be the origin"):
        validate_plan_arrays(w)
    validate_plan_arrays(w, require_origin=False)


def test_missing_waypoints_key(tmp_path):
    path = str(tmp_path / "plan.npz")
    np.savez(path, v=np.zeros(3))
    with pytest.raises(ValueError, match="no 'waypoints'"):
        load_plan_npz(path)


@pytest.mark.parametrize("script", ["src/control/run_cosim.py"])
def test_run_cosim_rejects_invalid_plan(tmp_path, script):
    path = str(tmp_path / "bad.npz")
    w = _wps()
    w[0, 2, 1] = np.inf
    np.savez(path, waypoints=w)
    r = subprocess.run([sys.executable, os.path.join(REPO, script), "--controller", "lqr", "--plan", path,
                        "--out", str(tmp_path / "out.csv")], capture_output=True, text=True, cwd=REPO)
    assert r.returncode != 0 and "non-finite" in r.stderr


def test_rollout_rejects_plan_without_origin(tmp_path):
    path = str(tmp_path / "bad.npz")
    np.savez(path, waypoints=_wps() + 1.0)
    r = subprocess.run([sys.executable, os.path.join(REPO, "src", "tools_cosim", "rollout_tracking.py"), "--plan", path,
                        "--out", str(tmp_path / "o.npz")], capture_output=True, text=True, cwd=REPO)
    assert r.returncode != 0 and "must be the origin" in r.stderr


def test_navsim_writer_output_validates(tmp_path):
    sys.path.insert(0, os.path.join(REPO, "src", "tools_cosim"))
    from navsim_plan_io import load_plan_poses, poses_to_plan_npz
    poses = np.zeros((2, 8, 3))
    poses[:, :, 0] = np.arange(1, 9)
    path = str(tmp_path / "sv2.npz")
    poses_to_plan_npz(path, ["t0", "t1"], poses, [2.0, 2.0])
    p = load_plan_npz(path)
    assert p["waypoints"].shape == (2, 9, 2) and p["dt_wp"] == 0.5 and p["command"].tolist() == [-1, -1]
    assert set(load_plan_poses(path)) == {"t0", "t1"}
