"""navsim_plan_io.py — NAVSIM の Trajectory と協調シミュレーション用 npz の相互変換(numpy のみ)

navsim_cosim.py(sparsedrivev2 コンテナ内)から使う。navsim に依存しないのでホストでもテストできる。

NAVSIM の Trajectory.poses は自車(後軸中心)ローカル座標の (num_poses, 3) [x 前, y 左, heading]、
既定は 0.5 s 間隔 × 8 点(4 秒)。run_cosim.py / rollout_tracking.py の waypoints は同じ [前, 左] で、
先頭に現在位置 (0,0) を足した (num_poses+1, 2)。
"""
import os
import sys

import numpy as np

# adenv/ はリポジトリのルート(コンテナでは tools_cosim の親ディレクトリにマウント)にある
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
from adenv.plan_npz import load_plan_npz, save_plan_npz  # noqa: E402


def poses_to_plan_npz(path, tokens, poses, speeds, dt=0.5, extra=None):
    """tokens (T,), poses (T, K, 3), speeds (T,) → plan npz(extract_plan.py と同じキー + poses)"""
    poses = np.asarray(poses, dtype=np.float64)
    if poses.ndim != 3 or poses.shape[-1] != 3:
        raise ValueError(f"poses must be (T, K, 3), got {poses.shape}")
    T = len(poses)
    wps = np.concatenate([np.zeros((T, 1, 2)), poses[:, :, :2]], axis=1)
    # docs/plan_npz_spec.md に従って検証してから保存する
    save_plan_npz(path, waypoints=wps, v=np.asarray(speeds, dtype=np.float64), token=np.asarray(tokens),
                  command=np.full(T, -1, dtype=np.int64), dt_wp=dt, poses=poses, **(extra or {}))
    return wps


def load_tracked(path):
    """rollout_tracking.py の出力から {token: (K,3) poses} を作る。"""
    d = np.load(path, allow_pickle=True)
    return {str(t): np.asarray(p, dtype=np.float32) for t, p in zip(d["token"], d["poses_tracked"])}


def load_plan_poses(path):
    """plan npz から {token: (K,3) poses}(NAVSIM 由来なら元の heading を含む)。"""
    d = load_plan_npz(path)   # docs/plan_npz_spec.md に従って検証
    if d["token"] is None:
        raise ValueError("plan.npz: %s has no 'token' (needed to match NAVSIM scenes)" % (path,))
    if d["poses"] is not None:
        P = d["poses"]
    else:   # heading が無ければ軌道の向きから作る
        xy = d["waypoints"][:, 1:, :]
        prev = d["waypoints"][:, :-1, :]
        dd = xy - prev
        P = np.concatenate([xy, np.arctan2(dd[..., 1], dd[..., 0])[..., None]], axis=-1)
    return {str(t): np.asarray(p, dtype=np.float32) for t, p in zip(d["token"], P)}


def summarize_scores(plan_scores, tracked_scores, key="score"):
    """{token: row dict} ×2 → 共通トークンでの平均と差分。"""
    common = sorted(set(plan_scores) & set(tracked_scores))
    a = np.array([plan_scores[t][key] for t in common], dtype=np.float64)
    b = np.array([tracked_scores[t][key] for t in common], dtype=np.float64)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    return {
        "n_tokens": int(ok.sum()),
        f"plan_{key}": float(a.mean()) if len(a) else float("nan"),
        f"tracked_{key}": float(b.mean()) if len(b) else float("nan"),
        f"delta_{key}": float((b - a).mean()) if len(a) else float("nan"),
        "n_worse": int((b < a - 1e-9).sum()),
        "n_better": int((b > a + 1e-9).sum()),
    }
