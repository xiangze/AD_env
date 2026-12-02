"""plan.npz の検証・読み書き(仕様: docs/plan_npz_spec.md)。

書く側は save_plan_npz、読む側は load_plan_npz を使う。仕様に合わないものは ValueError。
ホストと各コンテナで動く(Python 3.8 / numpy 1.x 互換、numpy だけに依存)。
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

DEFAULT_DT_WP = 0.5
ORIGIN_TOL = 1e-6
COMMANDS = (-1, 0, 1, 2)   # -1: 不明, 0: 右, 1: 左, 2: 直進
KEYS = ("waypoints", "v", "token", "command", "dt_wp", "poses")


def _err(msg: str):
    raise ValueError("plan.npz: " + msg)


def validate_plan_arrays(waypoints, v=None, token=None, command=None, dt_wp=None, poses=None,
                         require_origin: bool = True) -> Dict[str, Any]:
    """配列を検証し、型をそろえた dict(KEYS。無いものは None、dt_wp は既定 0.5)を返す。"""
    wps = np.asarray(waypoints, dtype=np.float64)
    if wps.ndim != 3 or wps.shape[2] != 2 or wps.shape[0] < 1 or wps.shape[1] < 2:
        _err("waypoints must be (T, M+1, 2) with T >= 1, M >= 1, got %s" % (wps.shape,))
    if not np.all(np.isfinite(wps)):
        bad = np.unique(np.nonzero(~np.isfinite(wps))[0])
        _err("waypoints contain non-finite values in frames %s" % (bad[:10].tolist(),))
    if require_origin:
        off = np.abs(wps[:, 0, :]).max(axis=1)
        if np.any(off > ORIGIN_TOL):
            bad = np.nonzero(off > ORIGIN_TOL)[0]
            _err("waypoints[:, 0] must be the origin (0, 0) = 現在位置 (0,0); frames %s are not "
                 "(extract_plan.py は --no-origin なしで実行する)" % (bad[:10].tolist(),))
    T, M1 = wps.shape[0], wps.shape[1]
    out = {"waypoints": wps, "v": None, "token": None, "command": None,
           "dt_wp": DEFAULT_DT_WP, "poses": None}

    if v is not None:
        vv = np.asarray(v, dtype=np.float64)
        if vv.shape != (T,):
            _err("v must be (T,) = (%d,), got %s" % (T, vv.shape))
        if not np.all(np.isfinite(vv)) or np.any(vv < 0):
            _err("v must be finite and >= 0")
        out["v"] = vv
    if token is not None:
        tk = np.asarray(token)
        if tk.shape != (T,):
            _err("token must be (T,) = (%d,), got %s" % (T, tk.shape))
        out["token"] = tk.astype(str)
    if command is not None:
        cm = np.asarray(command)
        if cm.shape != (T,):
            _err("command must be (T,) = (%d,), got %s" % (T, cm.shape))
        if not np.issubdtype(cm.dtype, np.integer):
            _err("command must be integers, got dtype %s" % (cm.dtype,))
        if not np.all(np.isin(cm, COMMANDS)):
            _err("command values must be in %s" % (COMMANDS,))
        out["command"] = cm.astype(np.int64)
    if dt_wp is not None:
        dt = np.asarray(dt_wp, dtype=np.float64)
        if dt.shape != () or not np.isfinite(dt) or dt <= 0:
            _err("dt_wp must be a finite scalar > 0, got %r" % (dt_wp,))
        out["dt_wp"] = float(dt)
    if poses is not None:
        ps = np.asarray(poses, dtype=np.float64)
        if ps.shape != (T, M1 - 1, 3):
            _err("poses must be (T, M, 3) = (%d, %d, 3), got %s" % (T, M1 - 1, ps.shape))
        if not np.all(np.isfinite(ps)):
            _err("poses contain non-finite values")
        if not np.allclose(ps[:, :, :2], wps[:, 1:, :], atol=ORIGIN_TOL, rtol=0.0):
            _err("poses[:, :, :2] must equal waypoints[:, 1:]")
        out["poses"] = ps
    return out


def load_plan_npz(path, require_origin: bool = True) -> Dict[str, Any]:
    """plan.npz を読んで検証する。返り値は validate_plan_arrays と同じ dict。"""
    with np.load(path, allow_pickle=True) as d:
        if "waypoints" not in d.files:
            _err("%s has no 'waypoints' (keys: %s)" % (path, d.files))
        kw = {k: (d[k] if k in d.files else None) for k in KEYS}
    return validate_plan_arrays(require_origin=require_origin, **kw)


def save_plan_npz(path, waypoints, v=None, token=None, command=None, dt_wp: Optional[float] = None,
                  poses=None, require_origin: bool = True, **extra) -> Dict[str, Any]:
    """検証してから保存する。extra は仕様外の追加キー(読む側は無視する)。
    仕様のキーはすべて名前付き引数なので、extra に紛れ込むことはない。"""
    p = validate_plan_arrays(waypoints, v, token, command, dt_wp, poses, require_origin=require_origin)
    arrays = {k: val for k, val in p.items() if val is not None and k != "dt_wp"}
    if dt_wp is not None:
        arrays["dt_wp"] = np.float64(p["dt_wp"])
    np.savez(path, **arrays, **extra)
    return p
