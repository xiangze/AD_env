#!/usr/bin/env python3
"""
extract_plan.py — UniAD / VAD / SparseDrive の評価結果 pkl から将来 ego 軌道を取り出し、run_cosim.py 用の npz にする

UniAD・VAD の上流コードは変更しない。どちらも tools/test.py の `--out <pkl>` で全サンプルの
推論結果を保存できるので、その pkl を読む(以前 Makefile.acados が想定していた DUMP_PLAN フックの代わり)。

  UniAD : {'bbox_results': [ {'planning_traj': (1,6,2) 累積位置, 'token', 'command', ...}, ... ]}
  VAD   : [ {'pts_bbox': {'ego_fut_preds': (3,6,2) 1 ステップ毎の変位, 'ego_fut_cmd': one-hot(3)}}, ... ]
          → ego_fut_cmd の指す 1 本を選んで cumsum(VAD の planner 評価と同じ処理)
  SparseDrive : [ {'img_bbox': {'final_planning': (6,2) 累積位置, ...}}, ... ]
          → decoder がコマンドと planning_score で選んだ 1 本(planning_eval.py と同じ値)

出力 npz(run_cosim.py の load_plan と互換):
  waypoints : (T, M+1, 2) float  [前方 x, 左 y] [m]。先頭に現在位置 (0,0) を足すので
              run_cosim.py --Tf 3.0 のとき 0.5 s 間隔に正しく対応する(--no-origin で無効化)
  v         : (T,) float  最初の区間から推定した現在速度 [m/s]
  token     : (T,) str    nuScenes sample token(UniAD のみ。無ければ空文字)
  command   : (T,) int    走行コマンド(0:右 1:左 2:直進。取れなければ -1)
  dt_wp     : float       計画点の間隔 [s](--dt)
  仕様と検証: docs/plan_npz_spec.md / adenv.plan_npz

座標系: nuScenes の UniAD/VAD/SparseDrive は LiDAR 座標系 [x 右, y 前] で軌道を出すので、既定 --frame lidar で
[前, 左] = [y, -x] に変換する。すでに [前, 左] の場合は --frame ego。

  python tools_cosim/extract_plan.py --in work_dirs/uniad_results.pkl --out work_dirs/uniad_plan.npz
"""
import argparse
import io
import os
import pickle
import sys

import numpy as np

# adenv/ はリポジトリのルート(コンテナでは tools_cosim の親ディレクトリにマウント)にある
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
from adenv.plan_npz import save_plan_npz  # noqa: E402


def _load_pickle(path):
    """mmcv.dump(pickle) の結果を読む。CUDA テンソルが入っていても CPU に載せる。"""
    try:
        import torch
        import torch.storage as ts
        if hasattr(ts, "_load_from_bytes"):
            ts._load_from_bytes = lambda b: torch.load(io.BytesIO(b), map_location="cpu")
    except ImportError:
        torch = None
    with open(path, "rb") as f:
        return pickle.load(f)


def _np(x):
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=np.float64)


def _command_index(cmd):
    if cmd is None:
        return -1
    c = _np(cmd).reshape(-1)
    if c.size == 1:
        return int(c[0])
    return int(np.argmax(c[-3:])) if c.size >= 3 else -1


def frames_from_results(res):
    """(traj (M,2) 累積位置, token, command) のリストを返す。"""
    out = []
    if isinstance(res, dict) and "bbox_results" in res:          # UniAD
        items = res["bbox_results"]
        for r in items:
            if "planning_traj" not in r:
                raise KeyError("UniAD 結果に planning_traj がありません(planning head 付きの config で評価したか確認)")
            traj = _np(r["planning_traj"]).reshape(-1, _np(r["planning_traj"]).shape[-1])[:, :2]
            out.append((traj, str(r.get("token", "")), _command_index(r.get("command"))))
        return out, "uniad"
    if isinstance(res, list) and res and isinstance(res[0], dict) and "pts_bbox" in res[0]:   # VAD
        for r in res:
            pb = r["pts_bbox"]
            if "ego_fut_preds" not in pb:
                raise KeyError("VAD 結果に ego_fut_preds がありません")
            preds = _np(pb["ego_fut_preds"])                      # (3, 6, 2) 変位
            k = _command_index(pb.get("ego_fut_cmd"))
            sel = preds[k if 0 <= k < len(preds) else 0]
            out.append((np.cumsum(sel, axis=0), str(r.get("token", pb.get("token", ""))), k))
        return out, "vad"
    if isinstance(res, list) and res and isinstance(res[0], dict) and "img_bbox" in res[0]:   # SparseDrive
        for r in res:
            ib = r["img_bbox"]
            if "final_planning" not in ib:
                raise KeyError("SparseDrive 結果に final_planning がありません(stage2 の config で評価したか確認)")
            fp = _np(ib["final_planning"])
            out.append((fp.reshape(-1, fp.shape[-1])[:, :2], str(r.get("token", ib.get("token", ""))),
                        _command_index(ib.get("ego_fut_cmd", ib.get("gt_ego_fut_cmd")))))
        return out, "sparsedrive"
    raise ValueError("UniAD / VAD / SparseDrive のどの結果形式でもありません")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", required=True, help="tools/test.py --out で保存した pkl")
    ap.add_argument("--out", required=True, help="出力 npz")
    ap.add_argument("--frame", choices=["lidar", "ego"], default="lidar",
                    help="入力軌道の座標系: lidar=[x 右, y 前](既定), ego=[x 前, y 左]")
    ap.add_argument("--dt", type=float, default=0.5, help="軌道点の時間間隔 [s](UniAD/VAD は 0.5)")
    ap.add_argument("--no-origin", action="store_true", help="先頭に現在位置 (0,0) を足さない")
    a = ap.parse_args(argv)

    frames, kind = frames_from_results(_load_pickle(a.inp))
    if not frames:
        sys.exit("結果が空です")
    wps, vs, toks, cmds = [], [], [], []
    for traj, tok, cmd in frames:
        xy = np.stack([traj[:, 1], -traj[:, 0]], axis=1) if a.frame == "lidar" else traj.copy()
        vs.append(float(np.linalg.norm(xy[0]) / a.dt))
        if not a.no_origin:
            xy = np.vstack([np.zeros((1, 2)), xy])
        wps.append(xy)
        toks.append(tok)
        cmds.append(cmd)
    lens = {len(w) for w in wps}
    if len(lens) != 1:
        sys.exit(f"軌道長がそろっていません: {sorted(lens)}")
    # docs/plan_npz_spec.md に従って検証してから保存する
    save_plan_npz(a.out, waypoints=np.stack(wps), v=np.asarray(vs), token=np.asarray(toks),
                  command=np.asarray(cmds, dtype=np.int64), dt_wp=a.dt, require_origin=not a.no_origin)
    print(f"[extract_plan] {kind}: {len(wps)} frames, {wps[0].shape[0]} points/frame -> {a.out}")


if __name__ == "__main__":
    main()
