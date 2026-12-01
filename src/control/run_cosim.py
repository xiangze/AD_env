#!/usr/bin/env python3
"""
run_cosim.py — E2E プランナ軌道 → 追従制御器(acados MPC または LQR)の協調実行(replay)

E2E(UniAD/VAD)が各フレームで書き出した将来 ego 軌道を読み、追従制御器に通して
制御量 [a, delta] の時系列を出力する。制御器は --controller で切替:
    acados : 拘束付き追従 NMPC(C コード生成が必要。高機能)
    lqr    : 線形化 + 離散 Riccati の時変 LQR(numpy/scipy のみ。即実行)

入力(例):
    --plan <path.npz>  key 'waypoints' = (T_frames, M, 2) ego 座標系, 任意で 'v'
    --plan <path.json> [{"waypoints": [[x,y],...], "v": <float>}, ...]

出力:
    --out <path.csv>   frame, a[m/s^2], delta[rad], solver_status, controller

各フレームは独立に解く: 状態は毎フレーム [X, Y, psi, v] = [0, 0, 0, v_frame] から始め、
最初の入力 [a, delta] だけを記録する(フレーム間で状態を持ち越さない)。
v_frame は plan の 'v'、無ければ計画の最初の区間の速さ。

使い方:
    python run_cosim.py --controller lqr   --plan /data/plans/uniad_plan.npz --out /out/trace.csv
    python run_cosim.py --controller acados --plan /data/plans/uniad_plan.npz --out /out/trace.csv
"""
import argparse, csv, json, sys
import numpy as np

import os as _os
import sys as _sys

# adenv は、リポジトリでは src/adenv(このファイルの親の親の下)、acados コンテナでは
# /workspace/mpc/adenv(このファイルと同じディレクトリの下)にある
for _d in (_os.path.dirname(_os.path.abspath(__file__)),
           _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))):
    if _os.path.isdir(_os.path.join(_d, "adenv")) and _d not in _sys.path:
        _sys.path.insert(0, _d)

from adenv.plan_npz import load_plan_npz  # noqa: E402


def load_backend(controller):
    """制御器に応じて必要なモジュールだけ遅延 import する。
    lqr のときは acados を一切読み込まないので、acados ビルド無しで動く。"""
    if controller == "acados":
        from uniad_vad_acados_mpc import build_solver, plan_to_reference, step
        return build_solver, plan_to_reference, step
    elif controller == "lqr":
        from lqr_tracker import build_tracker, plan_to_reference, step
        return build_tracker, plan_to_reference, step
    raise ValueError(f"unknown controller: {controller}")


def load_plan(path):
    """[(waypoints (M+1,2), v or None), ...] と計画点の間隔 dt_wp を返す(npz に無ければ 0.5、JSON は None)。
    npz は docs/plan_npz_spec.md に従って検証する(合わなければ ValueError)。"""
    if path.endswith(".npz"):
        p = load_plan_npz(path)
        wp, v0 = p["waypoints"], p["v"]
        return [(wp[i], None if v0 is None else float(v0[i])) for i in range(len(wp))], p["dt_wp"]
    with open(path) as f:
        frames = json.load(f)
    return [(np.asarray(fr["waypoints"], float), fr.get("v")) for fr in frames], None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--controller", choices=["acados", "lqr"], default="lqr")
    p.add_argument("--plan", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--N", type=int, default=20)
    p.add_argument("--Tf", type=float, default=3.0)
    p.add_argument("--wheelbase", type=float, default=2.9)
    p.add_argument("--dt-wp", type=float, default=None,
                   help="計画点の間隔 [s]。省略時は plan.npz の dt_wp、それも無ければ 0.5(UniAD/VAD/B2D/NAVSIM)")
    args = p.parse_args()

    build, plan_to_reference, step = load_backend(args.controller)
    # acados の build_solver(N,Tf) と LQR の build_tracker(N,Tf,L) で引数が違うため分岐
    if args.controller == "acados":
        ctrl = build(args.N, args.Tf)
    else:
        ctrl = build(args.N, args.Tf, args.wheelbase)

    frames, dt_file = load_plan(args.plan)
    if args.dt_wp is None:
        args.dt_wp = dt_file if dt_file is not None else 0.5
    rows = []
    for i, (wp, v_meas) in enumerate(frames):
        # 計画は各フレームの ego 座標系(現在位置が原点、向き 0)で書かれているので、
        # 状態も毎フレーム [0, 0, 0, v] から始める。以前は前フレームの状態を dt=Tf/N だけ進めて
        # 持ち越していたため、2 フレーム目以降は状態と参照の座標がずれ、入力が飽和しやすかった。
        if v_meas is None:
            v_cur = float(plan_to_reference(wp, args.N, args.Tf, v_current=0.0, dt_wp=args.dt_wp)[1, 3])
        else:
            v_cur = float(v_meas)
        ref = plan_to_reference(wp, args.N, args.Tf, v_current=v_cur, dt_wp=args.dt_wp)
        x = np.array([0.0, 0.0, 0.0, v_cur])   # [X, Y, psi, v]
        u0, status = step(ctrl, x, ref, args.N)
        a, delta = float(u0[0]), float(u0[1])
        rows.append([i, a, delta, int(status), args.controller])
        if status != 0:
            print(f"[warn] frame {i}: {args.controller} status {status}", file=sys.stderr)

    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "a_mps2", "delta_rad", "solver_status", "controller"])
        w.writerows(rows)
    ok = sum(1 for r in rows if r[3] == 0)
    print(f"done [{args.controller}]: {len(rows)} frames, {ok} solved OK -> {args.out}")


if __name__ == "__main__":
    main()
