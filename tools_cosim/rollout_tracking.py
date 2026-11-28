#!/usr/bin/env python3
"""
rollout_tracking.py — 計画軌道を追従器で「実際に走らせた」軌道を作る(フレームごとの短い閉ループ)

run_cosim.py は各フレームの最初の制御入力 [a, δ] だけを記録する(replay)。こちらは各フレームについて
計画の全区間(既定 4 秒)を、追従器(LQR または acados NMPC)を制御周期 dt_ctrl ごとに解き直しながら
運動学自転車モデルで走らせ、走った軌跡を計画と同じ時刻で取り出す。

  入力  --plan  extract_plan.py / navsim_cosim.py export の npz
                waypoints (T, M+1, 2) [前 x, 左 y] [m]、先頭が現在位置 (0,0)、間隔 --dt-wp
                v (T,) 現在速度 [m/s](任意)、token (T,)(任意)
  出力  --out   npz: token, poses_tracked (T, M, 3) [x, y, heading]、poses_plan (T, M, 3)、
                     err_max / err_mean / err_final (T,) [m]、sat_delta / sat_accel (T,) [割合]、fails (T,)
        --csv   トークンごとの要約

NAVSIM(SparseDriveV2)では poses_tracked をそのまま Trajectory として PDM スコアにかけ直せる
(navsim_cosim.py score)。nuScenes 系の plan に使えば、計画の追従誤差と入力飽和の統計になる。

  python tools_cosim/rollout_tracking.py --plan /data/plans/sv2_plan.npz --controller lqr \\
      --out /out/sv2_tracked_lqr.npz --csv /out/sv2_tracked_lqr.csv --wheelbase 3.089
"""
import argparse
import csv
import os
import sys

import numpy as np

# acados / LQR のモジュール(uniad_vad_acados_mpc.py, lqr_tracker.py)の場所。
# acados コンテナでは /workspace/mpc、リポジトリ直下で動かす場合はリポジトリのルート。
for _p in (os.environ.get("MPC_DIR", "/workspace/mpc"),
           os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

A_BOUNDS = (-4.0, 2.0)      # lqr_tracker / uniad_vad_acados_mpc と同じ
DELTA_MAX = 0.6


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class PlanCurve:
    """計画点 (M+1,2) を時間の関数として補間する。終点より先は最後の区間の速度で外挿。"""

    def __init__(self, pts, dt_wp):
        self.p = np.asarray(pts, dtype=np.float64)
        self.t = np.arange(len(self.p)) * dt_wp
        self.v_last = (self.p[-1] - self.p[-2]) / dt_wp if len(self.p) > 1 else np.zeros(2)

    def pos(self, tq):
        tq = np.asarray(tq, dtype=np.float64)
        x = np.interp(tq, self.t, self.p[:, 0])
        y = np.interp(tq, self.t, self.p[:, 1])
        beyond = tq > self.t[-1]
        if beyond.any():
            dt = tq[beyond] - self.t[-1]
            x[beyond] = self.p[-1, 0] + self.v_last[0] * dt
            y[beyond] = self.p[-1, 1] + self.v_last[1] * dt
        return np.stack([x, y], axis=1)

    def heading_at(self, tq, fallback=0.0):
        h = 1e-2
        d = self.pos(np.asarray(tq) + h) - self.pos(np.maximum(np.asarray(tq) - h, 0.0))
        sp = np.hypot(d[:, 0], d[:, 1])
        psi = np.arctan2(d[:, 1], d[:, 0])
        psi[sp < 1e-4] = fallback
        return psi


def reference(curve, t0, N, Tf, psi_now):
    """時刻 t0 から Tf 先までの参照 (N+1, 4) [X, Y, psi, v]。psi は現在の向きの近くに巻き直す。"""
    tq = t0 + np.linspace(0.0, Tf, N + 1)
    P = curve.pos(tq)
    dX = np.gradient(P[:, 0], tq)
    dY = np.gradient(P[:, 1], tq)
    v = np.hypot(dX, dY)
    psi = np.arctan2(dY, dX)
    # 停止・極低速の区間は向きが定まらないので直前の値を使う
    for k in range(len(psi)):
        if v[k] < 0.05:
            psi[k] = psi[k - 1] if k > 0 else psi_now
    psi = np.unwrap(psi)
    psi += 2 * np.pi * np.round((psi_now - psi[0]) / (2 * np.pi))
    return np.stack([P[:, 0], P[:, 1], psi, v], axis=1)


def bicycle(x, u, L, dt, substeps=5):
    X, Y, psi, v = x
    a, delta = u
    h = dt / substeps
    for _ in range(substeps):
        X += v * np.cos(psi) * h
        Y += v * np.sin(psi) * h
        psi += v / L * np.tan(delta) * h
        v = max(0.0, v + a * h)
    return np.array([X, Y, psi, v])


def make_controller(name, N, Tf, L):
    if name == "lqr":
        from lqr_tracker import build_tracker, step
        return build_tracker(N, Tf, L), step
    if name == "acados":
        from uniad_vad_acados_mpc import build_solver, step
        return build_solver(N, Tf), step
    raise ValueError(name)


def rollout_one(pts, v0, ctrl, step_fn, *, dt_wp, dt_ctrl, N, Tf, L):
    curve = PlanCurve(pts, dt_wp)
    M = len(pts) - 1
    horizon = M * dt_wp
    x = np.array([0.0, 0.0, 0.0, float(v0)])
    n_steps = int(round(horizon / dt_ctrl))
    sample_every = int(round(dt_wp / dt_ctrl))
    poses, fails, sat_d, sat_a = [], 0, 0, 0
    for k in range(n_steps):
        t = k * dt_ctrl
        ref = reference(curve, t, N, Tf, x[2])
        try:
            u, status = step_fn(ctrl, x, ref, N)
            u = np.asarray(u, dtype=np.float64)
            if int(status) != 0:
                fails += 1
        except Exception:                                   # noqa: BLE001  ソルバ例外は「失敗 + 入力 0」
            u, fails = np.zeros(2), fails + 1
        u = np.array([np.clip(u[0], *A_BOUNDS), np.clip(u[1], -DELTA_MAX, DELTA_MAX)])
        sat_d += abs(u[1]) >= 0.99 * DELTA_MAX
        sat_a += u[0] <= 0.99 * A_BOUNDS[0] or u[0] >= 0.99 * A_BOUNDS[1]
        x = bicycle(x, u, L, dt_ctrl)
        if (k + 1) % sample_every == 0:
            poses.append([x[0], x[1], _wrap(x[2])])
    tracked = np.asarray(poses[:M])
    t_s = np.arange(1, M + 1) * dt_wp
    plan_xy = curve.pos(t_s)
    plan = np.column_stack([plan_xy, _wrap(curve.heading_at(t_s))])
    err = np.hypot(*(tracked[:, :2] - plan_xy).T)
    return tracked, plan, err, fails / n_steps, sat_d / n_steps, sat_a / n_steps


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--csv", default=None)
    ap.add_argument("--controller", choices=["lqr", "acados"], default="lqr")
    ap.add_argument("--dt-wp", type=float, default=0.5, help="計画点の間隔 [s]")
    ap.add_argument("--dt-ctrl", type=float, default=0.1, help="制御周期 [s]")
    ap.add_argument("--N", type=int, default=20, help="追従器の予測ステップ数")
    ap.add_argument("--Tf", type=float, default=2.0, help="追従器の予測時間 [s](計画長とは別)")
    ap.add_argument("--wheelbase", type=float, default=2.9, help="[m] nuPlan/NAVSIM の自車は 3.089")
    ap.add_argument("--limit", type=int, default=0, help="先頭から何フレームだけ処理するか(0 = 全部)")
    a = ap.parse_args(argv)

    d = np.load(a.plan, allow_pickle=True)
    wps = d["waypoints"]
    T = len(wps) if a.limit <= 0 else min(a.limit, len(wps))
    v_all = d["v"] if "v" in d else np.full(len(wps), np.nan)
    tokens = d["token"] if "token" in d else np.asarray([str(i) for i in range(len(wps))])
    if not np.allclose(wps[:, 0], 0.0, atol=1e-6):
        sys.exit("waypoints の先頭が現在位置 (0,0) ではありません(extract_plan.py を --no-origin なしで実行してください)")

    ctrl, step_fn = make_controller(a.controller, a.N, a.Tf, a.wheelbase)
    res = {k: [] for k in ("tracked", "plan", "err_max", "err_mean", "err_final", "fails", "sat_delta", "sat_accel")}
    for i in range(T):
        v0 = v_all[i] if np.isfinite(v_all[i]) else np.linalg.norm(wps[i, 1]) / a.dt_wp
        tr, pl, err, fr, sd, sa = rollout_one(wps[i], v0, ctrl, step_fn, dt_wp=a.dt_wp, dt_ctrl=a.dt_ctrl,
                                              N=a.N, Tf=a.Tf, L=a.wheelbase)
        for k, val in zip(res, (tr, pl, err.max(), err.mean(), err[-1], fr, sd, sa)):
            res[k].append(val)
        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{T}", flush=True)

    np.savez(a.out, token=tokens[:T], poses_tracked=np.stack(res["tracked"]), poses_plan=np.stack(res["plan"]),
             **{k: np.asarray(v) for k, v in res.items() if k not in ("tracked", "plan")},
             controller=a.controller, wheelbase=a.wheelbase, dt_wp=a.dt_wp)
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["token", "err_max_m", "err_mean_m", "err_final_m", "fail_rate", "sat_delta", "sat_accel"])
            for i in range(T):
                w.writerow([tokens[i]] + [f"{res[k][i]:.4f}" for k in
                                          ("err_max", "err_mean", "err_final", "fails", "sat_delta", "sat_accel")])
    em = np.asarray(res["err_max"])
    print(f"done [{a.controller}] {T} frames: err_max mean {em.mean():.3f} m / p95 {np.percentile(em, 95):.3f} m, "
          f"fail {np.mean(res['fails']):.3%}, delta sat {np.mean(res['sat_delta']):.3%} -> {a.out}")


if __name__ == "__main__":
    main()
