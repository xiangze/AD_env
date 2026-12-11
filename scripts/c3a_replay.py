#!/usr/bin/env python
"""
c3a_replay.py — open-loop replay of recorded closed-loop frames through tracker settings (C3a)
=============================================================================================

Each meta frame of a finished Bench2Drive run holds the plan the agent got (6 waypoints, B2D
frame), the ego speed, the route target point and the PID's steering on that plan. This feeds the
frames through TrajectoryTracker with candidate settings and compares the tracker's steering with
the PID's, frame by frame (no simulator; one fresh tick per frame, no steering-rate limit).

It is a proxy: the PID drives the routes better than the trackers (C3, C4), so a setting whose
steering stays close to the PID's on the PID's own frames, and that does not saturate against the
PID on the frames where the trackers went wrong, is a candidate for a closed-loop run. It cannot
show what the planner would have done next.

Runs in the b2dzoo(-acados) container (needs lqr_tracker, acados for "acados", pid_controller):
    docker exec b2d-zoo env PYTHONPATH=/workspace/ad_closedloop/team_code:/workspace/zoo/b2dzoo/team_code:/workspace/ad_control:/workspace/ad_control/e2e_mpc_bridge/mpc:/workspace/ad_control/e2e_mpc_bridge \
        python /workspace/ad_closedloop/../scripts/c3a_replay.py --frames /workspace/eval/<run> ... --grid lqr
"""
from __future__ import annotations

import argparse
import glob
import itertools
import json
import os
import sys
from typing import Dict, List

import numpy as np


def load_frames(runs: List[str], min_speed: float = 1.0) -> List[dict]:
    out = []
    for run in runs:
        for f in sorted(glob.glob(os.path.join(run, "save", "*", "meta", "*.json"))):
            m = json.load(open(f))
            if m.get("speed", 0.0) < min_speed or "plan" not in m or "target" not in m:
                continue
            pid = m.get("steer_pid", m["steer"] if m.get("controller") == "pid" else None)
            if pid is None:
                continue
            out.append({"run": os.path.basename(run.rstrip("/")), "plan": np.asarray(m["plan"], float),
                        "speed": float(m["speed"]), "target": np.asarray(m["target"], float),
                        "steer_pid": float(pid), "steer_rec": float(m["steer"])})
    return out


def replay(frames: List[dict], controller: str, **kw) -> Dict[str, float]:
    import trajectory_tracker as tt
    tr = tt.TrajectoryTracker(controller=controller, steer_rate_max=0, **kw)
    st, pid = [], []
    for fr in frames:
        tr._prev_steer = fr["steer_rec"]               # the steering the car had (acados state)
        steer, *_ , meta = tr.control_pid(fr["plan"], np.float64(fr["speed"]), fr["target"])
        st.append(steer)
        pid.append(fr["steer_pid"])
    s, p = np.array(st), np.array(pid)
    big = np.abs(p) > 0.05
    return {"n": int(len(s)), "mae": round(float(np.mean(np.abs(s - p))), 3),
            "sign_agree": round(float(np.mean(np.sign(s[big]) == np.sign(p[big]))), 3) if big.any() else None,
            "sat": round(float(np.mean(np.abs(s) >= 0.95)), 3),
            "sat_against": round(float(np.mean((np.abs(s) >= 0.95) & (np.sign(s) != np.sign(p)) & big)), 3),
            "abs_steer": round(float(np.mean(np.abs(s))), 3), "abs_pid": round(float(np.mean(np.abs(p))), 3)}


GRIDS = {
    # LQR: Q diag [X, Y, psi, v], R diag [a, delta]; default Q 10,10,1,1  R 0.1,0.1
    "lqr": [dict(lqr_q=q, lqr_r=r) for q, r in itertools.product(
        [None, (10, 10, 0.1, 1), (1, 1, 1, 1), (1, 1, 0.1, 1), (0.1, 0.1, 0.1, 1)],
        [None, (0.1, 1.0), (0.1, 10.0), (0.1, 100.0)])],
    # acados: W diag [X, Y, psi, v, a, delta]; default 10,10,5,2,0.1,0.5
    "acados": [dict(mpc_w=w) for w in [
        None, (10, 10, 5, 2, 0.1, 5), (10, 10, 5, 2, 0.1, 50), (10, 10, 0.5, 2, 0.1, 0.5),
        (1, 1, 1, 2, 0.1, 5), (1, 1, 0.5, 2, 0.1, 50), (0.1, 0.1, 0.5, 2, 0.1, 50), (1, 1, 5, 2, 0.1, 50)]],
}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--good", nargs="+", required=True, help="pid runs: frames where the PID drove well")
    ap.add_argument("--bad", nargs="+", default=[], help="tracker runs: frames where the trackers went wrong")
    ap.add_argument("--controller", choices=["lqr", "acados"], required=True)
    ap.add_argument("--gate", action="store_true", help="also with the route-target gate on")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    good, bad = load_frames(a.good), load_frames(a.bad)
    print(f"frames: good {len(good)}  bad {len(bad)}", file=sys.stderr)
    rows = []
    for cfg in GRIDS[a.controller]:
        for gate in ([False, True] if a.gate else [False]):
            kw = {k: v for k, v in cfg.items() if v is not None}
            row = {"controller": a.controller, "cfg": {k: v for k, v in cfg.items()}, "gate": gate,
                   "good": replay(good, a.controller, target_gate=gate, **kw),
                   "bad": replay(bad, a.controller, target_gate=gate, **kw) if bad else None}
            rows.append(row)
            print(json.dumps(row), flush=True)
    if a.json:
        json.dump(rows, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
