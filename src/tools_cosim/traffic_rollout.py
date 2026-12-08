"""traffic_rollout.py — offline test of the stop-line constraint (C4): rollout with / without it.

    # in the acados container (numpy + the trackers), after nusc_stop_areas.py:
    python tools_cosim/traffic_rollout.py --plan /data/plans/vad_plan_rec.npz \
        --areas /data/plans/stop_areas.npz --controller lqr --out /out/vad_traffic_lqr.json

For every frame whose plan enters an active stop area (stop sign or traffic light — nuScenes has no
light colours, so every light is treated as red), the plan is driven by the tracker twice
(rollout_tracking.rollout_one): as planned, and re-timed by adenv.traffic so it stops `margin`
before the area. Reported per run:
  violation   the driven path enters the stop area within the plan horizon (3 s)
  stop error  arc length of the final driven position minus the stop point s_stop [m]
              (> 0: past the stop point, < 0: short of it). Only meaningful with the constraint.
  feasible    v0^2 / (2 * a_max) <= s_stop, a_max = the trackers' braking bound (4 m/s^2): whether
              any controller could stop in time. Counts are reported for all frames and for the
              feasible ones (a light that turns red too close is passed, like Autoware's
              behavior_velocity traffic-light module does; that decision is not made here).

This is a geometry test of the constraint and the tracker, not of driving behaviour: the logged
vehicle drove through green lights that are counted here as red. Python 3.8, numpy only.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import rollout_tracking as rt  # noqa: E402  (also puts adenv / the trackers on sys.path)
from adenv.traffic import StopArea, apply_constraints, arc_length, first_stop  # noqa: E402

ACTIVE_KINDS = ("STOP_SIGN", "TRAFFIC_LIGHT")


def load_areas(path, n_frames):
    z = np.load(path)
    off, verts, frames, kinds = z["area_offsets"], z["vertices"], z["area_frame"], z["area_kind"]
    per = [[] for _ in range(n_frames)]
    for k in range(len(frames)):
        per[int(frames[k])].append(StopArea(verts[off[k]:off[k + 1]], str(kinds[k]),
                                            active=str(kinds[k]) in ACTIVE_KINDS))
    return per, [str(t) for t in z["token"]]


def driven_path(tracked_xy):
    return np.vstack([[0.0, 0.0], np.asarray(tracked_xy)[:, :2]])


def evaluate(plans, v0s, areas_per_frame, ctrl, step_fn, *, dt, margin, a_brake, N, Tf, L, dt_ctrl=0.1):
    rows = []
    for i, (pts, areas) in enumerate(zip(plans, areas_per_frame)):
        s_stop, area = first_stop(pts, areas, margin)
        if s_stop is None:
            continue
        con, info = apply_constraints(pts, dt, areas, margin=margin, a_brake=a_brake)
        v0 = float(v0s[i])
        row = {"frame": i, "kind": area.kind, "s_stop": float(s_stop), "v0": v0,
               "feasible": bool(v0 * v0 / (2.0 * -rt.A_BOUNDS[0]) <= s_stop)}
        for name, plan in (("raw", pts), ("constrained", con)):
            tr = rt.rollout_one(plan, v0s[i], ctrl, step_fn, dt_wp=dt, dt_ctrl=dt_ctrl, N=N, Tf=Tf, L=L)[0]
            path = driven_path(tr)
            row[f"{name}_violation"] = first_stop(path, [area], margin=0.0)[0] is not None
            row[f"{name}_stop_error"] = float(arc_length(path)[-1] - s_stop)
            row[f"{name}_plan_violation"] = first_stop(plan, [area], margin=0.0)[0] is not None
        rows.append(row)
    return rows


def summarize(rows):
    n = len(rows)
    out = {"n_frames_with_stop": n, "kinds": {k: sum(r["kind"] == k for r in rows) for k in ACTIVE_KINDS}}
    out["n_feasible"] = int(sum(r["feasible"] for r in rows))
    for name in ("raw", "constrained"):
        err = np.asarray([r[f"{name}_stop_error"] for r in rows]) if n else np.zeros(0)
        fe = np.asarray([r[f"{name}_stop_error"] for r in rows if r["feasible"]])
        out[name] = {
            "violations": int(sum(r[f"{name}_violation"] for r in rows)),
            "violations_feasible": int(sum(r[f"{name}_violation"] for r in rows if r["feasible"])),
            "stop_error_abs_mean_feasible": float(np.abs(fe).mean()) if len(fe) else None,
            "stop_error_abs_max_feasible": float(np.abs(fe).max()) if len(fe) else None,
            "plan_violations": int(sum(r[f"{name}_plan_violation"] for r in rows)),
            "stop_error_mean": float(err.mean()) if n else None,
            "stop_error_abs_mean": float(np.abs(err).mean()) if n else None,
            "stop_error_max": float(err.max()) if n else None,
        }
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--plan", required=True, help="VAD plan.npz (frames in the same order as --areas)")
    ap.add_argument("--areas", required=True, help="nusc_stop_areas.py output")
    ap.add_argument("--controller", choices=["lqr", "acados"], default="lqr")
    ap.add_argument("--out", required=True)
    ap.add_argument("--margin", type=float, default=1.0, help="[m] stop this far before the area")
    ap.add_argument("--a-brake", type=float, default=3.0, help="[m/s^2] braking used to re-time the plan")
    ap.add_argument("--N", type=int, default=20)
    ap.add_argument("--Tf", type=float, default=2.0)
    ap.add_argument("--wheelbase", type=float, default=2.9)
    a = ap.parse_args(argv)

    p = rt.load_plan_npz(a.plan)
    wps, dt = p["waypoints"], p["dt_wp"]
    areas, tokens = load_areas(a.areas, len(wps))
    if len(tokens) != len(wps):
        sys.exit(f"{a.areas} has {len(tokens)} frames, {a.plan} has {len(wps)}")
    v0s = p["v"] if p["v"] is not None else np.linalg.norm(wps[:, 1], axis=1) / dt
    ctrl, step_fn = rt.make_controller(a.controller, a.N, a.Tf, a.wheelbase)
    rows = evaluate(wps, v0s, areas, ctrl, step_fn, dt=dt, margin=a.margin, a_brake=a.a_brake,
                    N=a.N, Tf=a.Tf, L=a.wheelbase)
    res = {"controller": a.controller, "margin": a.margin, "a_brake": a.a_brake, "n_frames": len(wps),
           "summary": summarize(rows), "rows": rows}
    with open(a.out + ".tmp", "w") as f:
        json.dump(res, f, indent=1)
    os.replace(a.out + ".tmp", a.out)
    print(json.dumps({"controller": a.controller, **res["summary"]}, indent=1))


if __name__ == "__main__":
    main()
