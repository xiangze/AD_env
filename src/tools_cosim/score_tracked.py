"""score_tracked.py — re-score UniAD / VAD open-loop planning with the trajectory a tracker drove (C2).

    # inside the uniad2 / vad container (CPU only), after record_planning_inputs.py:
    python tools_cosim/score_tracked.py uniad --inputs work_dirs/uniad_planning_inputs.npz \
        --plan /data/plans/uniad_plan.npz --tracked /data/control/uniad_tracked_lqr.npz \
        --controller lqr --out work_dirs/uniad_score_tracked_lqr.json
    # --tracked identity : the tracker is the identity map (it drives the plan exactly).
    #                      Must reproduce the normal open-loop metrics bit for bit.

Same idea as `make score-sv2-tracked` (NAVSIM): score the plan and the tracked trajectory on the
same samples with the same metric, and report both. The metric is the upstream code itself
(UniAD PlanningMetric, VAD compute_planner_metric_stp3), fed with the ground truth that
record_planning_inputs.py captured during the normal test run.

Pairing: the rollout's frames, plan.npz's frames and the recorded samples are all in dataset
order (VAD's plan.npz has no tokens). The pairing is checked, not assumed: the plan in plan.npz
(and the rollout's poses_plan), converted back to the planner's frame, must equal the prediction
the metric saw. Otherwise this stops.

Limitation (write it next to any result): this is still open loop. The tracked trajectory is
scored against the logged future; the tracking error never feeds back into the next
observation, so it shows how much the controller changes the metric, not closed-loop behaviour.

Frames: plan.npz / rollout are X forward, Y left (docs/plan_npz_spec.md); extract_plan.py wrote
[X, Y] = [y, -x] from the trajectory in the results pkl. What the metric sees differs by model:
  vad   : the pkl trajectory is what the metric saw          -> metric frame = (-Y, X)
  uniad : UniAD's PlanningMetric.update negates x IN PLACE (trajs[..., 0] = -trajs[..., 0]) on the
          same tensor test.py stores in the pkl as planning_traj, so the pkl (and plan.npz) hold the
          model output with x negated; the metric saw the original -> metric frame = (Y, X)
Both are exact (a swap and sign changes). Checked on the recorded runs (C2 in docs/baseline.md).

Python 3.8 compatible. The numpy core (conversion, pairing, aggregation) needs no torch; the
two backends import the upstream code lazily.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Callable, Dict, Optional

import numpy as np

UNIAD_TIMES = ["0.5", "1.0", "1.5", "2.0", "2.5", "3.0"]


# ---- numpy core -----------------------------------------------------------------------------

def control_to_lidar(xy):
    """X forward / Y left -> LiDAR [x right, y forward]: x = -Y, y = X (inverse of extract_plan)."""
    xy = np.asarray(xy, dtype=np.float64)
    return np.stack([-xy[..., 1], xy[..., 0]], axis=-1)


def control_to_uniad_metric(xy):
    """X forward / Y left -> the frame UniAD's metric receives: x = Y, y = X (see the module docstring)."""
    xy = np.asarray(xy, dtype=np.float64)
    return np.stack([xy[..., 1], xy[..., 0]], axis=-1)


TO_METRIC_FRAME = {"uniad": control_to_uniad_metric, "vad": control_to_lidar}


def load_tracked(tracked, plan_waypoints, pred, tol=1e-4, to_metric=control_to_lidar):
    """Return the trajectories to score (T, M, 2) in the LiDAR frame, after checking the pairing.

    tracked        : path of rollout_tracking.py's npz, or "identity"
    plan_waypoints : plan.npz waypoints (T, M+1, 2), origin first
    pred           : the predictions the metric saw, recorded (T, M, 2), LiDAR frame
    """
    pred = np.asarray(pred, dtype=np.float64)
    plan = to_metric(np.asarray(plan_waypoints)[:, 1:, :2])
    if plan.shape != pred.shape:
        raise ValueError(f"plan.npz has {plan.shape[:2]} (frames, points) but the recorded inputs "
                         f"have {pred.shape[:2]}; not the same run")
    d = float(np.max(np.abs(plan - pred))) if pred.size else 0.0
    if d > tol:
        raise ValueError(f"plan.npz does not match the recorded predictions (max |diff| {d:.3g} m): "
                         "frames out of order, a different run, or a wrong frame conversion")
    if isinstance(tracked, str) and tracked == "identity":
        return plan.copy(), {"plan_vs_recorded_max_abs": d}
    z = np.load(tracked, allow_pickle=False)
    pt, pp = np.asarray(z["poses_tracked"]), np.asarray(z["poses_plan"])
    if pt.shape[:2] != pred.shape[:2]:
        raise ValueError(f"rollout has {pt.shape[:2]} (frames, points), recorded inputs {pred.shape[:2]}")
    d2 = float(np.max(np.abs(to_metric(pp[..., :2]) - pred))) if pred.size else 0.0
    if d2 > tol:
        raise ValueError(f"rollout poses_plan does not match the recorded predictions (max |diff| {d2:.3g} m)")
    return to_metric(pt[..., :2]), {"plan_vs_recorded_max_abs": d, "rollout_plan_vs_recorded_max_abs": d2}


def score(backend: Callable[[dict, np.ndarray], Dict[str, float]], inputs: dict, tracked_lidar: np.ndarray,
          pred: np.ndarray) -> Dict[str, Dict[str, float]]:
    """Run the same metric on the recorded predictions and on the tracked trajectories."""
    plan_m = backend(inputs, pred)
    tracked_m = backend(inputs, tracked_lidar)
    return {"plan": plan_m, "tracked": tracked_m,
            "delta": {k: tracked_m[k] - plan_m[k] for k in plan_m}}


# ---- backends (upstream metric code, imported inside the containers) ---------------------------

def uniad_backend(inputs: dict, trajs: np.ndarray) -> Dict[str, float]:
    """UniAD's PlanningMetric (uniad definition: value at each time step), on CPU."""
    import torch
    from projects.mmdet3d_plugin.uniad.dense_heads.planning_head_plugin import PlanningMetric

    shape = tuple(int(s) for s in inputs["seg_shape"])
    seg = np.unpackbits(inputs["seg"], axis=-1, count=shape[-1]).reshape(shape).astype(bool)
    m = PlanningMetric()
    for i in range(len(trajs)):
        m(torch.tensor(trajs[i:i + 1], dtype=torch.float32),
          torch.tensor(inputs["gt"][i:i + 1], dtype=torch.float32),
          torch.tensor(inputs["mask"][i:i + 1], dtype=torch.float32),
          torch.tensor(seg[i:i + 1]))
    r = m.compute()
    out = {}
    for key, name in (("L2", "l2_at_{}s"), ("obj_col", "col_obj_at_{}s"), ("obj_box_col", "col_box_at_{}s")):
        for t, v in zip(UNIAD_TIMES, r[key].tolist()):
            out[name.format(t)] = float(v)
    return out


def vad_backend(inputs: dict, trajs: np.ndarray) -> Dict[str, float]:
    """VAD's compute_planner_metric_stp3 (ST-P3 definition: mean over 0..t), averaged over the
    samples with fut_valid_flag like VADCustomNuScenesDataset.evaluate, on CPU."""
    import types
    import torch
    from mmdet3d.core.bbox import LiDARInstance3DBoxes
    from projects.mmdet3d_plugin.VAD.VAD import VAD

    holder = types.SimpleNamespace(planning_metric=None)
    off = inputs["box_offsets"]
    total, n_valid = None, 0
    for i in range(len(trajs)):
        valid = bool(inputs["valid"][i])
        boxes = LiDARInstance3DBoxes(torch.tensor(inputs["boxes"][off[i]:off[i + 1]], dtype=torch.float32),
                                     box_dim=int(inputs["box_dim"][i]), with_yaw=bool(inputs["with_yaw"][i]),
                                     origin=(0.5, 0.5, 0))
        md = VAD.compute_planner_metric_stp3(
            holder,
            pred_ego_fut_trajs=torch.tensor(trajs[i:i + 1], dtype=torch.float32),
            gt_ego_fut_trajs=torch.tensor(inputs["gt"][i:i + 1], dtype=torch.float32),
            gt_agent_boxes=boxes,
            gt_agent_feats=torch.tensor(inputs["feats"][off[i]:off[i + 1]][None], dtype=torch.float32),
            fut_valid_flag=valid)
        if not valid:
            continue
        n_valid += 1
        vals = {k: float(v) for k, v in md.items() if k.startswith("plan_")}
        total = vals if total is None else {k: total[k] + vals[k] for k in total}
    names = {"plan_L2_": "l2_avg_upto_", "plan_obj_col_": "col_obj_avg_upto_", "plan_obj_box_col_": "col_box_avg_upto_"}
    out = {}
    for k, v in (total or {}).items():
        for src, dst in names.items():
            if k.startswith(src):
                out[dst + k[len(src):]] = v / n_valid
    return out


BACKENDS = {"uniad": uniad_backend, "vad": vad_backend}


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("model", choices=sorted(BACKENDS))
    ap.add_argument("--inputs", required=True, help="record_planning_inputs.py の npz")
    ap.add_argument("--plan", required=True, help="同じ推論から書き出した plan.npz")
    ap.add_argument("--tracked", required=True, help="rollout_tracking.py の npz、または identity")
    ap.add_argument("--controller", default=None, help="結果に書く制御器名（既定: --tracked から）")
    ap.add_argument("--out", required=True, help="結果の JSON")
    a = ap.parse_args(argv)

    sys.path.insert(0, os.getcwd())
    here = os.path.dirname(os.path.abspath(__file__))
    for p in (os.path.join(here, ".."), "/workspace", os.path.join(here, "..", "..", "src")):
        if os.path.isdir(os.path.join(p, "adenv")) and p not in sys.path:
            sys.path.insert(0, p)
    from adenv.plan_npz import load_plan_npz

    inputs = dict(np.load(a.inputs, allow_pickle=False))
    if str(inputs["model"]) != a.model:
        raise ValueError(f"{a.inputs} was recorded for {inputs['model']}, not {a.model}")
    plan = load_plan_npz(a.plan)
    tracked, checks = load_tracked(a.tracked, plan["waypoints"], inputs["pred"],
                                   to_metric=TO_METRIC_FRAME[a.model])
    res = score(BACKENDS[a.model], inputs, tracked, inputs["pred"])
    controller = a.controller or ("identity" if a.tracked == "identity" else
                                  str(np.load(a.tracked)["controller"]))
    res.update({"model": a.model, "controller": controller, "n_samples": int(len(tracked)),
                "inputs": a.inputs, "plan_npz": a.plan, "tracked_npz": a.tracked, "checks": checks})
    tmp = a.out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(res, f, indent=1)
    os.replace(tmp, a.out)
    print(json.dumps({k: res[k] for k in ("model", "controller", "n_samples", "checks")}))
    for part in ("plan", "tracked", "delta"):
        print(part, json.dumps({k: round(v, 4) for k, v in res[part].items()}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
