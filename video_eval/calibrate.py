#!/usr/bin/env python3
"""Calibrate the error budget on data WITH ground truth, then reuse it on the target video.

Protocol (run once per pipeline version: SLAM backend, 3DGS settings, planner checkpoint):
  1. nuScenes (prefer Singapore scenes: left-hand traffic like Japan) - treat CAM_FRONT as the only input.
       export_nuscenes_mono()  -> frames + GT ego poses (TUM) + GT CAN speed
  2. Run S1-S2 on the front frames            -> artifacts/ego_traj.tum (metric EGO poses written by
                                                 pipeline.py; pass it as --est) => sigma_slam(h)
  3. Run the planner twice per sample:
       real   : real 6 cameras + real CAN      -> plans_real.jsonl
       synth  : S3 views + SLAM ego status     -> plans_synth.jsonl  => sigma_synth(h) = spread of (synth - real)
  4. plans_real vs GT future                  => sigma_nominal(h)  (ordinary model-vs-human disagreement)
  5. Repeat step 3 with BlankViews instead of 3DGS: if sigma_synth is not much worse, drop 3DGS.
  CARLA/Bench2Drive adds unlimited GT (any view, any weather) for stress-testing steps 2-3.

    python3 -m video_eval.calibrate --gt gt.tum --est est.tum \
        [--plans-real r.jsonl --plans-synth s.jsonl] --out budget.json [--report calib.md]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np

from .contracts import PlanRecord, Trajectory, load_plans, load_tum, save_tum
from .errors import HORIZONS, ErrorBudget, align_sim3, ate_rmse, ego_future_errors
from .geometry import future_in_ego


def plan_pair_diffs(real: List[PlanRecord], synth: List[PlanRecord]) -> np.ndarray:
    """(M, K, 2) synth - real for frames present in both."""
    r = {p.frame: p for p in real}
    d = [s.waypoints - r[s.frame].waypoints for s in synth if s.frame in r and len(s.waypoints) == len(r[s.frame].waypoints)]
    return np.asarray(d) if d else np.empty((0, len(HORIZONS), 2))


def plan_vs_gt(plans: List[PlanRecord], gt: Trajectory) -> np.ndarray:
    out = []
    for p in plans:
        if gt.t[0] <= p.t and p.t + p.horizons[-1] <= gt.t[-1]:
            out.append(p.waypoints - future_in_ego(gt.t, gt.T, p.t, p.horizons))
    return np.asarray(out) if out else np.empty((0, len(HORIZONS), 2))


def calibrate(gt: Trajectory, est: Optional[Trajectory] = None, plans_real=None, plans_synth=None,
              base: Optional[ErrorBudget] = None):
    budget = base or ErrorBudget.default()
    report = {}
    slam_err = None
    if est is not None:
        aligned, (s, _, _) = align_sim3(est.t, est.T, gt.t, gt.T)
        report["sim3_scale"] = s
        report["ate_rmse_m"] = ate_rmse(est.t, aligned, gt.t, gt.T)
        slam_err = ego_future_errors(est.t, aligned, gt.t, gt.T, budget.horizons)
    synth = plan_pair_diffs(plans_real, plans_synth) if plans_real and plans_synth else None
    nominal = plan_vs_gt(plans_real, gt) if plans_real else None
    budget.fit(slam_err, synth, nominal)
    return budget, report


def to_markdown(budget: ErrorBudget, report: dict) -> str:
    L = ["# error budget calibration", ""]
    for k, v in report.items():
        L.append(f"- {k}: {v:.4g}" if isinstance(v, float) else f"- {k}: {v}")
    L += ["", "| h [s] | slam lon | slam lat | synth lon | synth lat | nominal lon | nominal lat | total lon | total lat |",
          "|---|---|---|---|---|---|---|---|---|"]
    tot = budget.total()
    for i, h in enumerate(budget.horizons):
        L.append(f"| {h:.1f} | " + " | ".join(f"{x:.2f}" for x in (
            *budget.slam[i], *budget.synth[i], *budget.nominal[i], *tot[i])) + " |")
    L += ["", f"calibrated: {budget.calibrated}  (uncalibrated terms are placeholders)"]
    return "\n".join(L) + "\n"


def export_nuscenes_mono(dataroot: str, version: str, scene_name: str, out_dir: str,
                         channel: str = "CAM_FRONT") -> None:  # pragma: no cover - needs nuScenes
    """Write frames.txt (image paths incl. 12 Hz sweeps), gt.tum (ego poses), speed.csv (from CAN or
    pose differences) and intrinsics for one scene. Untested here: requires nuscenes-devkit + data."""
    from nuscenes.nuscenes import NuScenes
    nusc = NuScenes(version=version, dataroot=dataroot, verbose=False)
    scene = next(s for s in nusc.scene if s["name"] == scene_name)
    sd = nusc.get("sample_data", nusc.get("sample", scene["first_sample_token"])["data"][channel])
    cs = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows, frames = [], []
    while True:
        ep = nusc.get("ego_pose", sd["ego_pose_token"])
        w, x, y, z = ep["rotation"]
        rows.append([sd["timestamp"] * 1e-6, *ep["translation"], x, y, z, w])
        frames.append(str(Path(dataroot) / sd["filename"]))
        if not sd["next"]:
            break
        sd = nusc.get("sample_data", sd["next"])
    rows = np.asarray(rows)
    rows[:, 0] -= rows[0, 0]
    np.savetxt(out / "gt.tum", rows, fmt="%.6f", header="t tx ty tz qx qy qz qw")
    (out / "frames.txt").write_text("\n".join(frames) + "\n")
    K = np.asarray(cs["camera_intrinsic"])
    (out / "intrinsics.txt").write_text(f"{K[0,0]} {K[1,1]} {K[0,2]} {K[1,2]}\n")
    v = np.linalg.norm(np.gradient(rows[:, 1:3], rows[:, 0], axis=0), axis=1)
    np.savetxt(out / "speed.csv", np.c_[rows[:, 0], v], fmt="%.4f", delimiter=",", header="t,speed")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--est")
    ap.add_argument("--est-conf")
    ap.add_argument("--plans-real")
    ap.add_argument("--plans-synth")
    ap.add_argument("--base", help="existing budget.json to update")
    ap.add_argument("--out", required=True)
    ap.add_argument("--report")
    a = ap.parse_args(argv)
    gt = load_tum(a.gt)
    est = load_tum(a.est, a.est_conf) if a.est else None
    pr = load_plans(a.plans_real) if a.plans_real else None
    ps = load_plans(a.plans_synth) if a.plans_synth else None
    budget, report = calibrate(gt, est, pr, ps, ErrorBudget.load(a.base) if a.base else None)
    budget.save(a.out)
    md = to_markdown(budget, report)
    if a.report:
        Path(a.report).write_text(md)
    print(md, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
