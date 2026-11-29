#!/usr/bin/env python3
"""Long-video failure mining -> runs/<run_id>/ (mode=video).

Today (replay mode) it consumes outputs of the heavy stages produced elsewhere:
    --slam-tum   camera trajectory from SLAM (TUM, arbitrary scale)   [S1]
    --speed-csv  t,speed from OBD/GPS for metric scale                [S2]  (strongly recommended)
    --plans      planner outputs JSONL (one per evaluated frame)      [S4]
    --coverage   optional JSONL {"frame":..,"coverage":..} from S3
and runs S5 (compare) + S6 (rules) + S7 (candidates) + clip export + runs/ bookkeeping.

    python3 -m video_eval.pipeline --benchmark video/drive01 --planner uniad2 \
        --slam-tum cache/drive01/slam.tum --slam-conf cache/drive01/slam_conf.txt \
        --speed-csv cache/drive01/speed.csv --plans cache/drive01/plans.jsonl \
        --budget video_eval/budgets/uniad2_droid_blank.json --video data/drive01.mp4 --clips

Exit code: 0 ok, 2 bad inputs. Candidates go to failures.jsonl (kind = strongest rule; `reliable` in ref).
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from tools.runs.runlib import Run

from .candidates import CandidateConfig, extract
from .contracts import Candidate, FrameEval, Trajectory, load_plans, load_tum, save_tum
from .errors import ErrorBudget
from .rules import RuleConfig, evaluate, summarize
from .stages import level_mount, scale_from_speed, to_ego


def write_frame_table(evals: List[FrameEval], path: Path) -> None:
    keys = sorted({k for e in evals for k in e.flags})
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "frame", "ade", "fde", "z_max", "conf", *keys])
        for e in evals:
            w.writerow([f"{e.t:.3f}", e.frame, f"{e.ade:.3f}", f"{e.fde:.3f}", f"{e.z.max():.2f}", f"{e.conf:.2f}",
                        *[f"{e.flags.get(k, 0):.2f}" for k in keys]])


def export_clip(video: str, t0: float, t1: float, dst: Path) -> bool:
    if shutil.which("ffmpeg") is None:
        return False
    cmd = ["ffmpeg", "-loglevel", "error", "-y", "-ss", f"{max(t0, 0):.2f}", "-to", f"{t1:.2f}", "-i", video,
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "28", "-an", str(dst)]
    return subprocess.run(cmd).returncode == 0


def run_pipeline(a) -> Run:
    # ORDER MATTERS: recover metric scale on the CAMERA trajectory first, then apply the (metric) mount
    # offset. Converting to ego before scaling mixes an unscaled 1-2 m lever arm into the poses.
    traj_cam = load_tum(a.slam_tum, a.slam_conf)
    scale_info: Dict[str, float] = {}
    if a.speed_csv:
        ref = np.loadtxt(a.speed_csv, delimiter=",", comments="#")
        traj_cam, scale = scale_from_speed(traj_cam, ref[:, 0], ref[:, 1])
        scale_info = {"scale_median": float(np.median(scale)),
                      "scale_iqr_ratio": float(np.subtract(*np.percentile(scale, [75, 25])) / np.median(scale))}
    mount = level_mount(a.cam_height, a.cam_pitch, a.cam_x)
    traj: Trajectory = to_ego(traj_cam, mount)
    plans = load_plans(a.plans)
    coverage = None
    if a.coverage:
        rows = [json.loads(line) for line in Path(a.coverage).read_text().splitlines() if line.strip()]
        coverage = {int(r["frame"]): float(r["coverage"]) for r in rows}
    budget = ErrorBudget.load(a.budget) if a.budget else ErrorBudget.default()

    run = Run.create(a.runs_root, "video", a.benchmark, a.planner, a.controller,
                     config={"slam_tum": a.slam_tum, "plans": a.plans, "speed_csv": a.speed_csv,
                             "budget": a.budget or "default(UNCALIBRATED)", "budget_calibrated": budget.calibrated,
                             "mount": {"height": a.cam_height, "pitch_deg": a.cam_pitch, "x": a.cam_x},
                             "rules": RuleConfig().__dict__, "video": a.video},
                     seed=0, checkpoints=a.ckpt)
    evals = evaluate(plans, traj, budget, RuleConfig(conf_min=a.conf_min), coverage)
    cands: List[Candidate] = extract(evals, CandidateConfig(top_k=a.top_k, conf_min=a.conf_min))

    art = run.path / "artifacts"
    write_frame_table(evals, art / "frames.csv")
    (art / "candidates.json").write_text(json.dumps([c.to_json() for c in cands], indent=2))
    budget.save(str(art / "budget_used.json"))
    save_tum(traj, str(art / "ego_traj.tum"))          # metric ego trajectory = input for calibrate.py --est
    if a.video and a.clips:
        (art / "clips").mkdir(exist_ok=True)
    for c in cands:
        clip = None
        if a.video and a.clips:
            dst = art / "clips" / f"t{c.t_peak:08.1f}.mp4"
            if export_clip(a.video, c.t_start, c.t_end, dst):
                clip = str(dst.relative_to(run.path))
        run.add_failure(c.kinds[0] if c.kinds else "unknown", severity=min(c.score, 1.0), t=c.t_peak,
                        frame=c.frame_peak, clip=clip,
                        ref={"t_start": c.t_start, "t_end": c.t_end, "kinds": c.kinds, "reliable": c.reliable},
                        note=c.note)
    m = summarize(evals)
    m.update({"n_failures": sum(c.reliable for c in cands), "n_unreliable_candidates": sum(not c.reliable for c in cands),
              "duration_s": float(traj.t[-1] - traj.t[0])})
    m.update(scale_info)
    n_eval = m.pop("n_evaluated")
    run.write_metrics({k: v for k, v in m.items()}, counts={"n_plans": len(plans), "n_evaluated": n_eval},
                      extra={"budget_calibrated": budget.calibrated})
    status = "ok" if n_eval else "failed"
    if not all(budget.calibrated.values()):
        status = "partial" if n_eval else status   # z-scores rest on placeholder sigmas
    run.finalize(0, status=status)
    return run


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark", required=True)
    ap.add_argument("--planner", required=True)
    ap.add_argument("--controller", default="none")
    ap.add_argument("--slam-tum", required=True)
    ap.add_argument("--slam-conf")
    ap.add_argument("--speed-csv")
    ap.add_argument("--plans", required=True)
    ap.add_argument("--coverage")
    ap.add_argument("--budget")
    ap.add_argument("--video")
    ap.add_argument("--clips", action="store_true")
    ap.add_argument("--ckpt", action="append", default=[])
    ap.add_argument("--cam-height", type=float, default=1.4)
    ap.add_argument("--cam-pitch", type=float, default=0.0)
    ap.add_argument("--cam-x", type=float, default=1.5)
    ap.add_argument("--conf-min", type=float, default=0.4)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--runs-root", default="runs")
    a = ap.parse_args(argv)
    for p in (a.slam_tum, a.plans):
        if not Path(p).is_file():
            print(f"missing input: {p}", file=sys.stderr)
            return 2
    run = run_pipeline(a)
    print(run.path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
