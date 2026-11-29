#!/usr/bin/env python3
"""ingest_b2d — turn one Bench2Drive closed-loop output dir into a runs/<run_id>/ directory.

Input  ($B2D_EVAL_ROOT/<TAG>/, written by docker/b2dzoo/tools/run_closedloop.sh):
    summary.json   (summarize_closedloop.py)    required
    result.json    (leaderboard checkpoint)     optional, gives per-route failures
    logs/          optional, symlinked into the run as raw/logs

    python3 -m tools.runs.ingest_b2d --eval-dir /mnt/data/b2d_eval/uniad_tiny_lqr_dev10
    python3 -m tools.runs.ingest_b2d --eval-dir ... --planner uniad_tiny --controller lqr --ckpt /mnt/ckpts/b2dzoo/uniad_tiny_b2d.pth

Prints the created run dir on stdout (last line), so Makefiles can do RUN=$$(... | tail -1).

failure severity = 1 - (Bench2Drive penalty coefficient); route-terminating events and crashes = 1.0.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    from tools.runs.runlib import Run
except ImportError:  # pragma: no cover
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from tools.runs.runlib import Run

CONTROLLERS = ("pid", "lqr", "simple", "acados")

# leaderboard infraction key -> (failure kind, severity)
INFRACTIONS: Dict[str, Tuple[str, float]] = {
    "collisions_pedestrian": ("collision_pedestrian", 0.50),
    "collisions_vehicle": ("collision_vehicle", 0.40),
    "collisions_layout": ("collision_layout", 0.35),
    "red_light": ("red_light", 0.30),
    "stop_infraction": ("stop_sign", 0.20),
    "scenario_timeouts": ("scenario_timeout", 0.30),
    "yield_emergency_vehicle_infractions": ("yield_emergency", 0.30),
    "outside_route_lanes": ("off_lane", 0.30),
    "min_speed_infractions": ("min_speed", 0.10),
    "route_dev": ("off_route", 1.0),
    "route_timeout": ("route_timeout", 1.0),
    "vehicle_blocked": ("agent_blocked", 1.0),
}


def split_tag(tag: str) -> Tuple[str, str, str]:
    """'uniad_tiny_lqr_dev10' -> ('uniad_tiny', 'lqr', 'dev10'); unknown layout -> (tag, 'unknown', 'custom')."""
    parts = tag.split("_")
    for i, p in enumerate(parts):
        if p in CONTROLLERS and 0 < i < len(parts) - 1:
            return "_".join(parts[:i]), p, "_".join(parts[i + 1:])
    return tag, "unknown", "custom"


def load_records(eval_dir: Path) -> List[Dict[str, Any]]:
    try:
        return json.load(open(eval_dir / "result.json"))["_checkpoint"]["records"]
    except (OSError, KeyError, ValueError):
        return []


def ingest(eval_dir: Path, runs_root: str, planner: Optional[str] = None, controller: Optional[str] = None,
           benchmark: Optional[str] = None, checkpoints: List[str] = (), image: Optional[str] = None,
           exit_code: int = 0) -> Run:
    summary = json.load(open(eval_dir / "summary.json"))
    tag = summary.get("tag") or eval_dir.name
    p_algo, p_ctrl, p_routes = split_tag(tag)
    routes = Path(summary.get("routes_file", p_routes)).stem
    routes = {"drivetransformer_bench2drive_dev10": "dev10", "bench2drive220": "b2d220"}.get(routes, routes)
    run = Run.create(runs_root, mode="closed_loop", benchmark=benchmark or f"bench2drive/{routes}",
                     planner=planner or p_algo, controller=controller or p_ctrl, tag=tag,
                     checkpoints=checkpoints, image=image,
                     config={"source": "bench2drive", "eval_dir": str(eval_dir), "routes_file": summary.get("routes_file")})

    for fn in ("summary.json", "result.json", "merged.json"):
        if (eval_dir / fn).is_file():
            run.add_artifact(str(eval_dir / fn), subdir="raw")
    if (eval_dir / "logs").is_dir():
        run.add_artifact(str(eval_dir / "logs"), name="logs", link=True, subdir="raw")

    inf = summary.get("infractions", {})
    metrics = {
        "driving_score": summary.get("driving_score"),
        "success_rate": summary.get("success_rate"),
        "driving_efficiency": summary.get("driving_efficiency"),
        "driving_smoothness": summary.get("driving_smoothness"),
        "collisions": sum(inf.get(k, 0) for k in ("collisions_vehicle", "collisions_pedestrian", "collisions_layout")),
        "collisions_vehicle": inf.get("collisions_vehicle", 0),
        "collisions_pedestrian": inf.get("collisions_pedestrian", 0),
        "collisions_layout": inf.get("collisions_layout", 0),
        "red_light": inf.get("red_light", 0),
        "off_lane": inf.get("outside_route_lanes", 0),
        "route_dev": inf.get("route_dev", 0),
        "timeouts": inf.get("route_timeout", 0) + inf.get("vehicle_blocked", 0),
    }
    status_counts = summary.get("status", {})
    n_routes, n_rec = int(summary.get("n_routes", 0)), int(summary.get("n_recorded", 0))
    crashed = sum(v for k, v in status_counts.items() if k.startswith("Failed") and "Agent" in k) + \
        status_counts.get("Missing", 0)
    status = "failed" if n_rec == 0 else ("ok" if n_rec == n_routes and crashed == 0 else "partial")

    for rd in load_records(eval_dir):
        rid = str(rd.get("route_id", "")).split("_")[-1]
        ref = {"route_id": rid, "save_name": rd.get("save_name"),
               "score_composed": rd.get("scores", {}).get("score_composed"),
               "score_route": rd.get("scores", {}).get("score_route")}
        st = str(rd.get("status", ""))
        if st.startswith("Failed") and ("crash" in st.lower() or "Simulation" in st):
            run.add_failure("system_crash", 1.0, ref=ref, note=st)
        for key, events in (rd.get("infractions") or {}).items():
            kind, sev = INFRACTIONS.get(key, (key.lower(), 0.5))
            for ev in events:
                run.add_failure(kind, sev, ref=ref, note=str(ev)[:300])

    run.write_metrics(metrics, counts={"n_routes": n_routes, "n_recorded": n_rec, "n_crashed": crashed},
                      status=status, extra={"status_counts": status_counts,
                                            "ability": summary.get("ability"),
                                            "errors": {k: v for k, v in summary.items() if k.endswith("_error")}})
    run.finalize(exit_code=exit_code, status=status)
    return run


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-dir", required=True, type=Path)
    ap.add_argument("--runs-root", default=os.environ.get("RUNS_ROOT", "runs"))
    ap.add_argument("--planner")
    ap.add_argument("--controller")
    ap.add_argument("--benchmark")
    ap.add_argument("--ckpt", action="append", default=[])
    ap.add_argument("--image")
    ap.add_argument("--exit-code", type=int, default=0, help="exit code of the evaluation itself")
    a = ap.parse_args(argv)
    if not (a.eval_dir / "summary.json").is_file():
        print(f"no summary.json in {a.eval_dir} (did run_closedloop.sh finish?)", file=sys.stderr)
        return 2
    run = ingest(a.eval_dir, a.runs_root, a.planner, a.controller, a.benchmark, a.ckpt, a.image, a.exit_code)
    print(run.path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
