#!/usr/bin/env python
"""Summarize one Bench2Drive closed-loop run (any route subset, not just the 220 set).

Driving Score / Success Rate use the same rules as Bench2Drive tools/merge_route_json.py, but
normalize by the number of routes in the given XML (missing/crashed routes count as score 0),
so dev10 smoke runs give meaningful numbers. Writes:

    <out>              summary.json  (DS, SR, status counts, infraction counts, efficiency, smoothness)
    <dir>/merged.json  official merged format (input for Bench2Drive tools/*.py)

Driving efficiency/smoothness reuse Bench2Drive tools/efficiency_smoothness_benchmark.py on the
routes that have metric_info.json. Multi-ability (tools/ability_benchmark.py) runs only for the
220-route set, because the upstream tool assumes it and needs CARLA maps (CARLA_ROOT).

Tracker statistics (C3): when the routes have <save>/tracker_stats.json (written by the AD_env
agents), summary["tracker"] has the summed tick counts by mode, the fallback rate over the tracked
ticks, and solve_ms p50 / p99 / max over every tick of every route (exact, from the raw times).
"""
import argparse
import collections
import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET


def route_ids(xml_path):
    return [r.get("id") for r in ET.parse(xml_path).getroot().findall("route")]


def is_success(rd):
    if rd["status"] not in ("Completed", "Perfect"):
        return False
    return all(len(v) == 0 for k, v in rd["infractions"].items() if k != "min_speed_infractions")


def aggregate_tracker_stats(paths):
    """Combine per-route tracker_stats.json files (see the module docstring). None if there are none."""
    stats = []
    for p in paths:
        try:
            stats.append(json.load(open(p)))
        except (OSError, ValueError):
            continue
    if not stats:
        return None
    counts = collections.Counter()
    times = []
    for st in stats:
        counts.update(st.get("counts", {}))
        times.extend(st.get("solve_ms", []))
    tracked = counts["ticks"] - counts["lowspeed"]
    times.sort()

    def pct(q):  # linear interpolation, same as numpy.percentile's default
        if not times:
            return None
        k = (len(times) - 1) * q / 100.0
        lo, hi = int(k), min(int(k) + 1, len(times) - 1)
        return round(times[lo] + (times[hi] - times[lo]) * (k - lo), 4)

    return {
        "controller": stats[0].get("controller"),
        "n_routes": len(stats),
        "counts": dict(counts),
        "fallback_rate": round((counts["fallback_lqr"] + counts["fallback_pid"]) / tracked, 6) if tracked else None,
        "fallback_lqr_rate": round(counts["fallback_lqr"] / tracked, 6) if tracked else None,
        "lowspeed_rate": round(counts["lowspeed"] / counts["ticks"], 6) if counts["ticks"] else None,
        "solve_ms_p50": pct(50), "solve_ms_p99": pct(99),
        "solve_ms_max": round(times[-1], 4) if times else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--result", required=True)
    ap.add_argument("--routes", required=True)
    ap.add_argument("--save-dir", required=True)
    ap.add_argument("--bench2drive", default=os.environ.get("BENCH2DRIVE_ROOT", "/workspace/Bench2Drive"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    ids = route_ids(args.routes)
    try:
        records = json.load(open(args.result))["_checkpoint"]["records"]
    except (OSError, KeyError, ValueError):
        records = []
    by_id = {r["route_id"].split("_")[1]: r for r in records}

    scores, success, status = [], 0, collections.Counter()
    infra = collections.Counter()
    for rid in ids:
        rd = by_id.get(rid)
        if rd is None:
            scores.append(0.0)
            status["Missing"] += 1
            continue
        scores.append(float(rd["scores"]["score_composed"]))
        status[rd["status"].split(" - ")[0]] += 1
        success += is_success(rd)
        for k, v in rd["infractions"].items():
            infra[k] += len(v)

    n = len(ids)
    merged = {
        "_checkpoint": {"records": sorted(records, key=lambda d: d["route_id"], reverse=True)},
        "driving score": sum(scores) / n if n else 0.0,
        "success rate": success / n if n else 0.0,
        "eval num": len(records),
    }
    run_dir = os.path.dirname(os.path.abspath(args.out))
    merged_path = os.path.join(run_dir, "merged.json")
    json.dump(merged, open(merged_path, "w"), indent=2)

    summary = {
        "tag": args.tag,
        "routes_file": args.routes,
        "n_routes": n,
        "n_recorded": len(records),
        "driving_score": round(merged["driving score"], 3),
        "success_rate": round(100.0 * merged["success rate"], 2),
        "status": dict(status),
        "infractions": dict(infra),
    }

    # ---- efficiency / smoothness (upstream implementation, routes with metric_info only) ----
    try:
        sys.path.insert(0, os.path.join(args.bench2drive, "tools"))
        import efficiency_smoothness_benchmark as esb  # noqa: E402

        have = [r for r in records if os.path.isfile(os.path.join(args.save_dir, r.get("save_name", ""), "metric_info.json"))]
        if have:
            tmp = os.path.join(run_dir, "merged_with_metric.json")
            json.dump({"_checkpoint": {"records": have}}, open(tmp, "w"))
            all_data, eff = esb.read_from_json(tmp, args.save_dir)
            comfort = [esb.seg_compute_comfort_metric(**d) for d in all_data]
            summary["driving_efficiency"] = round(sum(eff) / len(eff), 3) if eff else None
            summary["driving_smoothness"] = round(sum(comfort) / len(comfort), 3) if comfort else None
            summary["n_metric_routes"] = len(have)
    except Exception as e:  # noqa: BLE001
        summary["efficiency_smoothness_error"] = f"{type(e).__name__}: {e}"[:300]

    # ---- tracker statistics (C3) ----
    tracker = aggregate_tracker_stats(
        os.path.join(args.save_dir, r.get("save_name", ""), "tracker_stats.json") for r in records)
    if tracker is not None:
        summary["tracker"] = tracker

    # ---- multi-ability (220 only) ----
    if n == 220:
        try:
            subprocess.run([sys.executable, "tools/ability_benchmark.py", "-f", args.routes, "-r", merged_path],
                           cwd=args.bench2drive, check=True, timeout=3600)
            ab = merged_path[:-len(".json")] + "_ability.json"
            summary["ability"] = {k: v for k, v in json.load(open(ab)).items() if k != "crashed"}
        except Exception as e:  # noqa: BLE001
            summary["ability_error"] = f"{type(e).__name__}: {e}"[:300]

    json.dump(summary, open(args.out, "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
