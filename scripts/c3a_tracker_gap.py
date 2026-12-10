#!/usr/bin/env python3
"""
c3a_tracker_gap.py — why do the lqr / acados trackers drive worse than pid? (C3a, log analysis only)
====================================================================================================

Reads finished Bench2Drive runs (no CARLA, no GPU):
  <run>/merged_with_metric.json        infractions with their world position
  <run>/save/<route>/metric_info.json  ego location every tick (20 Hz)
  <run>/save/<route>/meta/NNNN.json    tracker meta every 10 ticks (tracker_mode, steer_pid, steer_tracker, ...)

Per route of the tracker run it reports
  1. divergence from the pid run on the same route: the first tick where the ego is more than
     --div-m from every point of the pid path, with the tracker mode / speed / steering around it
  2. each collision / blocked event: the first tick within 2 m of the event position and the tracker
     modes in the 3 s (6 meta frames) before it
and a summary over routes: the mode at divergence, the mode before events, and steering statistics
per mode (|steer|, sign agreement with the pid steering computed on the same plan).

    python3 scripts/c3a_tracker_gap.py --pid /mnt/data/b2d_eval/uniad_tiny_pid_stopline10_off_c4 \
        --run /mnt/data/b2d_eval/uniad_tiny_lqr_stopline10_off_c4 [--json out.json]
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import re
from typing import Dict, List, Optional

import numpy as np

EVENT_KEYS = ("collisions_layout", "collisions_vehicle", "collisions_pedestrian", "vehicle_blocked")
_POS = re.compile(r"x=(-?[\d.]+), y=(-?[\d.]+)")


def route_dirs(run: str) -> Dict[str, str]:
    out = {}
    for d in sorted(glob.glob(os.path.join(run, "save", "RouteScenario_*"))):
        rid = os.path.basename(d).split("_")[1]
        if os.path.exists(os.path.join(d, "metric_info.json")):
            out[rid] = d                      # a later attempt of the same route wins
    return out


def records(run: str) -> Dict[str, dict]:
    r = json.load(open(os.path.join(run, "merged_with_metric.json")))["_checkpoint"]["records"]
    return {x["route_id"].split("_")[1]: x for x in r}


def path(d: str) -> np.ndarray:
    mi = json.load(open(os.path.join(d, "metric_info.json")))
    n = len(mi)
    return np.array([mi[str(i)]["location"][:2] for i in range(n)], dtype=np.float64)


def metas(d: str) -> Dict[int, dict]:
    out = {}
    for f in glob.glob(os.path.join(d, "meta", "*.json")):
        out[int(os.path.basename(f)[:4])] = json.load(open(f))
    return out


def meta_at(ms: Dict[int, dict], tick: int) -> Optional[dict]:
    """meta frame k is written at step 10*k; the closest one at or before tick."""
    k = tick // 10
    while k >= 0 and k not in ms:
        k -= 1
    return ms.get(k)


def first_divergence(p: np.ndarray, ref: np.ndarray, div_m: float) -> Optional[int]:
    if len(p) == 0 or len(ref) == 0:
        return None
    for i in range(0, len(p), 5):
        if np.min(np.linalg.norm(ref - p[i], axis=1)) > div_m:
            return i
    return None


def summarize_meta(m: Optional[dict]) -> dict:
    if m is None:
        return {}
    return {k: (round(m[k], 3) if isinstance(m.get(k), float) else m.get(k))
            for k in ("tracker_mode", "speed", "steer", "steer_pid", "steer_tracker", "desired_speed")
            if k in m}


def analyse(pid_run: str, run: str, div_m: float = 1.5) -> dict:
    pid_dirs, dirs, recs = route_dirs(pid_run), route_dirs(run), records(run)
    out = {"pid_run": pid_run, "run": run, "div_m": div_m, "routes": {}}
    div_modes, ev_modes = collections.Counter(), collections.Counter()
    steer = collections.defaultdict(list)
    for rid, d in dirs.items():
        p, ms = path(d), metas(d)
        for m in ms.values():
            if "steer_pid" in m and "tracker_mode" in m:
                steer[m["tracker_mode"]].append((m["steer_pid"], m.get("steer_tracker", m["steer"]), m["speed"]))
        r = {"score": round(recs[rid]["scores"]["score_composed"], 1) if rid in recs else None,
             "rc": round(recs[rid]["scores"]["score_route"], 1) if rid in recs else None}
        if rid in pid_dirs:
            i = first_divergence(p, path(pid_dirs[rid]), div_m)
            r["divergence_tick"] = i
            if i is not None:
                before = [summarize_meta(meta_at(ms, t)) for t in range(max(0, i - 60), i + 1, 10)]
                r["divergence"] = {"t_s": round(i * 0.05, 2), "at": summarize_meta(meta_at(ms, i)),
                                   "before": before}
                div_modes[r["divergence"]["at"].get("tracker_mode")] += 1
        evs = []
        for key in EVENT_KEYS:
            for text in (recs.get(rid, {}).get("infractions", {}).get(key) or []):
                mt = _POS.search(text)
                if not mt or len(p) == 0:
                    continue
                pos = np.array([float(mt.group(1)), float(mt.group(2))])
                dist = np.linalg.norm(p - pos, axis=1)
                near = np.nonzero(dist < 2.0)[0]
                tick = int(near[0]) if len(near) else int(np.argmin(dist))
                modes = [(meta_at(ms, t) or {}).get("tracker_mode") for t in range(max(0, tick - 60), tick + 1, 10)]
                evs.append({"kind": key, "tick": tick, "t_s": round(tick * 0.05, 2),
                            "modes_3s": modes, "at": summarize_meta(meta_at(ms, tick))})
                for mo in set(modes):
                    ev_modes[(key, mo)] += 1
        r["events"] = evs
        out["routes"][rid] = r
    st = {}
    for mode, v in steer.items():
        a = np.array(v)
        big = np.abs(a[:, 0]) > 0.05
        st[mode] = {"n": len(a), "abs_steer_pid": round(float(np.abs(a[:, 0]).mean()), 3),
                    "abs_steer_cmd": round(float(np.abs(a[:, 1]).mean()), 3),
                    "sign_agree": round(float(np.mean(np.sign(a[big, 1]) == np.sign(a[big, 0]))), 3) if big.any() else None,
                    "speed_median": round(float(np.median(a[:, 2])), 2)}
    out["summary"] = {"mode_at_divergence": dict(div_modes),
                      "modes_in_3s_before_event": {"%s/%s" % k: v for k, v in sorted(ev_modes.items(), key=str)},
                      "steer_by_mode": st}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--pid", required=True, help="reference run (pid) on the same routes")
    ap.add_argument("--run", required=True, nargs="+", help="tracker run(s) to analyse")
    ap.add_argument("--div-m", type=float, default=1.5)
    ap.add_argument("--json", help="write the full result here")
    a = ap.parse_args(argv)
    res = [analyse(a.pid, r, a.div_m) for r in a.run]
    for x in res:
        print("==", os.path.basename(x["run"].rstrip("/")))
        for rid, r in x["routes"].items():
            dv = r.get("divergence") or {}
            print("  %-6s DS %5s RC %5s  diverge t=%-7s mode=%-12s speed=%-6s steer_pid=%-7s steer_cmd=%-7s events=%s"
                  % (rid, r["score"], r["rc"], dv.get("t_s"), dv.get("at", {}).get("tracker_mode"),
                     dv.get("at", {}).get("speed"), dv.get("at", {}).get("steer_pid"),
                     dv.get("at", {}).get("steer"), [(e["kind"].split("_")[-1], e["t_s"]) for e in r["events"]]))
        print("  summary:", json.dumps(x["summary"], ensure_ascii=False))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
