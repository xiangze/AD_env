"""Build the Lanelet2 map of a CARLA town from its OpenDRIVE file (offline: no CARLA server, no GPU).

    python carla_lanelet2_map.py --town Town03 [--town Town05 ...] [--all] \
        --carla-root /opt/carla --out /workspace/external/lanelet2_maps

writes <out>/<Town>.osm (Lanelet2, frame "carla_rh": x = CARLA x, y = -CARLA y) and <out>/<Town>.json
(the index: CARLA lane key -> lanelet, signals with stop lines, successor lists, build metadata).
See src/adenv/traffic/lanelet2_map.py for what the map contains.

Where the geometry comes from (carla.Map built from the .xodr string, which works without a server):
- lanes: get_topology() edges; each edge sampled every --step m along its lane (walk_lane)
- traffic lights (landmark type 1000001) and stop signs (206, both "Sign_Stop" and the painted
  "Stencil_STOP"): for every lane in the landmark's validity range, the waypoint at the landmark's
  (road, lane, s) gives the stop line across that lane. Stop signs of the same lane closer than
  --dedup m are merged (a sign and its stencil).
- speed signs (274): value [km/h, CARLA's unit despite the "mph" label] on the lanes they are valid
  for.
The stop line is where the OpenDRIVE signal is referenced; CARLA's traffic-light actor computes its
own stop waypoints from the actor's trigger volume. lanelet2_traffic.py (closed loop) logs the
distance between the two for every light it meets.

Runs in the b2dzoo image (Python 3.8, carla 0.9.15 PythonAPI, lanelet2 wheel from external/site).
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in ("/workspace/ad_control", os.path.join(_HERE, "..")):   # the repo copy wins
    if os.path.isdir(os.path.join(_p, "adenv")) and _p not in sys.path:
        sys.path.insert(0, _p)

from adenv.traffic import lanelet2_map as lm  # noqa: E402

TL_TYPE, STOP_TYPE, SPEED_TYPE = "1000001", "206", "274"


def find_xodr(carla_root: str, town: str) -> str:
    cands = glob.glob(os.path.join(carla_root, "CarlaUE4/Content/Carla/Maps/OpenDrive", town + ".xodr"))
    cands += glob.glob(os.path.join(carla_root, "CarlaUE4/Content/Carla/Maps", town, "OpenDrive", town + ".xodr"))
    if not cands:
        raise FileNotFoundError(f"{town}.xodr under {carla_root}")
    return cands[0]


def all_towns(carla_root: str):
    out = []
    for p in sorted(glob.glob(os.path.join(carla_root, "CarlaUE4/Content/Carla/Maps/**/*.xodr"), recursive=True)):
        name = os.path.splitext(os.path.basename(p))[0]
        if not name.endswith("_Opt"):            # the layered variants share the base town's road network
            out.append(name)
    return out


def _xy(loc):
    return lm.carla_to_rh([loc.x, loc.y])


def _key(wp):
    return (wp.road_id, wp.section_id, wp.lane_id)


def walk_lane(w0, w1, step: float, max_pts: int = 20000):
    """Waypoints from w0 every `step` m along its lane until the lane ends (or w1 is reached).
    Waypoint.next_until_lane_end() segfaults on some long Town12 lanes, hence the explicit loop."""
    wps = [w0]
    end = w1.transform.location
    w = w0
    for _ in range(max_pts):
        if w.transform.location.distance(end) < step:
            break
        nxt = [n for n in w.next(step) if n.road_id == w.road_id and n.lane_id == w.lane_id]
        if not nxt:
            break
        w = nxt[0]
        wps.append(w)
    return wps


def extract_lanes(cmap, step: float):
    import carla
    lanes = []
    seen = set()
    for w0, w1 in cmap.get_topology():
        if w0.lane_type != carla.LaneType.Driving:
            continue
        # get_topology() has one edge per (lane, successor road): a lane with two successors comes
        # twice with the same entry w0 and exits w1 on the different successors (all at the lane's
        # end). One lanelet per lane; the successors are found again from the shared joints.
        ident = _key(w0) + (round(w0.s, 1),)
        if ident in seen:
            continue
        seen.add(ident)
        wps = walk_lane(w0, w1, step)
        # keys only from the lane's own waypoints: the topology exit w1 can lie on the next road
        keys = []
        for w in wps:
            k = _key(w)
            if k not in keys:
                keys.append(k)
        end = w1.transform.location
        if wps[-1].transform.location.distance(end) > 0.3:
            wps.append(w1)
        if len(wps) < 2:
            continue
        center = np.array([_xy(w.transform.location) for w in wps])
        keep = np.concatenate([[True], np.linalg.norm(np.diff(center, axis=0), axis=1) > 1e-3])
        center = center[keep]
        if len(center) < 2:
            continue
        width = np.array([w.lane_width for w in wps])[keep]
        lanes.append(lm.LaneSpec(keys, center, width, junction=w0.is_junction))
    return lanes


def stop_line_at(wp):
    """(2, 2) stop line across the lane at waypoint wp, left -> right in the driving direction (map frame)."""
    c = wp.transform.location
    r = wp.transform.get_right_vector()
    h = wp.lane_width / 2.0
    left = lm.carla_to_rh([c.x - r.x * h, c.y - r.y * h])
    right = lm.carla_to_rh([c.x + r.x * h, c.y + r.y * h])
    return np.array([left, right])


def _validity_lanes(lm_obj):
    lanes = set()
    for v in lm_obj.get_lane_validities():
        a, b = int(v[0]), int(v[1])
        for ln in range(min(a, b), max(a, b) + 1):
            if ln != 0:
                lanes.add(ln)
    return sorted(lanes)


def extract_signals(cmap, dedup: float):
    import carla
    signals, speeds = [], {}
    stats = {"tl_landmarks": 0, "stop_landmarks": 0, "speed_landmarks": 0, "no_waypoint": 0,
             "stop_dedup": 0}
    stop_seen = {}                                  # lane key -> [stop line centres]
    for lmk in cmap.get_all_landmarks():
        if lmk.type not in (TL_TYPE, STOP_TYPE, SPEED_TYPE):
            continue
        stats[{TL_TYPE: "tl_landmarks", STOP_TYPE: "stop_landmarks", SPEED_TYPE: "speed_landmarks"}[lmk.type]] += 1
        for lane in _validity_lanes(lmk):
            wp = cmap.get_waypoint_xodr(lmk.road_id, lane, lmk.s)
            if wp is None or wp.lane_type != carla.LaneType.Driving:
                stats["no_waypoint"] += 1
                continue
            key = _key(wp)
            if lmk.type == SPEED_TYPE:
                speeds[key] = float(lmk.value)
                continue
            line = stop_line_at(wp)
            if lmk.type == STOP_TYPE:
                mid = line.mean(axis=0)
                if any(np.hypot(*(mid - m)) < dedup for m in stop_seen.get(key, [])):
                    stats["stop_dedup"] += 1
                    continue
                stop_seen.setdefault(key, []).append(mid)
            kind = "TRAFFIC_LIGHT" if lmk.type == TL_TYPE else "STOP_SIGN"
            signals.append(lm.SignalSpec(kind, str(lmk.id), key, line, _xy(lmk.transform.location)))
    return signals, speeds, stats


def lanelet2_commit() -> str:
    for p in (os.path.join(_HERE, "..", "..", "external", "lock.json"), "/workspace/external/lock.json"):
        if os.path.isfile(p):
            with open(p) as f:
                return json.load(f)["lanelet2"]["commit"]
    return "unknown"


def build_town(town: str, carla_root: str, out_dir: str, step: float, dedup: float) -> dict:
    import carla
    xodr = find_xodr(carla_root, town)
    with open(xodr, "rb") as f:
        raw = f.read()
    t0 = time.time()
    cmap = carla.Map(town, raw.decode("utf-8"))
    lanes = extract_lanes(cmap, step)
    signals, speeds, sstats = extract_signals(cmap, dedup)
    meta = {"town": town, "xodr": os.path.relpath(xodr, carla_root),
            "xodr_sha256": hashlib.sha256(raw).hexdigest(), "carla_version": "0.9.15",
            "lanelet2_commit": lanelet2_commit(), "builder_format": lm.FORMAT_VERSION,
            "step_m": step, "stop_dedup_m": dedup, "extract": sstats}
    lmap, index = lm.build_map(lanes, signals, speeds, meta=meta)
    os.makedirs(out_dir, exist_ok=True)
    lm.write_map(lmap, index, os.path.join(out_dir, town + ".osm"), os.path.join(out_dir, town + ".json"))
    st = dict(index["stats"], seconds=round(time.time() - t0, 1), **sstats)
    print(town, json.dumps(st), flush=True)
    return st


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--town", action="append", default=[])
    ap.add_argument("--all", action="store_true", help="every .xodr shipped with CARLA")
    ap.add_argument("--carla-root", default="/opt/carla")
    ap.add_argument("--out", default="/workspace/external/lanelet2_maps")
    ap.add_argument("--step", type=float, default=2.0, help="centre-line sampling [m]")
    ap.add_argument("--dedup", type=float, default=5.0, help="merge stop signs of one lane closer than this [m]")
    a = ap.parse_args(argv)
    towns = all_towns(a.carla_root) if a.all else a.town
    if not towns:
        ap.error("--town or --all")
    path = os.path.join(a.out, "build_summary.json")
    summary = {}
    if os.path.isfile(path):
        with open(path) as f:
            summary = json.load(f)
    for t in towns:
        summary[t] = build_town(t, a.carla_root, a.out, a.step, a.dedup)
    with open(path, "w") as f:
        json.dump(summary, f, indent=1)


if __name__ == "__main__":
    main()
