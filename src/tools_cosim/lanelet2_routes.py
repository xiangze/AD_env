"""Bench2Drive routes on the Lanelet2 maps: lanelet sequence, connectivity, stop events; a route list.

    python lanelet2_routes.py --routes /workspace/Bench2Drive/leaderboard/data/bench2drive220.xml \
        --maps /workspace/external/lanelet2_maps --out /workspace/external/lanelet2_routes.json \
        [--select 10 --select-out closedloop/routes/stopline10.txt]

For every route:
1. the dense route the leaderboard drives: CARLA's GlobalRoutePlanner between consecutive XML
   positions at 1 m (what leaderboard's interpolate_trajectory does), on carla.Map built offline
   from the town's .xodr;
2. each dense waypoint's CARLA lane (road, section, lane) -> lanelet (the map's JSON index);
3. consecutive lanelets checked on the Lanelet2 routing graph (Germany / vehicle rules):
   "following", "lane_change" (the planner asked for a lane change; the map has no lane-change
   edges), or "gap";
   Junction sibling hops are repaired first (drop_sibling_hops);
4. stop events: the TrafficLight / stop-sign TrafficSign regulatory elements of the route's
   lanelets whose stop line the dense route crosses, with the distance along the route; events of
   one stop location are merged (merge_events).

--select N writes the ids of N routes with stop events (one id per line; run_closedloop.sh's
ROUTES=<file.txt> turns it back into a route XML from bench2drive220.xml). The rule (also in the
output JSON): routes whose lanelets are all connected (no "gap"), at least one stop line crossed;
rank by stop events per km, then shorter first; at most --per-town per town; alternate between
routes with a stop sign and routes with only traffic lights so both kinds are covered.

Runs in the b2dzoo image (carla PythonAPI + agents package, lanelet2 from external/site).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in ("/workspace/ad_control", os.path.join(_HERE, "..")):   # the repo copy wins
    if os.path.isdir(os.path.join(_p, "adenv")) and _p not in sys.path:
        sys.path.insert(0, _p)

from adenv.traffic import lanelet2_map as lm  # noqa: E402
from carla_lanelet2_map import find_xodr  # noqa: E402


def parse_routes(path):
    out = []
    for r in ET.parse(path).getroot().iter("route"):
        pos = [(float(p.get("x")), float(p.get("y")), float(p.get("z"))) for p in r.find("waypoints").iter("position")]
        out.append({"id": r.get("id"), "town": r.get("town"), "positions": pos,
                    "scenarios": [s.get("type") for s in r.iter("scenario")]})
    return out


def segment_cross(p0, p1, a, b):
    """Parameter t in [0, 1] on p0->p1 where it crosses segment a-b, or None."""
    d, e = p1 - p0, b - a
    den = d[0] * e[1] - d[1] * e[0]
    if abs(den) < 1e-12:
        return None
    w = a - p0
    t = (w[0] * e[1] - w[1] * e[0]) / den
    u = (w[0] * d[1] - w[1] * d[0]) / den
    if 0.0 <= t <= 1.0 and 0.0 <= u <= 1.0:
        return t
    return None


def stop_events(poly, lanelet_ids, signals_by_lanelet, extend: float = 0.5):
    """Stop lines of the given lanelets crossed by the polyline (map frame): [(s, kind, signal_id, lanelet)]."""
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(poly, axis=0), axis=1))])
    out, seen = [], set()
    for lid in lanelet_ids:
        for sg in signals_by_lanelet.get(lid, ()):
            key = (sg["kind"], sg["signal_id"], lid)
            if key in seen:
                continue
            a, b = np.asarray(sg["stop_line"], dtype=np.float64)
            u = (b - a) / max(np.linalg.norm(b - a), 1e-9)
            a, b = a - u * extend, b + u * extend
            for i in range(len(poly) - 1):
                t = segment_cross(poly[i], poly[i + 1], a, b)
                if t is not None:
                    out.append((float(s[i] + t * (s[i + 1] - s[i])), sg["kind"], sg["signal_id"], lid))
                    seen.add(key)
                    break
    out.sort()
    return out


def drop_sibling_hops(seq, opts, following):
    """Inside a junction the planner's 1 m samples can hop from one connecting lane to a sibling
    that leaves the same incoming lane (both start at the same joint, so the drive is the same).
    When seq[i+1] does not follow seq[i] but does follow seq[i-1], seq[i] is dropped.
    Returns (seq, opts, number dropped)."""
    seq, opts = list(seq), [list(o) for o in opts]
    n, i = 0, 1
    while i < len(seq) - 1:
        if seq[i + 1] not in following(seq[i]) and seq[i + 1] in following(seq[i - 1]):
            opts[i - 1].extend(opts[i])
            del seq[i], opts[i]
            n += 1
        else:
            i += 1
    return seq, opts, n


def merge_events(events, tol: float = 8.0):
    """One event per stop location: events of the same kind closer than tol [m] along the route
    (two light heads of one approach, a stop sign and its painted stencil; the same 8 m as
    lanelet2_traffic.py groups stop signs) become one; the
    signal ids are joined with '+'."""
    out = []
    for e in events:
        if out and out[-1][1] == e[1] and e[0] - out[-1][0] < tol:
            last = out[-1]
            out[-1] = (last[0], last[1], last[2] + "+" + e[2], last[3])
        else:
            out.append(e)
    return out


def classify_pairs(seq, options_between, following):
    """seq: lanelet ids; options_between[i]: RoadOption names seen between seq[i] and seq[i+1];
    following(a) -> set of ids. Returns a list of 'following' | 'lane_change' | 'gap'."""
    out = []
    for i in range(len(seq) - 1):
        a, b = seq[i], seq[i + 1]
        if b in following(a):
            out.append("following")
        elif any(o.startswith("CHANGELANE") for o in options_between[i]):
            out.append("lane_change")
        else:
            out.append("gap")
    return out


class Town:
    def __init__(self, name, maps_dir, carla_root, hop):
        import carla
        from agents.navigation.global_route_planner import GlobalRoutePlanner
        with open(find_xodr(carla_root, name)) as f:
            self.cmap = carla.Map(name, f.read())
        self.grp = GlobalRoutePlanner(self.cmap, hop)
        self.lmap, self.index = lm.load_map(os.path.join(maps_dir, name + ".osm"),
                                            os.path.join(maps_dir, name + ".json"))
        self.rules = lm.traffic_rules()
        self.graph = lm.routing_graph(self.lmap, self.rules)
        self.k2l = self.index["key_to_lanelet"]
        self.sig = {}
        for sg in self.index["signals"]:
            self.sig.setdefault(sg["lanelet"], []).append(sg)
        self._follow = {}

    def following(self, lid):
        if lid not in self._follow:
            self._follow[lid] = {f.id for f in self.graph.following(self.lmap.laneletLayer[lid])}
        return self._follow[lid]


def analyse_route(route, town: Town):
    import carla
    locs = [carla.Location(x=x, y=y, z=z) for x, y, z in route["positions"]]
    dense = []                                     # (waypoint, option name)
    for a, b in zip(locs[:-1], locs[1:]):
        for wp, opt in town.grp.trace_route(a, b):
            dense.append((wp, opt.name))
    poly = lm.carla_to_rh(np.array([[w.transform.location.x, w.transform.location.y] for w, _ in dense]))
    seq, opts_between, unmatched = [], [], 0
    for wp, opt in dense:
        lid = town.k2l.get("%d:%d:%d" % (wp.road_id, wp.section_id, wp.lane_id))
        if lid is None:
            unmatched += 1
            continue
        if not seq or seq[-1] != lid:
            seq.append(lid)
            opts_between.append([])
        opts_between[-1].append(opt)
    seq, opts_between, n_sibling = drop_sibling_hops(seq, opts_between, town.following)
    # options seen after reaching seq[i] (up to seq[i+1]) belong to pair i
    pairs = classify_pairs(seq, opts_between[:-1] if opts_between else [], town.following)
    ev = merge_events(stop_events(poly, seq, town.sig))
    length = float(np.sum(np.linalg.norm(np.diff(poly, axis=0), axis=1))) if len(poly) > 1 else 0.0
    return {
        "id": route["id"], "town": route["town"], "scenarios": route["scenarios"],
        "length_m": round(length, 1), "dense_points": len(dense), "unmatched_points": unmatched,
        "lanelets": seq,
        "pairs": {k: pairs.count(k) for k in ("following", "lane_change", "gap")},
        "sibling_hops_dropped": n_sibling,
        "traffic_lights": sum(e[1] == "TRAFFIC_LIGHT" for e in ev),
        "stop_signs": sum(e[1] == "STOP_SIGN" for e in ev),
        "events": [{"s": round(e[0], 1), "kind": e[1], "signal_id": e[2], "lanelet": e[3]} for e in ev],
        "speed_limits_kmh": sorted({round(lm.speed_limit_mps(town.rules, town.lmap.laneletLayer[l]) * 3.6)
                                    for l in seq}),
    }


def select(rows, n, per_town):
    ok = [r for r in rows if r["pairs"]["gap"] == 0 and r["unmatched_points"] == 0
          and (r["traffic_lights"] + r["stop_signs"]) > 0]
    for r in ok:
        r["events_per_km"] = (r["traffic_lights"] + r["stop_signs"]) / max(r["length_m"] / 1000.0, 1e-3)
    ok.sort(key=lambda r: (-r["events_per_km"], r["length_m"]))
    stop = [r for r in ok if r["stop_signs"] > 0]
    light = [r for r in ok if r["stop_signs"] == 0]
    out, towns = [], {}
    queues = [stop, light]
    k = 0
    while len(out) < n and (stop or light):
        q = queues[k % 2] if queues[k % 2] else queues[(k + 1) % 2]
        k += 1
        while q:
            r = q.pop(0)
            if towns.get(r["town"], 0) < per_town:
                towns[r["town"]] = towns.get(r["town"], 0) + 1
                out.append(r)
                break
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--routes", required=True)
    ap.add_argument("--maps", default="/workspace/external/lanelet2_maps")
    ap.add_argument("--carla-root", default="/opt/carla")
    ap.add_argument("--hop", type=float, default=1.0, help="GlobalRoutePlanner resolution [m] (leaderboard: 1.0)")
    ap.add_argument("--town", action="append", default=[], help="only these towns")
    ap.add_argument("--out", required=True)
    ap.add_argument("--select", type=int, default=0)
    ap.add_argument("--per-town", type=int, default=3)
    ap.add_argument("--select-out")
    a = ap.parse_args(argv)

    routes = parse_routes(a.routes)
    if a.town:
        routes = [r for r in routes if r["town"] in a.town]
    rows = []
    t0 = time.time()
    for name in sorted({r["town"] for r in routes}):   # one town in memory at a time
        town = Town(name, a.maps, a.carla_root, a.hop)
        for r in [r for r in routes if r["town"] == name]:
            rows.append(analyse_route(r, town))
        print(f"{name}: {sum(r['town'] == name for r in rows)} routes ({time.time() - t0:.0f} s)", flush=True)
    rows.sort(key=lambda r: int(r["id"]) if r["id"].isdigit() else r["id"])
    out = {"routes_xml": os.path.basename(a.routes), "maps": a.maps, "hop_m": a.hop, "rows": rows,
           "totals": {"routes": len(rows),
                      "with_gap": sum(r["pairs"]["gap"] > 0 for r in rows),
                      "with_unmatched": sum(r["unmatched_points"] > 0 for r in rows),
                      "with_traffic_light": sum(r["traffic_lights"] > 0 for r in rows),
                      "with_stop_sign": sum(r["stop_signs"] > 0 for r in rows)}}
    if a.select:
        sel = select(rows, a.select, a.per_town)
        out["selection"] = {"n": a.select, "per_town": a.per_town,
                            "rule": "no gap, no unmatched point, >=1 stop line; by events/km then length; "
                                    "alternate stop-sign / light-only; <= per_town per town",
                            "ids": [r["id"] for r in sel]}
        if a.select_out:
            with open(a.select_out, "w") as f:
                f.write("# Bench2Drive-220 route ids chosen by src/tools_cosim/lanelet2_routes.py --select %d "
                        "(Lanelet2 maps, see docs/c4_traffic_rules.md)\n" % a.select)
                for r in sel:
                    f.write("%s  # %s %.0f m TL=%d STOP=%d %s\n" % (r["id"], r["town"], r["length_m"],
                                                                  r["traffic_lights"], r["stop_signs"],
                                                                  ",".join(r["scenarios"])))
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out["totals"]), json.dumps(out.get("selection", {}).get("ids", [])))


if __name__ == "__main__":
    main()
