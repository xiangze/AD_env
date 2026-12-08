"""Lanelet2 maps of the CARLA towns: built from lane centre lines + signals, saved as OSM + a JSON index.

Frame ("carla_rh"): x = CARLA x, y = -CARLA y [m]. CARLA's world frame is left-handed (y to the
right); Lanelet2 assumes a right-handed frame (left bound on the left of the driving direction), so
y is flipped once here and everywhere a CARLA position enters or leaves the map. The OSM file is
written with a LocalCartesianProjector at Origin(0, 0); load it with the same projector
(load_map does).

What goes into the map
- one lanelet per CARLA driving-lane segment (a get_topology() edge), bounds = centre line
  -/+ half the lane width. Joints between segments share their end points (end points of segments
  whose centre lines meet within `joint_tol` and point the same way are merged), so the Lanelet2
  routing graph sees the CARLA lane connections as `following` relations. Adjacent lanes do not
  share bounds, so the graph has no lane-change edges (routes report lane changes separately).
- lanelet attributes: type=lanelet, subtype=road, one_way=yes, carla_keys ("road:section:lane;..."
  of the CARLA lanes the segment covers), carla_junction, and either speed_limit [km/h] (from a
  CARLA speed sign, carried forward along successors until the next sign, like a CARLA vehicle's
  speed limit) with location=urban, or no speed_limit with location=nonurban.
- traffic lights: a TrafficLight regulatory element per (signal, lane) with the stop line across
  that lane; attribute carla_signal_id = the OpenDRIVE signal id (= the CARLA landmark id; the
  traffic light actor is found from it at run time, its state is not in the map).
- stop signs: a TrafficSign (type de206, the same StVO code OpenDRIVE uses) per (signal, lane)
  with the stop line as its ref line; same carla_signal_id attribute.

The geometry (lane sampling, stop line placement) comes from the caller (tools_cosim/
carla_lanelet2_map.py reads CARLA's OpenDRIVE); this module only needs numpy and lanelet2, so it is
testable on synthetic lanes.

Python 3.8, numpy 1.x. lanelet2 is imported lazily (wheel pinned in external/lock.json).
"""
from __future__ import annotations

import json
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

FRAME = "carla_rh"
FORMAT_VERSION = 1


def carla_to_rh(xy):
    """CARLA world (x, y) -> map frame (x, -y). Works on (..., 2) arrays."""
    p = np.asarray(xy, dtype=np.float64).copy()
    p[..., 1] *= -1.0
    return p


rh_to_carla = carla_to_rh   # the flip is its own inverse


def key_str(key) -> str:
    return "%d:%d:%d" % tuple(int(k) for k in key)


class LaneSpec:
    """One lane segment. center (N>=2, 2) and width (N,) in the map frame, ordered along the
    driving direction. keys: the CARLA (road, section, lane) ids the segment covers."""

    def __init__(self, keys, center, width, junction: bool = False):
        self.keys = [tuple(int(v) for v in k) for k in keys]
        self.center = np.asarray(center, dtype=np.float64).reshape(-1, 2)
        self.width = np.broadcast_to(np.asarray(width, dtype=np.float64), (len(self.center),)).copy()
        self.junction = bool(junction)
        if len(self.center) < 2:
            raise ValueError("a lane segment needs at least 2 centre points")

    def headings(self) -> np.ndarray:
        d = np.diff(self.center, axis=0)
        h = np.arctan2(d[:, 1], d[:, 0])
        return np.concatenate([h, h[-1:]])

    def bounds(self) -> Tuple[np.ndarray, np.ndarray]:
        """(left, right) polylines: centre +/- half width along the left normal."""
        h = self.headings()
        # heading at a point: mean direction of the adjacent segments (smooth corners)
        d = np.diff(self.center, axis=0)
        t = np.zeros_like(self.center)
        t[:-1] += d
        t[1:] += d
        n = np.linalg.norm(t, axis=1, keepdims=True)
        t = np.where(n > 1e-9, t / np.maximum(n, 1e-9), np.column_stack([np.cos(h), np.sin(h)]))
        left_n = np.column_stack([-t[:, 1], t[:, 0]])
        half = (self.width / 2.0)[:, None]
        return self.center + half * left_n, self.center - half * left_n


class SignalSpec:
    """A stop line on one lane. kind: TRAFFIC_LIGHT or STOP_SIGN. stop_line (2, 2) in the map
    frame, ordered left -> right seen in the driving direction. sign_xy: where the sign/light
    stands (for the light/sign line string)."""

    def __init__(self, kind: str, signal_id: str, key, stop_line, sign_xy=None):
        if kind not in ("TRAFFIC_LIGHT", "STOP_SIGN"):
            raise ValueError(kind)
        self.kind = kind
        self.signal_id = str(signal_id)
        self.key = tuple(int(v) for v in key)
        self.stop_line = np.asarray(stop_line, dtype=np.float64).reshape(2, 2)
        self.sign_xy = (np.asarray(sign_xy, dtype=np.float64).reshape(2) if sign_xy is not None
                        else self.stop_line.mean(axis=0))


def merge_joints(lanes: Sequence[LaneSpec], joint_tol: float = 0.3, max_angle: float = np.pi / 3):
    """Groups of segment ends that meet: (lane index, 'start'|'end') -> group id, plus the
    successor lists implied by the groups (end of i meets start of j)."""
    ends = []                                # (lane idx, which, xy, heading)
    for i, ln in enumerate(lanes):
        h = ln.headings()
        ends.append((i, "start", ln.center[0], h[0]))
        ends.append((i, "end", ln.center[-1], h[-1]))
    parent = list(range(len(ends)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    # grid hash for neighbours within joint_tol
    cell = max(joint_tol, 1e-3)
    grid: Dict[Tuple[int, int], List[int]] = {}
    for k, (_, _, xy, _) in enumerate(ends):
        grid.setdefault((int(np.floor(xy[0] / cell)), int(np.floor(xy[1] / cell))), []).append(k)
    for k, (_, _, xy, hk) in enumerate(ends):
        cx, cy = int(np.floor(xy[0] / cell)), int(np.floor(xy[1] / cell))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for m in grid.get((cx + dx, cy + dy), ()):
                    if m <= k:
                        continue
                    _, _, xm, hm = ends[m]
                    dh = abs((hk - hm + np.pi) % (2 * np.pi) - np.pi)
                    if np.hypot(*(xy - xm)) <= joint_tol and dh <= max_angle:
                        parent[find(m)] = find(k)
    group = {(ends[k][0], ends[k][1]): find(k) for k in range(len(ends))}
    starts_by_group: Dict[int, List[int]] = {}
    for (i, which), g in group.items():
        if which == "start":
            starts_by_group.setdefault(g, []).append(i)
    succ = {i: sorted(j for j in starts_by_group.get(group[(i, "end")], []) if j != i)
            for i in range(len(lanes))}
    return group, succ


def propagate_speed(n: int, succ: Dict[int, List[int]], signed: Dict[int, float],
                    lengths: Sequence[float]) -> Dict[int, Tuple[float, str]]:
    """Speed limit per lane index: signed lanes keep their sign; others get the limit of the
    nearest upstream sign (Dijkstra over lane lengths along successors). Unreached lanes: absent."""
    import heapq
    best: Dict[int, Tuple[float, float, str]] = {}
    heap = []
    for i, v in signed.items():
        best[i] = (0.0, float(v), "sign")
        heapq.heappush(heap, (0.0, i))
    while heap:
        d, i = heapq.heappop(heap)
        if d > best[i][0]:
            continue
        for j in succ.get(i, ()):
            if j in signed:
                continue
            nd = d + float(lengths[i])
            if j not in best or nd < best[j][0]:
                best[j] = (nd, best[i][1], "propagated")
                heapq.heappush(heap, (nd, j))
    return {i: (v, src) for i, (_, v, src) in best.items()}


def _lanelet2():
    import lanelet2  # noqa: F401
    from lanelet2 import core
    return core


def build_map(lanes: Sequence[LaneSpec], signals: Iterable[SignalSpec] = (),
              speeds: Optional[Dict[Tuple[int, int, int], float]] = None,
              joint_tol: float = 0.3, meta: Optional[dict] = None):
    """Returns (lanelet2.core.LaneletMap, index dict). index is JSON-serialisable:
    {"frame", "format", "meta", "lanelets": {id: {"keys": [...], "junction": b}},
     "key_to_lanelet": {"r:s:l": id}, "signals": [{"reg_id", "kind", "signal_id", "lanelet",
     "stop_line": [[x, y], [x, y]]}], "successors": {id: [ids]}, "stats": {...}}"""
    core = _lanelet2()
    lanes = list(lanes)
    group, succ = merge_joints(lanes, joint_tol)
    counter = [0]

    def nid():
        counter[0] += 1
        return counter[0]

    # shared end points per joint group: mean of the members' bound end points
    bnd = [ln.bounds() for ln in lanes]
    acc: Dict[Tuple[int, str], List[np.ndarray]] = {}
    for i in range(len(lanes)):
        left, right = bnd[i]
        acc.setdefault((group[(i, "start")], "L"), []).append(left[0])
        acc.setdefault((group[(i, "start")], "R"), []).append(right[0])
        acc.setdefault((group[(i, "end")], "L"), []).append(left[-1])
        acc.setdefault((group[(i, "end")], "R"), []).append(right[-1])
    joint_pts = {k: core.Point3d(nid(), float(np.mean(v, axis=0)[0]), float(np.mean(v, axis=0)[1]), 0.0)
                 for k, v in acc.items()}

    key_to_idx: Dict[Tuple[int, int, int], int] = {}
    key_collisions = 0
    for i, ln in enumerate(lanes):
        for k in ln.keys:
            if k in key_to_idx:
                key_collisions += 1             # first segment keeps the key
            else:
                key_to_idx[k] = i

    lengths = [float(np.sum(np.linalg.norm(np.diff(ln.center, axis=0), axis=1))) for ln in lanes]
    signed = {}
    for k, v in (speeds or {}).items():
        if tuple(k) in key_to_idx:
            signed[key_to_idx[tuple(k)]] = float(v)
    speed = propagate_speed(len(lanes), succ, signed, lengths)

    lmap = core.LaneletMap()
    lanelets = []
    for i, ln in enumerate(lanes):
        left, right = bnd[i]

        def line(poly, side):
            pts = [joint_pts[(group[(i, "start")], side)]]
            pts += [core.Point3d(nid(), float(x), float(y), 0.0) for x, y in poly[1:-1]]
            pts.append(joint_pts[(group[(i, "end")], side)])
            return core.LineString3d(nid(), pts, core.AttributeMap({"type": "virtual"}))

        attrs = {"type": "lanelet", "subtype": "road", "one_way": "yes",
                 "carla_keys": ";".join(key_str(k) for k in ln.keys),
                 "carla_junction": "yes" if ln.junction else "no"}
        if i in speed:
            attrs["speed_limit"] = "%g" % speed[i][0]
            attrs["speed_limit_source"] = speed[i][1]
            attrs["location"] = "urban"
        else:
            attrs["location"] = "nonurban"
        ll = core.Lanelet(nid(), line(left, "L"), line(right, "R"), core.AttributeMap(attrs))
        lanelets.append(ll)

    sig_index = []
    n_unmatched = 0
    for sg in signals:
        i = key_to_idx.get(sg.key)
        if i is None:
            n_unmatched += 1
            continue
        a, b = sg.stop_line
        stop = core.LineString3d(nid(), [core.Point3d(nid(), float(a[0]), float(a[1]), 0.0),
                                         core.Point3d(nid(), float(b[0]), float(b[1]), 0.0)],
                                 core.AttributeMap({"type": "stop_line"}))
        sx, sy = sg.sign_xy
        attrs = core.AttributeMap({"carla_signal_id": sg.signal_id})
        if sg.kind == "TRAFFIC_LIGHT":
            light = core.LineString3d(nid(), [core.Point3d(nid(), float(sx), float(sy), 0.0),
                                              core.Point3d(nid(), float(sx), float(sy) + 0.3, 0.0)],
                                      core.AttributeMap({"type": "traffic_light"}))
            reg = core.TrafficLight(nid(), attrs, [light], stop)
        else:
            sign = core.LineString3d(nid(), [core.Point3d(nid(), float(sx), float(sy), 0.0),
                                             core.Point3d(nid(), float(sx), float(sy) + 0.3, 0.0)],
                                     core.AttributeMap({"type": "traffic_sign", "subtype": "de206"}))
            reg = core.TrafficSign(nid(), attrs, core.TrafficSignsWithType([sign], "de206"),
                                   core.TrafficSignsWithType([]), [stop], [])
        lanelets[i].addRegulatoryElement(reg)
        sig_index.append({"reg_id": reg.id, "kind": sg.kind, "signal_id": sg.signal_id,
                          "lanelet": lanelets[i].id,
                          "stop_line": [[float(a[0]), float(a[1])], [float(b[0]), float(b[1])]]})
    for ll in lanelets:
        lmap.add(ll)

    index = {
        "frame": FRAME, "format": FORMAT_VERSION, "meta": dict(meta or {}),
        "lanelets": {str(ll.id): {"keys": [key_str(k) for k in ln.keys], "junction": ln.junction,
                                  "length": lengths[i]}
                     for i, (ll, ln) in enumerate(zip(lanelets, lanes))},
        "key_to_lanelet": {key_str(k): lanelets[i].id for k, i in key_to_idx.items()},
        "successors": {str(lanelets[i].id): [lanelets[j].id for j in js] for i, js in succ.items()},
        "signals": sig_index,
        "stats": {"lanelets": len(lanelets),
                  "traffic_lights": sum(s["kind"] == "TRAFFIC_LIGHT" for s in sig_index),
                  "stop_signs": sum(s["kind"] == "STOP_SIGN" for s in sig_index),
                  "signals_unmatched": n_unmatched,
                  "key_collisions": key_collisions,
                  "speed_signed": sum(1 for v in speed.values() if v[1] == "sign"),
                  "speed_propagated": sum(1 for v in speed.values() if v[1] == "propagated"),
                  "joints_with_successor": sum(1 for js in succ.values() if js)},
    }
    return lmap, index


def projector():
    from lanelet2 import io, projection
    return projection.LocalCartesianProjector(io.Origin(0.0, 0.0))


def write_map(lmap, index: dict, osm_path: str, json_path: str) -> None:
    from lanelet2 import io
    io.write(osm_path, lmap, projector())
    with open(json_path, "w") as f:
        json.dump(index, f)


def load_map(osm_path: str, json_path: Optional[str] = None):
    """(LaneletMap, index or None). The index carries the CARLA key lookup and the signal list."""
    from lanelet2 import io
    lmap = io.load(osm_path, projector())
    index = None
    if json_path is not None:
        with open(json_path) as f:
            index = json.load(f)
    return lmap, index


def traffic_rules():
    from lanelet2 import traffic_rules as tr
    return tr.create(tr.Locations.Germany, tr.Participants.Vehicle)


def speed_limit_mps(rules, lanelet) -> float:
    """Speed limit of a lanelet under `rules` in m/s (the Python binding returns km/h)."""
    return float(rules.speedLimit(lanelet).speedLimit) / 3.6


def routing_graph(lmap, rules=None):
    from lanelet2 import routing
    return routing.RoutingGraph(lmap, rules or traffic_rules())


def stop_lines_of(lanelet) -> List[Tuple[str, str, np.ndarray]]:
    """(kind, carla_signal_id, stop line (2, 2)) for the TrafficLight / stop TrafficSign elements of
    a lanelet loaded from the map."""
    from lanelet2 import core
    out = []
    for reg in lanelet.regulatoryElements:
        sid = reg.attributes["carla_signal_id"] if "carla_signal_id" in reg.attributes else ""
        if isinstance(reg, core.TrafficLight):
            line = reg.stopLine
            if line is None:
                continue
            out.append(("TRAFFIC_LIGHT", sid, np.array([[p.x, p.y] for p in line])))
        elif isinstance(reg, core.TrafficSign) and reg.type() == "de206":
            for line in reg.refLines():
                out.append(("STOP_SIGN", sid, np.array([[p.x, p.y] for p in line])))
    return out
