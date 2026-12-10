"""
lanelet2_traffic.py — traffic rules from the Lanelet2 map, applied to the plan in the closed loop (C4)
====================================================================================================

B2D_TRAFFIC=lanelet2 makes TrajectoryTracker call Lanelet2Traffic.constrain() every tick. It
returns the agent's plan re-timed so that the ego stops before the first active stop line on its
path and keeps the Lanelet2 speed limit; TrajectoryTracker takes throttle/brake from that plan and
steering from the original plan (re-timing shortens the plan, and the PID steers at its first
points).

Where each piece comes from
- the map: external/lanelet2_maps/<Town>.osm + .json, built offline from CARLA's OpenDRIVE by
  src/tools_cosim/carla_lanelet2_map.py (Lanelet2 wheel and commit pinned in external/lock.json)
- which stop lines and limits apply: the ego's lanelet (CARLA lane under the ego -> lanelet via the
  map index) and the lanelets reachable from it on the Lanelet2 routing graph within B2D_TRAFFIC_LOOKAHEAD
  m; their TrafficLight / stop TrafficSign regulatory elements; speed limit = Lanelet2 Germany
  vehicle rules on the ego's lanelet (CARLA speed signs carried forward, see lanelet2_map.py)
- light states: the CARLA traffic-light actor with the element's carla_signal_id (OpenDRIVE id).
  Red is active; yellow is active only if the ego can still stop at B2D_TRAFFIC_ABRAKE.
- stop signs: active until the ego has stood still near the line (StopSignLatch); signs closer
  than 8 m to each other (a sign and its painted stencil) count as one stop.
- geometry (B2D_TRAFFIC_GEOM): "lanelet2" uses the map's stop lines as they are; "actor" (default)
  moves each line along its lane to where Bench2Drive's criteria look: a light's stop waypoints
  (RunningRedLightTest's line) and a stop sign's trigger-volume centre (RunningStopTest). The shift
  per signal is recorded in stats()["geom_offsets_m"], so the map's error is visible either way.

Lines at the start (B2D_TRAFFIC_START_IGNORE, m, default 10; 0 = off): Bench2Drive spawns some
routes right before a light or stop sign, and stopping the ego there before it has moved left
uniad_tiny's plan at standstill for good (stopline10, 2026-12-10: routes 2416, 25968, 25975).
- traffic lights closer than this on the first tick are ignored for the whole route (the
  unconstrained runs drove through them without a red-light infraction);
- stop signs closer than this are deferred until the ego has moved B2D_TRAFFIC_START_DEFER m
  (default 2) from the spawn point, then handled like any stop sign. RunningStopTest still wants
  a stop within 4 m of the sign there (2416, 3904, 3905 were infractions when ignored, 2026-12-11).
Recorded in stats()["start_ignored"] / ["start_deferred"].

Stop-sign latch radius (B2D_TRAFFIC_STOP_NEAR, m from the sign's line): standing still counts as
the stop only this close; default 3.5 with "actor" geometry (inside RunningStopTest's 4 m around the
trigger centre, so standing at the spawn point 6 m away no longer counts), 6.0 with "lanelet2".

Margins (B2D_TRAFFIC_MARGIN_TL / _STOP, m before the line, measured from the ego's reference
point): 3.5 for lights (front bumper ~1 m before the line), 2.0 for stop signs with "actor"
geometry (inside the 4 m RunningStopTest radius of the trigger centre), 3.5 with "lanelet2".

Python 3.8; needs carla, the leaderboard's CarlaDataProvider and lanelet2 (external/site on
PYTHONPATH).
"""
from __future__ import annotations

import math
import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

from adenv.traffic import lanelet2_map as lm
from adenv.traffic.runtime import (StopSignLatch, constrain_b2d_plan, stop_area,
                                   world_to_ego)


def _rh(loc) -> np.ndarray:
    return lm.carla_to_rh([loc.x, loc.y])


def _forward(line) -> np.ndarray:
    d = line[1] - line[0]
    return np.array([-d[1], d[0]]) / max(np.linalg.norm(d), 1e-9)


class Lanelet2Traffic:
    def __init__(self, maps_dir: str, geom: str = "actor", a_brake: float = 3.0,
                 margin_tl: float = 3.5, margin_stop: Optional[float] = None,
                 speed_limit: bool = True, lookahead: float = 60.0, control_dt: float = 0.05,
                 start_ignore: float = 10.0, start_defer: float = 2.0,
                 stop_near: Optional[float] = None):
        if geom not in ("actor", "lanelet2"):
            raise ValueError(f"B2D_TRAFFIC_GEOM must be actor or lanelet2: {geom}")
        self.maps_dir = maps_dir
        self.geom = geom
        self.a_brake = a_brake
        self.margins = {"TRAFFIC_LIGHT": margin_tl,
                        "STOP_SIGN": margin_stop if margin_stop is not None else (2.0 if geom == "actor" else 3.5)}
        self.speed_limit = speed_limit
        self.lookahead = lookahead
        self.dt = control_dt
        self._town = None
        self.counts = {"ticks": 0, "no_lanelet": 0, "constrained": 0, "stop_active": 0,
                       "stop_tl": 0, "stop_sign": 0, "speed_capped": 0, "tl_no_actor": 0,
                       "errors": 0, "start_ignored": 0, "start_deferred": 0}
        self.geom_offsets: Dict[str, float] = {}
        self.cleared_stops: List[str] = []
        self.load_s = None
        self.start_ignore = start_ignore
        self.start_ignored: Optional[set] = None      # lights near the spawn point (first tick)
        self.start_deferred: set = set()              # stop signs near the spawn point
        self.start_deferred_done: List[str] = []      # ... once the ego has moved start_defer m
        self.start_defer = start_defer
        self._spawn_xy = None
        self.stop_near = stop_near if stop_near is not None else (3.5 if geom == "actor" else 6.0)

    # ------------------------------------------------------------------ per town
    def _ensure_town(self):
        from srunner.scenariomanager.carla_data_provider import CarlaDataProvider as CDP
        cmap = CDP.get_map()
        town = cmap.name.split("/")[-1]
        if town == self._town:
            return CDP
        base = town[:-4] if town.endswith("_Opt") else town
        t0 = time.time()
        self.lmap, self.index = lm.load_map(os.path.join(self.maps_dir, base + ".osm"),
                                            os.path.join(self.maps_dir, base + ".json"))
        self.rules = lm.traffic_rules()
        self.graph = lm.routing_graph(self.lmap, self.rules)
        self.load_s = round(time.time() - t0, 2)
        self.cmap = cmap
        self.k2l = self.index["key_to_lanelet"]
        self.length = {int(k): v["length"] for k, v in self.index["lanelets"].items()}
        world = CDP.get_world()
        actors = world.get_actors()
        self.tl = {}
        for a in actors.filter("traffic.traffic_light"):
            try:
                self.tl[str(a.get_opendrive_id())] = a
            except Exception:  # noqa: BLE001
                pass
        self.stop_actors = list(actors.filter("traffic.stop"))
        self._lines: Dict[int, list] = {}
        self._refined: Dict[Tuple[str, str, int], np.ndarray] = {}
        self._follow: Dict[int, list] = {}
        self.latch = StopSignLatch(near=self.stop_near)
        self._town = town
        print(f"[AD_env] Lanelet2Traffic: {base} map loaded in {self.load_s}s "
              f"({len(self.length)} lanelets, {len(self.tl)} light actors, "
              f"{len(self.stop_actors)} stop actors, geom={self.geom})", flush=True)
        return CDP

    def _following(self, lid: int):
        if lid not in self._follow:
            self._follow[lid] = [f.id for f in self.graph.following(self.lmap.laneletLayer[lid])]
        return self._follow[lid]

    def _ahead(self, lid: int) -> List[int]:
        """The ego's lanelet and everything reachable within lookahead (all branches)."""
        out, seen, frontier = [lid], {lid}, [(lid, 0.0)]
        while frontier:
            cur, d = frontier.pop()
            d2 = d + self.length.get(cur, 0.0)
            if d2 > self.lookahead:
                continue
            for nxt in self._following(cur):
                if nxt not in seen:
                    seen.add(nxt)
                    out.append(nxt)
                    frontier.append((nxt, d2))
        return out

    def _stop_lines(self, lid: int):
        if lid not in self._lines:
            self._lines[lid] = lm.stop_lines_of(self.lmap.laneletLayer[lid])
        return self._lines[lid]

    # ------------------------------------------------------------------ geometry
    def _refine(self, kind: str, sid: str, lid: int, line: np.ndarray) -> np.ndarray:
        key = (kind, sid, lid)
        if self.geom != "actor":
            return line
        if key in self._refined:
            return self._refined[key]
        target = None
        if kind == "TRAFFIC_LIGHT":
            tl = self.tl.get(sid)
            if tl is not None:
                mids = [_rh(w.transform.location) for w in tl.get_stop_waypoints()]
                if mids:
                    target = min(mids, key=lambda m: np.linalg.norm(m - line.mean(axis=0)))
        else:
            best = None
            for a in self.stop_actors:
                c = _rh(a.get_transform().transform(a.trigger_volume.location))
                d = np.linalg.norm(c - line.mean(axis=0))
                if best is None or d < best[0]:
                    best = (d, c)
            if best is not None:
                target = best[1]
        out = line
        if target is not None and np.linalg.norm(target - line.mean(axis=0)) < 15.0:
            shift = float(np.dot(target - line.mean(axis=0), _forward(line)))
            out = line + shift * _forward(line)
            self.geom_offsets["%s:%s:%d" % (kind, sid, lid)] = round(shift, 2)
        self._refined[key] = out
        return out

    # ------------------------------------------------------------------ main
    def constrain(self, waypoints_b2d, speed: float, wp_dt: float):
        """Plan (M, 2) [x right, y forward] -> (constrained plan, info)."""
        import carla
        CDP = self._ensure_town()
        self.counts["ticks"] += 1
        hero = CDP.get_hero_actor()
        tf = hero.get_transform()
        ego_xy = _rh(tf.location)
        yaw = -math.radians(tf.rotation.yaw)
        wp = self.cmap.get_waypoint(tf.location, project_to_road=True, lane_type=carla.LaneType.Driving)
        lid = self.k2l.get("%d:%d:%d" % (wp.road_id, wp.section_id, wp.lane_id)) if wp is not None else None
        if lid is None:
            self.counts["no_lanelet"] += 1
            return np.asarray(waypoints_b2d, dtype=np.float64), {"constrained": False, "no_lanelet": True}

        # candidate stop lines in the ego frame, one entry per (kind, signal)
        cands: Dict[Tuple[str, str], Tuple[float, np.ndarray]] = {}
        for l in self._ahead(lid):
            for kind, sid, line in self._stop_lines(l):
                line_rh = self._refine(kind, sid, l, line)
                line_ego = world_to_ego(line_rh, ego_xy, yaw)
                x_mid = float(line_ego[:, 0].mean())
                if x_mid < -1.0:
                    continue                                  # behind the ego
                k = (kind, sid)
                if k not in cands or x_mid < cands[k][0]:
                    cands[k] = (x_mid, line_ego)
        if self.start_ignored is None:                    # first tick on the map: lines at the start
            near = {k for k, (x, _) in cands.items() if self.start_ignore > 0 and x <= self.start_ignore}
            self.start_ignored = {k for k in near if k[0] == "TRAFFIC_LIGHT"}
            self.start_deferred = near - self.start_ignored
            self.counts["start_ignored"] = len(self.start_ignored)
            self.counts["start_deferred"] = len(self.start_deferred)
            self._spawn_xy = ego_xy.copy()
        for k in self.start_ignored:
            cands.pop(k, None)
        if self.start_deferred:
            if float(np.linalg.norm(ego_xy - self._spawn_xy)) < self.start_defer:
                for k in self.start_deferred:
                    cands.pop(k, None)
            else:
                self.start_deferred_done = sorted("%s:%s" % k for k in self.start_deferred)
                self.start_deferred = set()

        # stop signs closer than 8 m to each other form one stop (sign + stencil)
        signs = sorted(((v[0], k[1], v[1]) for k, v in cands.items() if k[0] == "STOP_SIGN"),
                       key=lambda t: t[0])
        groups: List[List] = []
        for x, sid, line in signs:
            if groups and x - groups[-1][0][0] < 8.0:
                groups[-1].append((x, sid, line))
            else:
                groups.append([(x, sid, line)])
        areas = []
        v = float(speed)
        for g in groups:
            gid = "+".join(sorted(s for _, s, _ in g))
            x0, _, line0 = g[0]
            active = self.latch.active(gid, max(0.0, x0), v, self.dt)
            areas.append(stop_area(line0, "STOP_SIGN", active))
        n_tl_active = 0
        for (kind, sid), (x, line) in cands.items():
            if kind != "TRAFFIC_LIGHT":
                continue
            tl = self.tl.get(sid)
            if tl is None:
                self.counts["tl_no_actor"] += 1
                continue
            st = tl.state
            active = st == carla.TrafficLightState.Red
            if st == carla.TrafficLightState.Yellow:
                active = v * v / (2.0 * self.a_brake) <= max(0.0, x - self.margins["TRAFFIC_LIGHT"])
            n_tl_active += int(active)
            areas.append(stop_area(line, "TRAFFIC_LIGHT", active))

        v_max = None
        if self.speed_limit:
            v_max = lm.speed_limit_mps(self.rules, self.lmap.laneletLayer[lid])
        out, info = constrain_b2d_plan(waypoints_b2d, wp_dt, areas, v_max, self.margins,
                                       a_brake=self.a_brake)
        if info.get("constrained"):
            self.counts["constrained"] += 1
            if info.get("s_stop") is not None:
                self.counts["stop_active"] += 1
                self.counts["stop_tl" if info["stop_kind"] == "TRAFFIC_LIGHT" else "stop_sign"] += 1
            elif info.get("out_len", 0.0) < info.get("plan_len", 0.0) - 0.1:
                self.counts["speed_capped"] += 1
        self.cleared_stops = self.latch.cleared()
        info.update({"lanelet": lid, "n_lines": len(cands), "n_tl_active": n_tl_active})
        return out, info

    def stats(self) -> dict:
        return {"town": self._town, "geom": self.geom, "margins": self.margins,
                "a_brake": self.a_brake, "speed_limit": self.speed_limit,
                "map_load_s": self.load_s, "counts": dict(self.counts),
                "geom_offsets_m": dict(self.geom_offsets),
                "start_ignore": self.start_ignore,
                "start_ignored": sorted("%s:%s" % k for k in (self.start_ignored or ())),
                "start_deferred": self.start_deferred_done + sorted("%s:%s" % k for k in self.start_deferred),
                "stop_near": self.stop_near,
                "lanelet2_commit": (self.index or {}).get("meta", {}).get("lanelet2_commit")
                if self._town else None}


def make_traffic_from_env():
    """B2D_TRAFFIC=lanelet2 -> Lanelet2Traffic, anything else (default "off") -> None."""
    env = os.environ.get
    mode = env("B2D_TRAFFIC", "off")
    if mode in ("", "off", "0"):
        return None
    if mode != "lanelet2":
        raise ValueError(f"B2D_TRAFFIC must be off or lanelet2: {mode}")
    ms = env("B2D_TRAFFIC_MARGIN_STOP", "")
    return Lanelet2Traffic(
        maps_dir=env("B2D_LANELET2_MAPS", "/workspace/external/lanelet2_maps"),
        geom=env("B2D_TRAFFIC_GEOM", "actor"),
        a_brake=float(env("B2D_TRAFFIC_ABRAKE", "3.0")),
        margin_tl=float(env("B2D_TRAFFIC_MARGIN_TL", "3.5")),
        margin_stop=float(ms) if ms else None,
        speed_limit=env("B2D_TRAFFIC_SPEED", "1") == "1",
        lookahead=float(env("B2D_TRAFFIC_LOOKAHEAD", "60")),
        start_ignore=float(env("B2D_TRAFFIC_START_IGNORE", "10")),
        start_defer=float(env("B2D_TRAFFIC_START_DEFER", "2")),
        stop_near=float(env("B2D_TRAFFIC_STOP_NEAR")) if env("B2D_TRAFFIC_STOP_NEAR") else None,
    )
