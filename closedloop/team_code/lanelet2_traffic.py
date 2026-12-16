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
the stop only this close; default 3.9 with "actor" geometry (just inside RunningStopTest's 4 m around
the trigger centre, so standing at the spawn point 6 m away does not count), 6.0 with "lanelet2".
It was 3.5 until 2026-12-15: the B2D PID brakes once the plan asks for < 0.4 m/s, so the ego
creeps to a halt ~1.6 m before the stop point (2.0 m margin) = 3.6 m from the line, and on route
27529 the sign stayed active for the rest of the route although RunningStopTest had counted the stop.

Stop signs are ignored while the ego drives against the lane it is matched to (heading . lane
direction < -0.17, as in RunningStopTest): on route 3905 acados cut the turn into the oncoming lane
and was held by that lane's sign until the route ended (2026-12-16). Ticks: counts.stop_sign_oncoming.

Restart (B2D_TRAFFIC_RESTART=1, default off): after a stop sign is released, uniad_tiny sometimes
keeps planning all-zero waypoints and never drives off (route 2416, 2026-12-11). restart_plan()
then returns a plan along the leaderboard's dense route (lane centres ~1 m apart, handed over by
ADAgentMixin through set_route()). More than 3 m off the route, or without one, it follows the
Lanelet2 centre line from the ego's lanelet, at each branch the successor closest to the route (no
route: to the target point). Lanelets alone took the wrong turn on route 27529 (2026-12-16): the
target was a few metres ahead, and inside a junction the ego's lanelet is ambiguous. The plan runs at B2D_TRAFFIC_RESTART_V m/s (default 2), used instead of the agent's
plan while the agent's plan is shorter than 1 m, for at most B2D_TRAFFIC_RESTART_DIST m (default
10) / B2D_TRAFFIC_RESTART_S s (default 20) after the release. It is still constrained like any plan
(lights, next stop sign). It does not see other road users: the zero plan may have been the agent
yielding. Counted in stats()["counts"]["restart"] (ticks) / ["restart_events"].

Approach (B2D_TRAFFIC_APPROACH=1, default off): uniad_tiny can also come to rest short of the latch
radius (route 27529, 2026-12-16: 7.4 m before the line), where the sign is never released and the
restart never begins. Once the ego has stood still for 1 s with an active stop sign between
stop_near and B2D_TRAFFIC_APPROACH_RANGE m (default 25) ahead, restart_plan() returns the same
lane-following plan at B2D_TRAFFIC_APPROACH_V m/s (default 1) while the agent's plan is shorter than
1 m, for at most B2D_TRAFFIC_APPROACH_S s (default 30) per sign. The stop itself stays constrained.
1 m/s, not 2: the PID brakes when the points after the first span < 1 m, i.e. 4.0 m from the line
at 2 m/s (outside the latch) but 3.5 m at 1 m/s. Like the restart it does not see other road users.
Counted in ["approach"] (ticks) / ["approach_events"].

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
from adenv.traffic.rules import arc_length
from adenv.traffic.runtime import (StopSignLatch, b2d_to_mpc, constrain_b2d_plan, extend_straight,
                                   mpc_to_b2d, stop_area, world_to_ego)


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
                 stop_near: Optional[float] = None, restart: bool = False,
                 restart_v: float = 2.0, restart_dist: float = 10.0, restart_s: float = 20.0,
                 restart_min_plan: float = 1.0, approach: bool = False, approach_v: float = 1.0,
                 approach_range: float = 25.0, approach_s: float = 30.0, approach_wait: float = 1.0):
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
                       "errors": 0, "start_ignored": 0, "start_deferred": 0,
                       "stop_sign_oncoming": 0}
        if restart:
            self.counts.update(restart=0, restart_events=0)
        if approach:
            self.counts.update(approach=0, approach_events=0)
        self.geom_offsets: Dict[str, float] = {}
        self.cleared_stops: List[str] = []
        self.load_s = None
        self.start_ignore = start_ignore
        self.start_ignored: Optional[set] = None      # lights near the spawn point (first tick)
        self.start_deferred: set = set()              # stop signs near the spawn point
        self.start_deferred_done: List[str] = []      # ... once the ego has moved start_defer m
        self.start_defer = start_defer
        self._spawn_xy = None
        self.stop_near = stop_near if stop_near is not None else (3.9 if geom == "actor" else 6.0)
        self.restart = restart
        self.restart_v, self.restart_dist, self.restart_s = restart_v, restart_dist, restart_s
        self.restart_min_plan = restart_min_plan
        self._restart_from = None                     # (ego xy at the release, seconds since)
        self.approach = approach
        self.approach_v, self.approach_range = approach_v, approach_range
        self.approach_s, self.approach_wait = approach_s, approach_wait
        self._approaching = False
        self._still_s = 0.0                           # standing still before an active stop sign
        self._approach_used: Dict[str, float] = {}    # seconds of approach per stop sign
        self.assist: Optional[str] = None             # what the last restart_plan() returned
        self.route: Optional[np.ndarray] = None       # dense route (n, 2), map frame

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
        self._centre: Dict[int, np.ndarray] = {}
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
        # driving against the lane the ego is matched to (in the oncoming lane): its stop signs are
        # not the ego's. Same test as the leaderboard's RunningStopTest (100 deg).
        lane = wp.transform.get_forward_vector()
        if math.cos(yaw) * lane.x - math.sin(yaw) * lane.y < -0.17:
            oncoming = [k for k in cands if k[0] == "STOP_SIGN"]
            self.counts["stop_sign_oncoming"] += int(bool(oncoming))
            for k in oncoming:
                cands.pop(k)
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
        waiting = None                                    # nearest active stop sign: (id, distance)
        for g in groups:
            gid = "+".join(sorted(s for _, s, _ in g))
            x0, _, line0 = g[0]
            active = self.latch.active(gid, max(0.0, x0), v, self.dt)
            areas.append(stop_area(line0, "STOP_SIGN", active))
            if active and waiting is None:
                waiting = (gid, x0)
        if self.approach:
            self._update_approach(waiting, v)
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
        cleared = self.latch.cleared()
        if self.restart:
            if set(cleared) - set(self.cleared_stops):            # a stop sign was just released
                self._restart_from = [ego_xy.copy(), 0.0]
                self.counts["restart_events"] += 1
            elif self._restart_from is not None:
                self._restart_from[1] += self.dt
                if (self._restart_from[1] > self.restart_s
                        or np.linalg.norm(ego_xy - self._restart_from[0]) > self.restart_dist):
                    self._restart_from = None
        self.cleared_stops = cleared
        info.update({"lanelet": lid, "n_lines": len(cands), "n_tl_active": n_tl_active})
        return out, info

    # ------------------------------------------------------------------ approach / restart
    def _update_approach(self, waiting, v: float) -> None:
        """waiting: (id, distance) of the nearest active stop sign, or None."""
        # once begun it goes on inside stop_near until the sign is released: the PID halts ~3.5 m
        # from the line, clear of the 4 m limit, instead of right at the edge of the latch
        nearest = -1.0 if self._approaching else self.stop_near
        if waiting is None or not nearest < waiting[1] <= self.approach_range:
            self._approaching, self._still_s = False, 0.0
            return
        gid = waiting[0]
        if self._approaching:
            self._approach_used[gid] = self._approach_used.get(gid, 0.0) + self.dt
        else:
            self._still_s = self._still_s + self.dt if v < self.latch.v_stop else 0.0
        if self._approach_used.get(gid, 0.0) > self.approach_s:
            self._approaching = False
        elif not self._approaching and self._still_s >= self.approach_wait - 1e-9:
            self._approaching = True
            self.counts["approach_events"] += 1

    def _centreline(self, lid: int) -> np.ndarray:
        if lid not in self._centre:
            self._centre[lid] = np.array([[p.x, p.y] for p in self.lmap.laneletLayer[lid].centerline])
        return self._centre[lid]

    def set_route(self, plan) -> None:
        """plan: the leaderboard's dense route [(carla.Transform, RoadOption), ...], ~1 m apart."""
        if not plan:
            self.route = None
            return
        p = np.array([_rh(tf.location) for tf, _ in plan])
        keep = np.r_[True, np.linalg.norm(np.diff(p, axis=0), axis=1) > 1e-3]     # joints come twice
        self.route = p[keep] if keep.sum() > 1 else None

    @staticmethod
    def _project(path: np.ndarray, ego_xy: np.ndarray, heading=None) -> Tuple[float, float]:
        """(arc length, distance) of the ego's nearest point on the path; with `heading` (unit
        vector) only segments that run the ego's way count (a route may cross or pass itself)."""
        a, ab = path[:-1], np.diff(path, axis=0)
        t = np.clip(np.einsum("ij,ij->i", ego_xy - a, ab) / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-12), 0.0, 1.0)
        dist = np.linalg.norm(a + t[:, None] * ab - ego_xy, axis=1)
        if heading is not None:
            dist = np.where(ab @ heading > 0.0, dist, np.inf)
        k = int(np.argmin(dist))
        return float(arc_length(path)[k] + t[k] * np.linalg.norm(ab[k])), float(dist[k])

    def _route_path(self, lid: int, goal_xy: np.ndarray, length: float) -> np.ndarray:
        """Centre line from the start of `lid` on, at least `length` m past its start; at a branch
        the successor with the smallest mean distance to the route (no route: the one whose centre
        line ends closest to goal_xy, map frame)."""
        def off_route(n):
            c = self._centreline(n)
            if self.route is None:
                return float(np.linalg.norm(c[-1] - goal_xy))
            return float(np.linalg.norm(c[:, None] - self.route[None], axis=2).min(axis=1).mean())
        pts = [self._centreline(lid)]
        total = float(np.sum(np.hypot(*np.diff(pts[0], axis=0).T)))
        cur, seen = lid, {lid}
        while total < length:
            nxt = [n for n in self._following(cur) if n not in seen]
            if not nxt:
                break
            cur = min(nxt, key=off_route)
            seen.add(cur)
            c = self._centreline(cur)
            pts.append(c[1:] if np.linalg.norm(c[0] - pts[-1][-1]) < 0.5 else c)
            total += float(np.sum(np.hypot(*np.diff(c, axis=0).T)))
        return np.vstack(pts)

    def restart_plan(self, waypoints_b2d, target_b2d, wp_dt: float):
        """A plan (M, 2) [x right, y forward] along the lane at restart_v (after a stop sign) or
        approach_v (short of one), or None: see the module docstring. Uses the state of the previous
        constrain() call; self.assist says which one it was."""
        self.assist = None
        if self._approaching:
            kind, v_lane = "approach", self.approach_v
        elif self.restart and self._restart_from is not None:
            kind, v_lane = "restart", self.restart_v
        else:
            return None
        wp = np.asarray(waypoints_b2d, dtype=np.float64).reshape(-1, 2)
        if float(np.linalg.norm(wp[-1])) >= self.restart_min_plan:
            return None
        import carla
        hero = self._ensure_town().get_hero_actor()
        tf = hero.get_transform()
        ego_xy = _rh(tf.location)
        yaw = -math.radians(tf.rotation.yaw)
        c, s = math.cos(yaw), math.sin(yaw)
        ds = v_lane * wp_dt * np.arange(1, len(wp) + 1)
        path, s0 = None, 0.0
        if self.route is not None:
            s0, off = self._project(self.route, ego_xy, np.array([c, s]))
            path = self.route if off <= 3.0 else None
        if path is None:                                  # no route here: the ego's lane
            cwp = self.cmap.get_waypoint(tf.location, project_to_road=True, lane_type=carla.LaneType.Driving)
            lid = self.k2l.get("%d:%d:%d" % (cwp.road_id, cwp.section_id, cwp.lane_id)) if cwp is not None else None
            if lid is None:
                return None
            tx, ty = b2d_to_mpc(np.asarray(target_b2d, dtype=np.float64).reshape(1, 2))[0]
            goal = ego_xy + np.array([c * tx - s * ty, s * tx + c * ty])
            path = self._route_path(lid, goal, ds[-1] + self.length.get(lid, 0.0) + 5.0)
            s0, _ = self._project(path, ego_xy)
        path = extend_straight(path, max(0.0, s0 + ds[-1] - arc_length(path)[-1]) + 1.0)
        sarc = arc_length(path)
        q = np.column_stack([np.interp(s0 + ds, sarc, path[:, 0]), np.interp(s0 + ds, sarc, path[:, 1])])
        self.counts[kind] += 1
        self.assist = kind
        return mpc_to_b2d(world_to_ego(q, ego_xy, yaw))

    def stats(self) -> dict:
        return {"town": self._town, "geom": self.geom, "margins": self.margins,
                "a_brake": self.a_brake, "speed_limit": self.speed_limit,
                "map_load_s": self.load_s, "counts": dict(self.counts),
                "geom_offsets_m": dict(self.geom_offsets),
                "start_ignore": self.start_ignore,
                "start_ignored": sorted("%s:%s" % k for k in (self.start_ignored or ())),
                "start_deferred": self.start_deferred_done + sorted("%s:%s" % k for k in self.start_deferred),
                "start_defer": self.start_defer, "lookahead": self.lookahead,
                "stop_near": self.stop_near, "restart": self.restart,
                "restart_v": self.restart_v, "restart_dist": self.restart_dist,
                "restart_s": self.restart_s, "restart_min_plan": self.restart_min_plan,
                "approach": self.approach, "approach_v": self.approach_v,
                "approach_range": self.approach_range, "approach_s": self.approach_s,
                "approach_wait": self.approach_wait,
                "route_points": 0 if self.route is None else len(self.route),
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
        restart=env("B2D_TRAFFIC_RESTART", "0") == "1",
        restart_v=float(env("B2D_TRAFFIC_RESTART_V", "2.0")),
        restart_dist=float(env("B2D_TRAFFIC_RESTART_DIST", "10")),
        restart_s=float(env("B2D_TRAFFIC_RESTART_S", "20")),
        approach=env("B2D_TRAFFIC_APPROACH", "0") == "1",
        approach_v=float(env("B2D_TRAFFIC_APPROACH_V", "1.0")),
        approach_range=float(env("B2D_TRAFFIC_APPROACH_RANGE", "25")),
        approach_s=float(env("B2D_TRAFFIC_APPROACH_S", "30")),
    )
