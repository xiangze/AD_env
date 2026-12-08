"""Closed-loop side of the traffic constraints: stop lines in the ego frame -> constrained B2D plan.

The map side (which stop lines and speed limits apply, from Lanelet2) and the simulator side (light
states, the ego pose) live in closedloop/team_code/lanelet2_traffic.py. This module is the part in
between that needs only numpy, so it is tested on the host:

- world_to_ego: map-frame points ("carla_rh", lanelet2_map.py) -> ego frame [X forward, Y left]
- stop_area: a stop line (left -> right in the driving direction) -> a StopArea strip beyond it
- constrain_b2d_plan: the agent's plan [x right, y forward] -> the same path re-timed by
  rules.apply_constraints (stop before the first active stop line it reaches, speed limit).
  The path is extended straight ahead for the stop-line search only, so a line just beyond the
  plan's end already slows the plan down (the re-timed plan itself keeps the original path).
- StopSignLatch: a stop sign is active until the ego has stood still near it (Bench2Drive's
  RunningStopTest counts the stop when the speed drops below 0.1 m/s within the sign's area), then
  released until the ego is well past it.

Python 3.8, numpy only.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .rules import StopArea, apply_constraints, arc_length, first_stop


def world_to_ego(points, ego_xy, ego_yaw: float) -> np.ndarray:
    """Map-frame points (..., 2) -> ego frame [X forward, Y left]. ego_yaw: heading in the map
    frame [rad] (counter-clockwise; CARLA yaw in degrees -> -radians(yaw))."""
    p = np.asarray(points, dtype=np.float64) - np.asarray(ego_xy, dtype=np.float64)
    c, s = np.cos(ego_yaw), np.sin(ego_yaw)
    return np.stack([c * p[..., 0] + s * p[..., 1], -s * p[..., 0] + c * p[..., 1]], axis=-1)


def stop_area(line, kind: str = "", active: bool = True, depth: float = 2.0) -> StopArea:
    """Strip from the stop line `depth` m forward. line (2, 2), left -> right in the driving
    direction (any 2-D right-handed frame); forward = the left->right vector turned +90 deg."""
    a, b = np.asarray(line, dtype=np.float64).reshape(2, 2)
    d = b - a
    n = np.linalg.norm(d)
    if n < 1e-6:
        raise ValueError("degenerate stop line")
    fwd = np.array([-d[1], d[0]]) / n
    return StopArea(np.array([a, b, b + depth * fwd, a + depth * fwd]), kind=kind, active=active)


def b2d_to_mpc(p) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64).reshape(-1, 2)
    return np.stack([p[:, 1], -p[:, 0]], axis=1)


def mpc_to_b2d(p) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64).reshape(-1, 2)
    return np.stack([-p[:, 1], p[:, 0]], axis=1)


def extend_straight(pts, length: float) -> np.ndarray:
    """Append one point `length` m beyond the last, along the last segment's direction."""
    p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    if length <= 0 or len(p) < 2:
        return p
    d = p[-1] - p[-2]
    n = np.linalg.norm(d)
    if n < 1e-6:
        return p
    return np.vstack([p, p[-1] + d / n * length])


def constrain_b2d_plan(waypoints_b2d, wp_dt: float, areas: Sequence[StopArea],
                       v_max: Optional[float] = None, margins: Optional[Dict[str, float]] = None,
                       default_margin: float = 3.5, a_brake: float = 3.0,
                       search_extend: float = 40.0) -> Tuple[np.ndarray, dict]:
    """Plan (M, 2) [x right, y forward] at wp_dt, without the origin -> (constrained plan (M, 2),
    info). margins: per StopArea.kind distance kept before the area [m] (default_margin if absent);
    it is measured from the ego reference point, so it includes the front overhang."""
    wp = np.asarray(waypoints_b2d, dtype=np.float64).reshape(-1, 2)
    pts = np.vstack([np.zeros((1, 2)), b2d_to_mpc(wp)])
    margins = margins or {}
    search = extend_straight(pts, search_extend)
    s_stop, area = None, None
    for ar in areas:                         # per-kind margin: the earliest required stop wins
        s, a = first_stop(search, [ar], margins.get(ar.kind, default_margin))
        if s is not None and (s_stop is None or s < s_stop):
            s_stop, area = s, a
    if s_stop is None and v_max is None:
        return wp.copy(), {"s_stop": None, "stop_kind": None, "v_max": None, "constrained": False}
    from .rules import retime_plan
    out = retime_plan(pts, wp_dt, s_stop, v_max, a_brake)
    info = {"s_stop": s_stop, "stop_kind": area.kind if area is not None else None,
            "v_max": v_max, "constrained": True,
            "plan_len": float(arc_length(pts)[-1]), "out_len": float(arc_length(out)[-1])}
    return mpc_to_b2d(out[1:]), info


class StopSignLatch:
    """Per stop sign: active until the ego has been below `v_stop` for `hold` s while within
    `near` m of the sign's stop position; then released until the sign has been off the path for
    `forget` s or is more than `release` m away (the ego has driven past it), then armed again."""

    def __init__(self, v_stop: float = 0.1, hold: float = 0.5, near: float = 6.0,
                 release: float = 30.0, forget: float = 3.0):
        self.v_stop, self.hold, self.near = v_stop, hold, near
        self.release, self.forget = release, forget
        self._still: Dict[str, float] = {}
        self._unseen: Dict[str, float] = {}
        self._done: Dict[str, bool] = {}

    def active(self, sid: str, dist: Optional[float], speed: float, dt: float) -> bool:
        """dist: distance from the ego to this sign's stop position [m] (None if not on the path)."""
        if self._done.get(sid):
            self._unseen[sid] = self._unseen.get(sid, 0.0) + dt if dist is None else 0.0
            if (dist is not None and dist > self.release) or self._unseen[sid] >= self.forget - 1e-9:
                self._done[sid] = False
                self._still[sid] = 0.0
            else:
                return False
        if dist is not None and dist <= self.near and speed < self.v_stop:
            self._still[sid] = self._still.get(sid, 0.0) + dt
            if self._still[sid] >= self.hold - 1e-9:      # dt sums: 10 x 0.05 < 0.5 in floats
                self._done[sid] = True
                self._unseen[sid] = 0.0
                return False
        else:
            self._still[sid] = 0.0
        return True

    def cleared(self) -> List[str]:
        return sorted(k for k, v in self._done.items() if v)
