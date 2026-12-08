"""Stop areas and speed limits applied to an ego-frame plan by re-timing it (behavior_velocity-like).

Frame: ego, X forward / Y left [m] (the control side's frame, AGENTS.md). A plan is (M+1, 2) points
at a fixed time step dt, origin first (docs/plan_npz_spec.md).

How a constraint is applied: the path (the shape of the plan) is kept and only the timing along it
changes. The speed along the path is capped by
    v_cap(s) = min(v_max, sqrt(2 * a_brake * max(0, s_stop - s)))
so the vehicle comes to rest at s_stop (a margin before the stop area) and never exceeds the speed
limit. The re-timed plan is again M+1 points at dt, so every consumer (PID, LQR, acados, the
offline rollout) gets a constrained plan without changes on its side. The NMPC can add hard bounds
from the same numbers (speed_cap, stop distance), see first_stop.

Python 3.8, numpy only.
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np


class StopArea:
    """A region the vehicle must not enter while `active` (a stop line's area, red light, stop sign).

    polygon : (K, 2) vertices in the ego frame [X forward, Y left], any orientation.
    kind    : free text from the provider (e.g. "TRAFFIC_LIGHT", "STOP_SIGN"), kept for reports.
    """

    def __init__(self, polygon, kind: str = "", active: bool = True):
        poly = np.asarray(polygon, dtype=np.float64).reshape(-1, 2)
        if len(poly) < 3:
            raise ValueError("a stop area needs at least 3 vertices")
        self.polygon = poly
        self.kind = kind
        self.active = bool(active)

    def contains(self, p) -> bool:
        """Point in polygon (even-odd rule; boundary counts as inside within 1e-9)."""
        x, y = float(p[0]), float(p[1])
        poly = self.polygon
        inside = False
        j = len(poly) - 1
        for i in range(len(poly)):
            xi, yi = poly[i]
            xj, yj = poly[j]
            if _on_segment(x, y, xi, yi, xj, yj):
                return True
            if (yi > y) != (yj > y):
                xc = xi + (y - yi) * (xj - xi) / (yj - yi)
                if x < xc:
                    inside = not inside
            j = i
        return inside

    def entry_along(self, a, b) -> Optional[float]:
        """Fraction t in [0, 1] where segment a->b first touches the area, or None."""
        a = np.asarray(a, dtype=np.float64)
        b = np.asarray(b, dtype=np.float64)
        if self.contains(a):
            return 0.0
        best = None
        poly = self.polygon
        for i in range(len(poly)):
            t = _seg_intersect(a, b, poly[i - 1], poly[i])
            if t is not None and (best is None or t < best):
                best = t
        return best


def _on_segment(x, y, x1, y1, x2, y2, eps=1e-9) -> bool:
    cross = (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1)
    if abs(cross) > eps:
        return False
    return min(x1, x2) - eps <= x <= max(x1, x2) + eps and min(y1, y2) - eps <= y <= max(y1, y2) + eps


def _seg_intersect(a, b, c, d) -> Optional[float]:
    """Parameter t on a->b of the intersection with segment c-d (None if they do not meet)."""
    r = b - a
    s = d - c
    den = r[0] * s[1] - r[1] * s[0]
    qp = c - a
    if abs(den) < 1e-12:
        return None                                   # parallel (collinear touching is caught by contains)
    t = (qp[0] * s[1] - qp[1] * s[0]) / den
    u = (qp[0] * r[1] - qp[1] * r[0]) / den
    if -1e-12 <= t <= 1 + 1e-12 and -1e-12 <= u <= 1 + 1e-12:
        return float(min(max(t, 0.0), 1.0))
    return None


def arc_length(pts) -> np.ndarray:
    """Cumulative distance along the polyline, starting at 0 (len = len(pts))."""
    p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    return np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])


def first_stop(pts, areas: Sequence[StopArea], margin: float = 1.0) -> Tuple[Optional[float], Optional[StopArea]]:
    """Arc length where the vehicle must be at rest (margin before the first active area the path
    enters), and that area. (None, None) if the path enters none.

    An area that already contains the origin is ignored: the vehicle is past its line (or on it),
    so stopping there is no longer meaningful.
    """
    p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    s = arc_length(p)
    best_s, best_a = None, None
    for area in areas:
        if not area.active or area.contains(p[0]):
            continue
        for i in range(len(p) - 1):
            t = area.entry_along(p[i], p[i + 1])
            if t is not None:
                se = s[i] + t * (s[i + 1] - s[i])
                if best_s is None or se < best_s:
                    best_s, best_a = se, area
                break
    if best_s is None:
        return None, None
    return max(0.0, best_s - margin), best_a


def speed_cap(s, s_stop: Optional[float], v_max: Optional[float], a_brake: float):
    """v_cap(s) = min(v_max, sqrt(2 a_brake (s_stop - s)^+)); inf when there is no constraint."""
    s = np.asarray(s, dtype=np.float64)
    cap = np.full(s.shape, np.inf)
    if v_max is not None:
        cap = np.minimum(cap, float(v_max))
    if s_stop is not None:
        cap = np.minimum(cap, np.sqrt(2.0 * a_brake * np.maximum(0.0, s_stop - s)))
    return cap


def retime_plan(pts, dt: float, s_stop: Optional[float] = None,
                v_max: Optional[float] = None, a_brake: float = 3.0, substeps: int = 20) -> np.ndarray:
    """The same path, re-timed so the speed never exceeds speed_cap (see the module docstring).

    The plan's own speed (distance between its points / dt) stays the upper limit, so an
    unconstrained call returns the plan unchanged. The cap is not checked against the current
    speed: if the stop is closer than a_brake allows, the plan asks for a harder stop than a_brake
    and the controller's acceleration bounds decide what happens.
    """
    p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    if s_stop is None and v_max is None:
        return p.copy()
    s = arc_length(p)
    M = len(p) - 1
    v_seg = np.diff(s) / dt                              # the plan's speed on each segment

    def v_plan(sq):
        k = np.clip(np.searchsorted(s, sq, side="right") - 1, 0, M - 1)
        return v_seg[k]

    h = dt / substeps
    sq = 0.0
    out_s = [0.0]
    for _ in range(M):
        for _ in range(substeps):
            v = min(float(v_plan(sq)), float(speed_cap(sq, s_stop, v_max, a_brake)))
            sq = min(sq + v * h, s[-1])
        out_s.append(sq)
    out_s = np.asarray(out_s)
    if s_stop is not None:
        out_s = np.minimum(out_s, s_stop)
    return np.column_stack([np.interp(out_s, s, p[:, 0]), np.interp(out_s, s, p[:, 1])])


def apply_constraints(pts, dt: float, areas: Sequence[StopArea] = (),
                      v_max: Optional[float] = None, margin: float = 1.0, a_brake: float = 3.0):
    """first_stop + retime_plan. Returns (constrained plan, info dict)."""
    s_stop, area = first_stop(pts, areas, margin)
    out = retime_plan(pts, dt, s_stop, v_max, a_brake)
    info = {"s_stop": s_stop, "stop_kind": area.kind if area is not None else None,
            "v_max": v_max, "constrained": s_stop is not None or v_max is not None}
    return out, info
