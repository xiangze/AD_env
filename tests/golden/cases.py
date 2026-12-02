"""Input cases for the reference-generation golden tests (TODO.md B3).

Every case is a plan in the control frame [X forward, Y left] [m]:
    pts   (M+1, 2)  the first point is the current position (0, 0)
    dt    spacing of the plan points [s]
    v_now current speed [m/s]
    tf    (optional) horizon to ask for; default is the plan duration dt * M
Each implementation receives the case in its own input format (see impls.py).
"""
from __future__ import annotations

from typing import Dict

import numpy as np

DT = 0.5
N = 20


def _arc(radius: float, speed: float, m: int, dt: float = DT, left: bool = True) -> np.ndarray:
    """Points on a circle through the origin, tangent to +X, at constant speed."""
    s = speed * dt * np.arange(m + 1)
    th = s / radius
    y = radius * (1.0 - np.cos(th))
    return np.stack([radius * np.sin(th), y if left else -y], axis=1)


def _straight(speeds) -> np.ndarray:
    """Straight along +X; speeds[k] is the speed on segment k."""
    x = np.concatenate([[0.0], np.cumsum(np.asarray(speeds, dtype=np.float64) * DT)])
    return np.stack([x, np.zeros_like(x)], axis=1)


def make_cases() -> Dict[str, dict]:
    rng = np.random.default_rng(0)
    cases = {
        # 6 points x 0.5 s (UniAD / VAD / Bench2Drive horizon)
        "straight": dict(pts=_straight([5.0] * 6), v_now=5.0),
        "left_arc": dict(pts=_arc(20.0, 5.0, 6, left=True), v_now=5.0),
        "right_arc": dict(pts=_arc(20.0, 5.0, 6, left=False), v_now=5.0),
        "tight_left_arc": dict(pts=_arc(6.0, 3.0, 6, left=True), v_now=3.0),
        "stopped": dict(pts=np.zeros((7, 2)), v_now=0.0),
        "hard_decel": dict(pts=_straight([8.0, 6.0, 4.0, 2.0, 0.5, 0.0]), v_now=9.0),
        "stop_then_go": dict(pts=_straight([0.0, 0.0, 1.0, 2.0, 3.0, 4.0]), v_now=0.0),
        "few_waypoints": dict(pts=_straight([4.0, 4.0]), v_now=4.0),
        "noisy_left_arc": dict(pts=_arc(15.0, 6.0, 6) + np.vstack([[0.0, 0.0],
                               rng.normal(0.0, 0.1, size=(6, 2))]), v_now=6.0),
        "contains_nan": dict(pts=np.vstack([_straight([5.0] * 3), [[np.nan, np.nan]],
                                            _straight([5.0] * 5)[4:]]), v_now=5.0),
        # turn left, then stop for the last 3 segments (heading is undefined while stopped)
        "arc_then_stop": dict(pts=np.vstack([_arc(5.0, 4.0, 3), np.repeat(_arc(5.0, 4.0, 3)[-1:], 3, axis=0)]),
                              v_now=4.0),
        # left turn past 180 deg (heading crosses +pi)
        "u_turn": dict(pts=_arc(3.0, 4.0, 6, left=True), v_now=4.0),
        # 2-segment (1 s) plan asked for a 3 s horizon (run_cosim.py default Tf=3.0)
        "horizon_mismatch": dict(pts=_straight([4.0, 4.0]), v_now=4.0, tf=3.0),
    }
    for c in cases.values():
        c["pts"] = np.asarray(c["pts"], dtype=np.float64)
        c["dt"] = DT
    return cases
