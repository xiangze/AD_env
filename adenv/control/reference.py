"""Reference trajectory for the tracking controllers (acados MPC / LQR), shared by all callers.

Behaviour (decided 2026-12-02, docs/reference_diff.md "決定"):
  - v[0] is overwritten with the current speed.
  - psi is unwrapped (continuous); wrap the error, not the reference.
  - While (almost) stopped, psi keeps the previous heading.
  - Tf is the prediction horizon only. The plan's own timing is its point spacing dt;
    beyond the last point the plan is extrapolated with the last segment's velocity.
  - Non-finite input is rejected (ValueError).

Frame: control frame [X forward, Y left] [m], origin at the current position.
Python 3.8 / numpy 1.x compatible.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

STOP_SPEED = 0.05   # [m/s] below this the heading is undefined and is held


def validate_plan(pts) -> np.ndarray:
    """Return the plan as a float (M+1, 2) array; raise ValueError if it is unusable."""
    p = np.asarray(pts, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 2 or p.shape[0] < 2:
        raise ValueError("plan must be (M+1, 2) with M >= 1, got shape %s" % (p.shape,))
    if not np.all(np.isfinite(p)):
        raise ValueError("plan contains non-finite values (NaN / inf)")
    return p


class PlanCurve:
    """Plan points (M+1, 2) spaced dt [s] apart, as a function of time; extrapolated past the end."""

    def __init__(self, pts, dt_wp: float):
        if not dt_wp > 0:
            raise ValueError("dt_wp must be > 0, got %r" % (dt_wp,))
        self.p = validate_plan(pts)
        self.dt = float(dt_wp)
        self.t = np.arange(len(self.p)) * self.dt
        self.v_last = (self.p[-1] - self.p[-2]) / self.dt

    def pos(self, tq) -> np.ndarray:
        tq = np.asarray(tq, dtype=np.float64)
        x = np.interp(tq, self.t, self.p[:, 0])
        y = np.interp(tq, self.t, self.p[:, 1])
        beyond = tq > self.t[-1]
        if beyond.any():
            dt = tq[beyond] - self.t[-1]
            x[beyond] = self.p[-1, 0] + self.v_last[0] * dt
            y[beyond] = self.p[-1, 1] + self.v_last[1] * dt
        return np.stack([x, y], axis=1)

    def heading_at(self, tq, fallback: float = 0.0) -> np.ndarray:
        h = 1e-2
        tq = np.asarray(tq, dtype=np.float64)
        d = self.pos(tq + h) - self.pos(np.maximum(tq - h, 0.0))
        sp = np.hypot(d[:, 0], d[:, 1])
        psi = np.arctan2(d[:, 1], d[:, 0])
        psi[sp < 1e-4] = fallback
        return psi


def plan_reference(plan, dt_wp: Optional[float], N: int, Tf: float, v_now: Optional[float],
                   t0: float = 0.0, psi_now: float = 0.0) -> np.ndarray:
    """Reference (N+1, 4) [X, Y, psi, v] from time t0 to t0 + Tf.

    plan    PlanCurve, or plan points (M+1, 2) (then dt_wp is required)
    N, Tf   prediction steps and horizon [s] (grid: t0 + linspace(0, Tf, N+1))
    v_now   current speed [m/s]; overwrites v[0] (None: keep the speed from the plan)
    psi_now current heading [rad]; used while stopped at the start and to align the unwrap
    """
    curve = plan if isinstance(plan, PlanCurve) else PlanCurve(plan, dt_wp)
    if not (N >= 1 and Tf > 0):
        raise ValueError("need N >= 1 and Tf > 0, got N=%r Tf=%r" % (N, Tf))
    tq = t0 + np.linspace(0.0, Tf, N + 1)
    P = curve.pos(tq)
    dX = np.gradient(P[:, 0], tq)
    dY = np.gradient(P[:, 1], tq)
    v = np.hypot(dX, dY)
    psi = np.arctan2(dY, dX)
    for k in range(len(psi)):
        if v[k] < STOP_SPEED:
            psi[k] = psi[k - 1] if k > 0 else psi_now
    psi = np.unwrap(psi)
    psi += 2 * np.pi * np.round((psi_now - psi[0]) / (2 * np.pi))
    if v_now is not None:
        v[0] = float(v_now)
    return np.stack([P[:, 0], P[:, 1], psi, v], axis=1)
