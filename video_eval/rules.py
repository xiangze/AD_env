"""Compare plans with the SLAM future and run rule-based checks. Each rule returns a score in [0, 1].

Rules (all cheap, no HD map needed):
  deviation      plan vs actual future, normalised by the error budget (z-score)        -> main signal
  jitter         consecutive plans disagree on the overlapping time span (in world frame) -> unstable model
  kinematics     plan needs curvature / lateral accel / longitudinal accel a car cannot do
  stop_mismatch  plan stops while the car keeps going, or plan goes while the car is stopped
Optional (need model outputs in PlanRecord.extra): plan crossing the model's own predicted boxes /
occupancy, plan leaving the model's own drivable-area map. Add them as functions with the same signature.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from .contracts import FrameEval, PlanRecord, Trajectory
from .errors import ErrorBudget
from .geometry import future_in_ego, interp_poses, inv_T


@dataclass
class RuleConfig:
    z_on: float = 3.0              # deviation z where score starts rising
    z_full: float = 6.0            # deviation z where score saturates at 1
    jitter_on: float = 1.0         # metres of disagreement between consecutive plans
    jitter_full: float = 3.0
    a_lat_max: float = 5.0         # m/s^2 score starts here, saturates at 2x (comfortable < 3, tyre limit ~ 8-9)
    a_lon_max: float = 5.0         # m/s^2 (hard braking 6-8 exists: tune with real plans)
    kappa_max: float = 0.25        # 1/m (~4 m turning radius)
    stop_dist: float = 0.5         # m travelled over the horizon = 'stays'
    go_dist: float = 3.0           # m travelled over the horizon = 'clearly goes'
    v_lat_min: float = 2.0         # m/s below which curvature/lateral accel are not judged
    conf_min: float = 0.4          # below: frame is 'unreliable' (pipeline may be wrong)


def _ramp(x: float, lo: float, hi: float) -> float:
    return float(np.clip((x - lo) / max(hi - lo, 1e-9), 0.0, 1.0))


def frame_confidence(traj: Trajectory, t0: float, horizon: float, coverage: Optional[float] = None) -> float:
    m = (traj.t >= t0) & (traj.t <= t0 + horizon)
    c = float(traj.conf[m].min()) if m.any() else 0.0
    return min(c, coverage) if coverage is not None else c


def kinematic_score(plan: PlanRecord, cfg: RuleConfig) -> float:
    """Fit cubic x(t), y(t) through the origin and the waypoints, then check accel / curvature.
    (Finite differences of waypoints double-differentiate model noise and fire on normal braking.)"""
    tt = np.r_[0.0, plan.horizons]
    p = np.vstack([[0.0, 0.0], plan.waypoints])
    deg = min(3, len(tt) - 1)
    cx, cy = np.polyfit(tt, p[:, 0], deg), np.polyfit(tt, p[:, 1], deg)
    ts = np.linspace(0, tt[-1], 13)
    vx, vy = np.polyval(np.polyder(cx), ts), np.polyval(np.polyder(cy), ts)
    ax, ay = np.polyval(np.polyder(cx, 2), ts), np.polyval(np.polyder(cy, 2), ts)
    speed = np.hypot(vx, vy)
    a_lon = np.abs(vx * ax + vy * ay) / np.maximum(speed, 1e-3)
    a_lat = np.abs(vx * ay - vy * ax) / np.maximum(speed, 1e-3)
    moving = speed > cfg.v_lat_min       # heading of a near-stationary plan is noise
    kappa = np.where(moving, a_lat / np.maximum(speed, 1e-3) ** 2, 0.0)
    a_lat = np.where(moving, a_lat, 0.0)
    a_lon = np.where(speed > 0.5, a_lon, 0.0)
    return max(_ramp(a_lon.max(initial=0), cfg.a_lon_max, 2 * cfg.a_lon_max),
               _ramp(a_lat.max(initial=0), cfg.a_lat_max, 2 * cfg.a_lat_max),
               _ramp(kappa.max(initial=0), cfg.kappa_max, 2 * cfg.kappa_max))


def jitter_score(prev: PlanRecord, cur: PlanRecord, traj: Trajectory, cfg: RuleConfig) -> float:
    """Express prev plan in world, then in cur ego frame, compare on the overlapping absolute times."""
    T_prev = interp_poses(traj.t, traj.T, np.array([prev.t]))[0]
    T_cur = interp_poses(traj.t, traj.T, np.array([cur.t]))[0]
    tp, tc = prev.t + prev.horizons, cur.t + cur.horizons
    lo, hi = max(tp[0], tc[0]), min(tp[-1], tc[-1])
    if hi <= lo:
        return 0.0
    ts = np.linspace(lo, hi, 4)
    P = np.c_[np.stack([np.interp(ts, tp, prev.waypoints[:, k]) for k in (0, 1)], -1), np.zeros(4), np.ones(4)]
    P_in_cur = (inv_T(T_cur) @ T_prev @ P.T).T[:, :2]
    C = np.stack([np.interp(ts, tc, cur.waypoints[:, k]) for k in (0, 1)], -1)
    return _ramp(float(np.max(np.linalg.norm(P_in_cur - C, axis=1))), cfg.jitter_on, cfg.jitter_full)


def evaluate(plans: List[PlanRecord], traj: Trajectory, budget: ErrorBudget,
             cfg: RuleConfig = RuleConfig(), coverage: Optional[Dict[int, float]] = None) -> List[FrameEval]:
    """One FrameEval per plan whose horizon is covered by the trajectory."""
    out: List[FrameEval] = []
    prev: Optional[PlanRecord] = None
    speed = np.linalg.norm(np.gradient(traj.xyz[:, :2], traj.t, axis=0), axis=1)
    for p in plans:
        h = p.horizons
        if p.t < traj.t[0] or p.t + h[-1] > traj.t[-1]:
            prev = p
            continue
        actual = future_in_ego(traj.t, traj.T, p.t, h)
        err = p.waypoints - actual                           # [lon, lat]
        conf = frame_confidence(traj, p.t, h[-1], None if coverage is None else coverage.get(p.frame))
        z = budget.zscores(err, conf)
        v0 = float(np.interp(p.t, traj.t, speed))
        d_plan, d_act = float(np.linalg.norm(p.waypoints[-1])), float(np.linalg.norm(actual[-1]))
        # clear disagreement only: one stays (< stop_dist over the horizon), the other clearly goes
        mismatch = (d_plan < cfg.stop_dist and d_act > cfg.go_dist) or (d_act < cfg.stop_dist and d_plan > cfg.go_dist)
        flags = {
            "deviation": _ramp(float(z.max()), cfg.z_on, cfg.z_full),
            "kinematics": kinematic_score(p, cfg),
            "stop_mismatch": float(mismatch and v0 < 15.0),
        }
        if prev is not None and 0 < p.t - prev.t <= 1.0:
            flags["jitter"] = jitter_score(prev, p, traj, cfg)
        out.append(FrameEval(p.t, p.frame, float(np.mean(np.linalg.norm(err, axis=1))),
                             float(np.linalg.norm(err[-1])), err[:, 1], err[:, 0], z, conf, flags))
        prev = p
    return out


def summarize(evals: List[FrameEval]) -> Dict[str, float]:
    if not evals:
        return {"n_evaluated": 0}
    ade = np.array([e.ade for e in evals])
    zmax = np.array([e.z.max() for e in evals])
    conf = np.array([e.conf for e in evals])
    jit = [e.flags["jitter"] for e in evals if "jitter" in e.flags]
    return {
        "n_evaluated": len(evals),
        "ego_deviation_l2_mean": float(ade.mean()),
        "ego_deviation_l2_p95": float(np.quantile(ade, 0.95)),
        "fde_mean": float(np.mean([e.fde for e in evals])),
        "z_p95": float(np.quantile(zmax, 0.95)),
        "plan_jitter_mean": float(np.mean(jit)) if jit else None,
        "coverage": float(np.mean(conf >= RuleConfig().conf_min)),
        "pipeline_conf_mean": float(conf.mean()),
    }
