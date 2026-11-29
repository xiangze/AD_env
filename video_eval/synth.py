"""Synthetic drive + planner outputs with known injected faults (for tests and for sanity-checking the
error budget: inject SLAM noise of a known size and check the z-scores behave)."""
from __future__ import annotations

from typing import List, Tuple

import numpy as np

from .contracts import PlanRecord, Trajectory
from .geometry import future_in_ego, make_T
from .stages import level_mount


def drive(duration: float = 120.0, hz: float = 10.0, seed: int = 0) -> Trajectory:
    """Ego trajectory: cruise, gentle curves, a stop at t in [60, 70]."""
    rng = np.random.default_rng(seed)
    t = np.arange(0, duration, 1 / hz)
    v = np.where((t > 60) & (t < 70), 0.0, 10.0)
    v = np.convolve(v, np.ones(int(3 * hz)) / (3 * hz), mode="same")
    yaw_rate = 0.05 * np.sin(2 * np.pi * t / 40) + 0.002 * rng.standard_normal(len(t))
    yaw = np.cumsum(yaw_rate * v / 10.0) / hz
    x = np.cumsum(v * np.cos(yaw)) / hz
    y = np.cumsum(v * np.sin(yaw)) / hz
    T = np.stack([make_T(np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]),
                         np.array([px, py, 0.0])) for a, px, py in zip(yaw, x, y)])
    return Trajectory(t, T, source="synthetic")


def to_camera(traj: Trajectory, scale: float = 0.37, noise: float = 0.0, seed: int = 1) -> Trajectory:
    """What a monocular SLAM would return: camera poses, unknown scale, some noise."""
    rng = np.random.default_rng(seed)
    T = traj.T @ level_mount()
    T = T.copy()
    T[:, :3, 3] = scale * (T[:, :3, 3] + noise * rng.standard_normal(T[:, :3, 3].shape))
    return Trajectory(traj.t, T, np.ones(len(traj)), "synthetic-cam")


def plans(traj: Trajectory, every: float = 0.5, k: int = 6, dt: float = 0.5, model_noise: float = 0.1,
          faults: Tuple[Tuple[float, float, str], ...] = ((30.0, 32.0, "swerve"),), seed: int = 2) -> List[PlanRecord]:
    """A 'good' planner = actual future + small noise; inside fault windows it misbehaves."""
    rng = np.random.default_rng(seed)
    out = []
    h = dt * np.arange(1, k + 1)
    for i, t0 in enumerate(np.arange(traj.t[0], traj.t[-1] - h[-1], every)):
        # real planners are smooth: a per-plan bias growing with horizon + small independent jitter
        wp = (future_in_ego(traj.t, traj.T, t0, h) + model_noise * rng.standard_normal(2) * h[:, None]
              + 0.02 * rng.standard_normal((k, 2)))
        for a, b, kind in faults:
            if a <= t0 <= b:
                if kind == "swerve":
                    wp[:, 1] += 1.5 * h          # drifts left 1.5 m per second
                elif kind == "brake":
                    wp[:, 0] *= 0.2
        out.append(PlanRecord(float(t0), i, wp, dt))
    return out


def write_demo_inputs(out_dir: str, duration: float = 180.0) -> dict:
    """slam.tum (camera, unknown scale), speed.csv, plans.jsonl with two injected faults - for `make video-eval-demo`."""
    from pathlib import Path
    from .contracts import save_plans, save_tum
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    gt = drive(duration)
    save_tum(to_camera(gt, scale=0.37, noise=0.01), str(out / "slam.tum"))
    v = np.linalg.norm(np.gradient(gt.xyz[:, :2], gt.t, axis=0), axis=1)
    np.savetxt(out / "speed.csv", np.c_[gt.t, v], delimiter=",", header="t,speed", fmt="%.4f")
    save_plans(plans(gt, faults=((30.0, 32.0, "swerve"), (120.0, 121.0, "brake"))), str(out / "plans.jsonl"))
    return {k: str(out / f) for k, f in (("slam", "slam.tum"), ("speed", "speed.csv"), ("plans", "plans.jsonl"))}


if __name__ == "__main__":
    import sys
    print(write_demo_inputs(sys.argv[1] if len(sys.argv) > 1 else "runs/_video_demo_inputs"))
