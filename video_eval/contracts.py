"""Data contracts shared by every stage of the long-video failure-mining pipeline.

Coordinate conventions (the #1 source of silent bugs here):
  world    : arbitrary fixed frame produced by SLAM (gravity-aligned after `geometry.gravity_align`)
  ego FLU  : vehicle frame, x forward, y left, z up, origin at rear axle (nuScenes "ego" frame)
  cam CV   : OpenCV camera frame, x right, y down, z forward (what SLAM estimates)
  nusc lidar: UniAD/VAD planning outputs on nuScenes are in the LiDAR frame, x right, y forward
             -> convert with `geometry.lidar_xy_to_flu` before comparing.
All trajectories handed between stages are T_world_ego (4x4) in metres after scale recovery.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np


@dataclass
class Trajectory:
    """Time-stamped poses T_world_ego with per-pose confidence in [0, 1]."""
    t: np.ndarray                 # (N,) seconds, strictly increasing
    T: np.ndarray                 # (N, 4, 4)
    conf: Optional[np.ndarray] = None   # (N,) 1 = trusted; from SLAM weights / inlier ratio / backend agreement
    source: str = ""

    def __post_init__(self):
        self.t = np.asarray(self.t, float)
        self.T = np.asarray(self.T, float)
        if self.conf is None:
            self.conf = np.ones(len(self.t))
        assert self.T.shape == (len(self.t), 4, 4), self.T.shape
        assert np.all(np.diff(self.t) > 0), "timestamps must be strictly increasing"

    @property
    def xyz(self) -> np.ndarray:
        return self.T[:, :3, 3]

    def __len__(self) -> int:
        return len(self.t)


@dataclass
class PlanRecord:
    """One planner output at time t: K future waypoints in ego FLU (x fwd, y left), metres."""
    t: float
    frame: int
    waypoints: np.ndarray         # (K, 2)
    dt: float = 0.5               # spacing of waypoints in seconds (UniAD/VAD: 6 x 0.5 s)
    extra: Dict[str, Any] = field(default_factory=dict)   # e.g. command, model confidence, detections

    @property
    def horizons(self) -> np.ndarray:
        return self.dt * np.arange(1, len(self.waypoints) + 1)


@dataclass
class FrameEval:
    """Per-plan comparison result (one row of the frame table)."""
    t: float
    frame: int
    ade: float
    fde: float
    lat_err: np.ndarray           # (K,) signed lateral error per horizon (+ = plan left of actual)
    lon_err: np.ndarray           # (K,) signed longitudinal error (+ = plan ahead of actual)
    z: np.ndarray                 # (K,) error / sigma_total per horizon
    conf: float                   # min(SLAM conf over horizon, view coverage)
    flags: Dict[str, float] = field(default_factory=dict)   # rule name -> score in [0, 1]


@dataclass
class Candidate:
    """A merged time window worth a human look."""
    t_start: float
    t_end: float
    t_peak: float
    frame_peak: int
    score: float                  # max combined score in the window
    kinds: List[str]              # rules that fired, strongest first
    reliable: bool                # False if pipeline confidence was low (may be SLAM/3DGS artefact)
    note: str = ""

    def to_json(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------- I/O helpers
def load_tum(path: str, conf_path: Optional[str] = None) -> Trajectory:
    """TUM format: 't tx ty tz qx qy qz qw' per line (DROID-SLAM / ORB-SLAM3 / evo all speak it)."""
    from .geometry import quat_to_rot
    d = np.loadtxt(path, comments="#")
    T = np.tile(np.eye(4), (len(d), 1, 1))
    T[:, :3, :3] = quat_to_rot(d[:, 4:8])
    T[:, :3, 3] = d[:, 1:4]
    conf = None
    if conf_path:
        c = np.loadtxt(conf_path, comments="#")
        conf = np.interp(d[:, 0], c[:, 0], c[:, 1])
    return Trajectory(d[:, 0], T, conf, source=str(path))


def save_tum(traj: Trajectory, path: str) -> None:
    from .geometry import rot_to_quat
    q = rot_to_quat(traj.T[:, :3, :3])
    np.savetxt(path, np.column_stack([traj.t, traj.xyz, q]), fmt="%.6f", header="t tx ty tz qx qy qz qw")


def load_plans(path: str) -> List[PlanRecord]:
    """JSONL: {"t":..,"frame":..,"waypoints":[[x,y],..],"dt":0.5,"frame_convention":"ego_flu"|"nusc_lidar"}"""
    from .geometry import lidar_xy_to_flu
    out = []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        wp = np.asarray(r["waypoints"], float)
        if r.get("frame_convention", "ego_flu") == "nusc_lidar":
            wp = lidar_xy_to_flu(wp)
        out.append(PlanRecord(float(r["t"]), int(r.get("frame", -1)), wp, float(r.get("dt", 0.5)),
                              {k: v for k, v in r.items() if k not in ("t", "frame", "waypoints", "dt")}))
    return out


def save_plans(plans: List[PlanRecord], path: str) -> None:
    with open(path, "w") as f:
        for p in plans:
            f.write(json.dumps({"t": p.t, "frame": p.frame, "waypoints": p.waypoints.tolist(), "dt": p.dt,
                                "frame_convention": "ego_flu", **p.extra}) + "\n")
