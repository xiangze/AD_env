"""Stage interfaces (ABCs) and adapters. Heavy backends run in their own containers; this module only
defines contracts + replay adapters so the rest of the pipeline is testable without GPUs.

    S1 SlamBackend   frames -> T_world_cam (+ per-frame confidence)        DROID-SLAM / MASt3R-SLAM / ORB-SLAM3
    S2 scale         metric scale from OBD speed or GPS                     `scale_from_speed`, `align_to_gps`
                     (apply to the CAMERA trajectory, then `to_ego` with the metric mount extrinsic)
    S3 ViewSynth     front video + poses -> nuScenes 6-camera rig images     3DGS (gsplat/OmniRe) | blank | generative
                     + per-camera coverage in [0,1] (how much of the view was actually observed)
    S4 Planner       nuScenes-like sample -> PlanRecord                     UniAD / VAD / Hydra-NeXt via RPC
"""
from __future__ import annotations

import abc
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .contracts import PlanRecord, Trajectory, load_plans, load_tum
from .geometry import R_EGO_CAMCV, cam_to_ego_traj, make_T, umeyama, apply_sim3


# ------------------------------------------------------------------ S1: SLAM
class SlamBackend(abc.ABC):
    @abc.abstractmethod
    def run(self, frames_dir: str, intrinsics: Tuple[float, float, float, float], fps: float,
            out_dir: str) -> Trajectory:
        """Return T_world_cam (OpenCV camera frame), arbitrary scale, conf in [0,1]."""


class ReplaySlam(SlamBackend):
    """Use a trajectory produced offline (TUM file + optional 't conf' file)."""
    def __init__(self, tum: str, conf: Optional[str] = None):
        self.tum, self.conf = tum, conf

    def run(self, frames_dir="", intrinsics=(0, 0, 0, 0), fps=0.0, out_dir="") -> Trajectory:
        return load_tum(self.tum, self.conf)


class DroidSlamDocker(SlamBackend):  # pragma: no cover - needs GPU container
    """TODO: `docker compose run droid python demo.py --imagedir F --calib C --reconstruction_path R`
    then export poses (TUM) + mean per-frame weight as confidence. Run twice with different keyframe
    thresholds (or a second backend) and use their disagreement as an extra confidence signal."""
    def run(self, frames_dir, intrinsics, fps, out_dir):
        raise NotImplementedError


def level_mount(height: float = 1.4, pitch_deg: float = 0.0, x_offset: float = 1.5) -> np.ndarray:
    """T_ego_cam for a forward camera: x_offset ahead of the rear axle, `height` above ground,
    pitched down by pitch_deg. Estimate pitch/height from the SLAM point cloud's ground plane."""
    p = np.deg2rad(pitch_deg)
    R_pitch = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])  # about ego y
    return make_T(R_pitch @ R_EGO_CAMCV, np.array([x_offset, 0.0, height]))


def to_ego(traj_cam: Trajectory, T_ego_cam: Optional[np.ndarray] = None) -> Trajectory:
    T = cam_to_ego_traj(traj_cam.T, level_mount() if T_ego_cam is None else T_ego_cam)
    return Trajectory(traj_cam.t, T, traj_cam.conf.copy(), traj_cam.source + "|ego")


# ------------------------------------------------------------------ S2: metric scale
def scale_from_speed(traj: Trajectory, t_ref: np.ndarray, v_ref: np.ndarray, window: float = 10.0,
                     v_min: float = 2.0) -> Tuple[Trajectory, np.ndarray]:
    """Piecewise metric scale from OBD/GPS speed. Returns rescaled trajectory and per-frame scale.
    Frames where the local scale deviates from the global median get lower confidence (scale drift)."""
    dp = np.r_[0.0, np.linalg.norm(np.diff(traj.xyz, axis=0), axis=1)]
    ds_ref = np.r_[0.0, np.diff(traj.t)] * np.interp(traj.t, t_ref, v_ref)
    scale = np.ones(len(traj))
    for i, t0 in enumerate(traj.t):
        m = np.abs(traj.t - t0) <= window / 2
        moving = m & (np.interp(traj.t, t_ref, v_ref) > v_min)
        if dp[moving].sum() > 1e-6:
            scale[i] = ds_ref[moving].sum() / dp[moving].sum()
    good = np.isfinite(scale) & (scale > 0)
    scale[~good] = np.median(scale[good]) if good.any() else 1.0
    # integrate scaled increments so the trajectory stays continuous
    xyz = np.cumsum(np.r_[traj.xyz[:1] * 0, np.diff(traj.xyz, axis=0) * scale[1:, None]], axis=0) + traj.xyz[0]
    T = traj.T.copy()
    T[:, :3, 3] = xyz
    drift = np.abs(np.log(scale / np.median(scale)))
    conf = traj.conf * np.clip(1.0 - drift / np.log(1.5), 0.0, 1.0)   # 50 % local scale error -> conf 0
    return Trajectory(traj.t, T, conf, traj.source + "|scaled"), scale


def align_to_gps(traj: Trajectory, t_gps: np.ndarray, enu_xyz: np.ndarray) -> Trajectory:
    """Global Sim(3) to GPS (ENU metres). Use for the whole drive; local scale still from speed."""
    gps_at = np.stack([np.interp(traj.t, t_gps, enu_xyz[:, k]) for k in range(3)], -1)
    s, R, t = umeyama(traj.xyz, gps_at, True)
    return Trajectory(traj.t, apply_sim3(traj.T, s, R, t), traj.conf.copy(), traj.source + "|gps")


# ------------------------------------------------------------------ S3: view synthesis
@dataclass(frozen=True)
class CamSpec:
    name: str
    yaw_deg: float       # left positive, relative to ego x
    fov_deg: float
    width: int = 1600
    height: int = 900


# Approximate nuScenes rig. For real use load calibrated_sensor of a reference nuScenes scene instead.
NUSC_RIG: Sequence[CamSpec] = (
    CamSpec("CAM_FRONT", 0, 70), CamSpec("CAM_FRONT_LEFT", 55, 70), CamSpec("CAM_FRONT_RIGHT", -55, 70),
    CamSpec("CAM_BACK_LEFT", 110, 70), CamSpec("CAM_BACK_RIGHT", -110, 70), CamSpec("CAM_BACK", 180, 110),
)


class ViewSynth(abc.ABC):
    @abc.abstractmethod
    def fit(self, frames: List[str], traj_cam: Trajectory, intrinsics) -> None:
        """Reconstruct a segment (e.g. 20-40 s windows; static scene; mask dynamic objects first)."""

    @abc.abstractmethod
    def render(self, T_world_ego: np.ndarray, rig: Sequence[CamSpec]) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
        """Images per camera + coverage per camera in [0,1]:
        coverage = mean over pixels of (accumulated alpha) * min(1, n_training_views_seeing_pixel / 3).
        Back cameras from a forward-only video are mostly UNOBSERVED (coverage ~0) - report it, don't hide it."""


class BlankViews(ViewSynth):
    """Baseline strategy: real front image, other cameras black, coverage 0. Calibrate this against 3DGS:
    if blank views change the plan as little as 3DGS views do, skip 3DGS entirely."""
    def fit(self, frames, traj_cam, intrinsics):
        pass

    def render(self, T_world_ego, rig):
        imgs = {c.name: np.zeros((c.height, c.width, 3), np.uint8) for c in rig}
        cov = {c.name: (1.0 if c.name == "CAM_FRONT" else 0.0) for c in rig}
        return imgs, cov


class GaussianSplatSynth(ViewSynth):  # pragma: no cover - needs GPU
    """TODO: gsplat / OmniRe / Street Gaussians on segments. Hold out every 10th front frame and report
    PSNR/LPIPS on it (quality where observed); coverage from alpha + view counts (quality where not)."""
    def fit(self, frames, traj_cam, intrinsics):
        raise NotImplementedError

    def render(self, T_world_ego, rig):
        raise NotImplementedError


def rig_coverage(cov: Dict[str, float], weights: Optional[Dict[str, float]] = None) -> float:
    """Single number per frame. Front-facing cameras matter most for planning; tune weights by the
    sensitivity test in calibrate.py (drop one camera, measure plan change)."""
    w = weights or {"CAM_FRONT": 0.4, "CAM_FRONT_LEFT": 0.15, "CAM_FRONT_RIGHT": 0.15,
                    "CAM_BACK_LEFT": 0.1, "CAM_BACK_RIGHT": 0.1, "CAM_BACK": 0.1}
    return float(sum(w.get(k, 0) * v for k, v in cov.items()) / max(sum(w.get(k, 0) for k in cov), 1e-9))


# ------------------------------------------------------------------ S4: planner
class Planner(abc.ABC):
    @abc.abstractmethod
    def infer(self, sample: Dict) -> PlanRecord:
        """sample = {t, frame, images{cam: path}, lidar2img{cam: 4x4}, can_bus(18,), command}"""


class ReplayPlanner(Planner):
    def __init__(self, jsonl: str):
        self.plans = {p.frame: p for p in load_plans(jsonl)}

    def infer(self, sample):
        return self.plans[sample["frame"]]

    def all(self) -> List[PlanRecord]:
        return sorted(self.plans.values(), key=lambda p: p.t)


class UniADRpcPlanner(Planner):  # pragma: no cover
    """TODO: send the sample to the UniAD/VAD container (same RPC bridge as the BEVFormer-TRT plan).
    Remember: UniAD outputs plans in the nuScenes LiDAR frame (x right, y fwd) -> geometry.lidar_xy_to_flu.
    The nuScenes 'command' is derived from the GT future; deriving it from the SLAM future leaks the same way."""
    def infer(self, sample):
        raise NotImplementedError


# ------------------------------------------------------------------ ego status (UniAD can_bus)
def ego_status(traj: Trajectory, t: float, smooth: float = 0.5) -> Dict[str, float]:
    """Speed, longitudinal/lateral accel and yaw rate in the ego frame at t, from a local quadratic fit.
    Errors here matter: open-loop planners lean heavily on ego status ('Is Ego Status All You Need?')."""
    m = np.abs(traj.t - t) <= smooth
    if m.sum() < 3:
        m = np.argsort(np.abs(traj.t - t))[:3]
    tt = traj.t[m] - t
    xy = traj.xyz[m, :2]
    cx, cy = np.polyfit(tt, xy[:, 0], 2), np.polyfit(tt, xy[:, 1], 2)
    v = np.array([cx[1], cy[1]])
    a = 2 * np.array([cx[0], cy[0]])
    speed = float(np.linalg.norm(v))
    yaw = np.arctan2(v[1], v[0]) if speed > 0.3 else 0.0
    c, s = np.cos(yaw), np.sin(yaw)
    a_lon, a_lat = c * a[0] + s * a[1], -s * a[0] + c * a[1]
    return {"speed": speed, "a_lon": float(a_lon), "a_lat": float(a_lat),
            "yaw_rate": float(a_lat / speed) if speed > 0.5 else 0.0}
