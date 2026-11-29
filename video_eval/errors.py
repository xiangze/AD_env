"""How wrong is the 'actual future' we compare against?  Error metrics + an explicit error budget.

The quantity that matters is NOT global ATE: a plan at t0 is compared with the actual future at t0+h
expressed in the ego frame at t0. So the relevant SLAM error is the *ego-frame relative error per horizon h*
(includes heading error at t0, which grows linearly with distance). `ego_future_errors` measures exactly that.

Error budget (per horizon h, lateral and longitudinal separately):
    sigma_total(h)^2 = sigma_slam(h)^2 / conf^2  +  sigma_synth(h)^2  +  sigma_nominal(h)^2
      slam    : pose/scale error of the pseudo ground truth            (calibrate: SLAM on nuScenes front cam vs GT ego pose)
      synth   : plan change caused by synthetic inputs                 (calibrate: plan(real 6 cams + CAN) vs plan(3DGS views + SLAM ego status))
      nominal : ordinary model-vs-human disagreement on normal driving (calibrate: plan(real) vs GT future, robust spread)
A frame is a failure candidate only if the deviation is large relative to sigma_total, i.e. not explainable
by pipeline error or by ordinary multimodality of driving.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np

from .geometry import apply_sim3, future_in_ego, umeyama

HORIZONS = np.arange(1, 7) * 0.5      # UniAD/VAD: 6 waypoints x 0.5 s


# ------------------------------------------------------------------ trajectory metrics
def align_sim3(est_t, est_T, gt_t, gt_T, with_scale=True):
    """Align est to gt (positions interpolated at est timestamps). Returns aligned est_T and (s,R,t)."""
    gt_xyz = np.stack([np.interp(est_t, gt_t, gt_T[:, k, 3]) for k in range(3)], -1)
    s, R, t = umeyama(est_T[:, :3, 3], gt_xyz, with_scale)
    return apply_sim3(est_T, s, R, t), (s, R, t)


def ate_rmse(est_t, est_T, gt_t, gt_T) -> float:
    gt_xyz = np.stack([np.interp(est_t, gt_t, gt_T[:, k, 3]) for k in range(3)], -1)
    return float(np.sqrt(np.mean(np.sum((est_T[:, :3, 3] - gt_xyz) ** 2, -1))))


def ego_future_errors(est_t, est_T, gt_t, gt_T, horizons: Sequence[float] = HORIZONS,
                      stride: int = 1) -> np.ndarray:
    """(M, K, 2) errors [lon, lat] of est future-in-ego vs gt future-in-ego, sampled at est timestamps.
    Insensitive to global drift/alignment; sensitive to local scale and heading errors (what we need)."""
    h = np.asarray(horizons, float)
    t_lo, t_hi = max(est_t[0], gt_t[0]), min(est_t[-1], gt_t[-1]) - h[-1]
    ts = est_t[(est_t >= t_lo) & (est_t <= t_hi)][::stride]
    out = np.empty((len(ts), len(h), 2))
    for i, t0 in enumerate(ts):
        out[i] = future_in_ego(est_t, est_T, t0, h) - future_in_ego(gt_t, gt_T, t0, h)
    return out


def local_scale_ratio(est_t, est_T, ref_t, ref_speed, window: float = 2.0) -> np.ndarray:
    """SLAM speed / reference speed (GPS or OBD) per est timestamp; ~1 if metric scale is right.
    Large deviations = scale drift -> lower the confidence of those frames."""
    v_est = np.linalg.norm(np.gradient(est_T[:, :3, 3], est_t, axis=0), axis=1)
    k = max(1, int(window / max(np.median(np.diff(est_t)), 1e-3)))
    v_est = np.convolve(v_est, np.ones(k) / k, mode="same")
    v_ref = np.interp(est_t, ref_t, ref_speed)
    return np.where(v_ref > 1.0, v_est / np.maximum(v_ref, 1e-3), 1.0)


def robust_sigma(x: np.ndarray, axis=0) -> np.ndarray:
    """1.4826 * MAD around the median: tolerant to the failures we are trying to find."""
    med = np.median(x, axis=axis, keepdims=True)
    return 1.4826 * np.median(np.abs(x - med), axis=axis)


# ------------------------------------------------------------------ error budget
@dataclass
class ErrorBudget:
    horizons: np.ndarray
    slam: np.ndarray                        # (K, 2) sigma [lon, lat] metres
    synth: np.ndarray                       # (K, 2)
    nominal: np.ndarray                     # (K, 2)
    calibrated: Dict[str, bool] = field(default_factory=lambda: {"slam": False, "synth": False, "nominal": False})
    meta: Dict[str, object] = field(default_factory=dict)

    def total(self, conf: float = 1.0) -> np.ndarray:
        c = max(float(conf), 0.1)
        return np.sqrt((self.slam / c) ** 2 + self.synth ** 2 + self.nominal ** 2)

    def zscores(self, err_lon_lat: np.ndarray, conf: float = 1.0) -> np.ndarray:
        """(K,2) error -> (K,) Mahalanobis distance per horizon (diag covariance, 2 dof)."""
        return np.sqrt(np.sum((err_lon_lat / self.total(conf)) ** 2, axis=-1))

    # -- calibration: feed sample arrays (M, K, 2) from ego_future_errors / plan differences
    def fit(self, slam_err: Optional[np.ndarray] = None, synth_diff: Optional[np.ndarray] = None,
            nominal_err: Optional[np.ndarray] = None, floor: float = 0.05) -> "ErrorBudget":
        for name, arr in (("slam", slam_err), ("synth", synth_diff), ("nominal", nominal_err)):
            if arr is not None and len(arr):
                sig = np.maximum(robust_sigma(arr, axis=0), floor)
                setattr(self, name, sig)
                self.calibrated[name] = True
                self.meta[f"{name}_n"] = int(len(arr))
                self.meta[f"{name}_q95"] = np.quantile(np.linalg.norm(arr, axis=-1), 0.95, axis=0).tolist()
        return self

    @classmethod
    def default(cls) -> "ErrorBudget":
        """UNCALIBRATED placeholders (metres). Replace with `calibrate.py` output before trusting z-scores."""
        h = HORIZONS
        return cls(h,
                   slam=np.c_[0.05 + 0.04 * h, 0.05 + 0.03 * h],      # lon grows with scale error, lat with heading
                   synth=np.c_[0.10 + 0.10 * h, 0.05 + 0.08 * h],
                   nominal=np.c_[0.20 + 0.35 * h, 0.10 + 0.15 * h])

    def to_json(self) -> Dict[str, object]:
        return {"horizons": self.horizons.tolist(), "slam": self.slam.tolist(), "synth": self.synth.tolist(),
                "nominal": self.nominal.tolist(), "calibrated": self.calibrated, "meta": self.meta}

    def save(self, path: str) -> None:
        Path(path).write_text(json.dumps(self.to_json(), indent=2))

    @classmethod
    def load(cls, path: str) -> "ErrorBudget":
        d = json.loads(Path(path).read_text())
        return cls(np.asarray(d["horizons"]), np.asarray(d["slam"]), np.asarray(d["synth"]),
                   np.asarray(d["nominal"]), d.get("calibrated", {}), d.get("meta", {}))
