"""SE(3)/Sim(3) helpers. numpy only."""
from __future__ import annotations

from typing import Tuple

import numpy as np


def quat_to_rot(q: np.ndarray) -> np.ndarray:
    """(N,4) [qx,qy,qz,qw] -> (N,3,3)."""
    q = np.asarray(q, float)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.empty(q.shape[:-1] + (3, 3))
    R[..., 0, 0] = 1 - 2 * (y * y + z * z); R[..., 0, 1] = 2 * (x * y - z * w); R[..., 0, 2] = 2 * (x * z + y * w)
    R[..., 1, 0] = 2 * (x * y + z * w); R[..., 1, 1] = 1 - 2 * (x * x + z * z); R[..., 1, 2] = 2 * (y * z - x * w)
    R[..., 2, 0] = 2 * (x * z - y * w); R[..., 2, 1] = 2 * (y * z + x * w); R[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def rot_to_quat(R: np.ndarray) -> np.ndarray:
    """(N,3,3) -> (N,4) [qx,qy,qz,qw] (Shepperd, branch per row)."""
    R = np.asarray(R, float).reshape(-1, 3, 3)
    q = np.empty((len(R), 4))
    for i, m in enumerate(R):
        tr = np.trace(m)
        if tr > 0:
            s = 2 * np.sqrt(tr + 1)
            q[i] = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, s / 4]
        else:
            k = int(np.argmax(np.diag(m)))
            j, l = (k + 1) % 3, (k + 2) % 3
            s = 2 * np.sqrt(1 + m[k, k] - m[j, j] - m[l, l])
            v = np.empty(3)
            v[k] = s / 4
            v[j] = (m[j, k] + m[k, j]) / s
            v[l] = (m[l, k] + m[k, l]) / s
            q[i] = [*v, (m[l, j] - m[j, l]) / s]
    return q


def yaw_of(T: np.ndarray) -> np.ndarray:
    """Heading of the ego x-axis in the world xy-plane."""
    return np.arctan2(T[..., 1, 0], T[..., 0, 0])


def make_T(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def inv_T(T: np.ndarray) -> np.ndarray:
    Ti = np.zeros_like(T)
    R = T[..., :3, :3]
    Ti[..., :3, :3] = np.swapaxes(R, -1, -2)
    Ti[..., :3, 3] = -np.einsum("...ij,...j->...i", Ti[..., :3, :3], T[..., :3, 3])
    Ti[..., 3, 3] = 1
    return Ti


# Camera (OpenCV: x right, y down, z fwd) -> ego FLU (x fwd, y left, z up), level mount
R_EGO_CAMCV = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)


def cam_to_ego_traj(T_world_cam: np.ndarray, T_ego_cam: np.ndarray) -> np.ndarray:
    """SLAM gives T_world_cam; the vehicle pose is T_world_ego = T_world_cam @ inv(T_ego_cam).
    T_ego_cam = mount extrinsic (pitch, height, forward offset); estimate pitch/height from the ground plane."""
    return T_world_cam @ inv_T(T_ego_cam)


def lidar_xy_to_flu(xy: np.ndarray) -> np.ndarray:
    """nuScenes LiDAR (x right, y forward) -> ego FLU (x forward, y left). Ignores the ~1 m lidar offset."""
    xy = np.asarray(xy, float)
    return np.stack([xy[..., 1], -xy[..., 0]], axis=-1)


def umeyama(src: np.ndarray, dst: np.ndarray, with_scale: bool = True) -> Tuple[float, np.ndarray, np.ndarray]:
    """Least-squares s, R, t with dst ~ s R src + t. (N,3) arrays. Used for Sim(3) alignment to GT/GPS."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    U, S, Vt = np.linalg.svd(xd.T @ xs / len(src))
    D = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[2, 2] = -1
    R = U @ D @ Vt
    s = float(np.trace(np.diag(S) @ D) / xs.var(0).sum()) if with_scale else 1.0
    t = mu_d - s * R @ mu_s
    return s, R, t


def apply_sim3(T: np.ndarray, s: float, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    out = T.copy()
    out[:, :3, :3] = R @ T[:, :3, :3]
    out[:, :3, 3] = (s * (R @ T[:, :3, 3].T)).T + t
    return out


def interp_poses(t_src: np.ndarray, T_src: np.ndarray, t_query: np.ndarray) -> np.ndarray:
    """Linear position + yaw interpolation (planar driving; roll/pitch taken from nearest)."""
    t_query = np.atleast_1d(t_query)
    pos = np.stack([np.interp(t_query, t_src, T_src[:, k, 3]) for k in range(3)], -1)
    yaw = np.interp(t_query, t_src, np.unwrap(yaw_of(T_src)))
    out = np.tile(np.eye(4), (len(t_query), 1, 1))
    c, s = np.cos(yaw), np.sin(yaw)
    out[:, 0, 0], out[:, 0, 1], out[:, 1, 0], out[:, 1, 1] = c, -s, s, c
    out[:, :3, 3] = pos
    return out


def future_in_ego(traj_t: np.ndarray, traj_T: np.ndarray, t0: float, horizons: np.ndarray) -> np.ndarray:
    """Actual (SLAM) future positions at t0+h expressed in the ego FLU frame at t0 -> (K, 2)."""
    T0 = interp_poses(traj_t, traj_T, np.array([t0]))[0]
    Tf = interp_poses(traj_t, traj_T, t0 + horizons)
    p = np.einsum("ij,nj->ni", inv_T(T0), np.c_[Tf[:, :3, 3], np.ones(len(Tf))])
    return p[:, :2]
