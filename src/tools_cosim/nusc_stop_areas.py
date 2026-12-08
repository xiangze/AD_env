"""nusc_stop_areas.py — nuScenes stop lines around each frame, in the plan's frame (C4 offline provider).

    # in the uniad2 container (nuscenes-devkit), with the plan's tokens:
    python tools_cosim/nusc_stop_areas.py --dataroot data/nuscenes --version v1.0-mini \
        --plan work_dirs/uniad_plan_rec.npz --out work_dirs/stop_areas.npz \
        [--check-gt work_dirs/vad_planning_inputs.npz]

Source of truth (docs/c4_traffic_rules.md): the nuScenes map expansion's `stop_line` layer. Each
record is a polygon with a type (TRAFFIC_LIGHT, STOP_SIGN, PED_CROSSING, TURN_STOP, YIELD).
nuScenes has no traffic-light colours and no speed limits, so offline only the geometry of the
stop lines can be tested; which types count as "must stop" is decided by the consumer.

Frame: VAD's planning output (and its GT trajectory) has the ego centre as origin and the LIDAR_TOP
axes [x right, y forward]; extract_plan.py converts it to [X forward, Y left] = [y, -x]. The
polygons are transformed global -> ego (ego_pose of LIDAR_TOP's sample_data) -> rotated by the
LIDAR_TOP rotation only (no sensor translation) -> [y, -x], so they share the plan's origin and
axes. Checked against VAD's recorded GT (--check-gt): including the sensor translation gives a
constant ~0.9 m offset, without it the residual is a few cm. Use VAD plans with these areas;
UniAD's plan.npz has x mirrored (C2 in docs/baseline.md) and needs that undone first.

--check-gt compares the ground-truth future (the ego poses 0.5 .. 3.0 s ahead, transformed the same
way) with the GT trajectories recorded by record_planning_inputs.py for VAD (LIDAR_TOP frame,
dataset order; only samples VAD marks fut_valid). A match confirms both the frame conversion and that the plan's frames are in the
same order as the recorded samples.

Output npz: token (T,), area_frame (A,), area_kind (A,), area_offsets (A+1,), vertices (V, 2).
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np


def _quat_yaw_matrix(q):
    """Rotation matrix (3, 3) of a [w, x, y, z] quaternion."""
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def global_to_plan(nusc, sample_token):
    """Function mapping global (N, 2) xy to the plan frame [X forward, Y left] of that sample."""
    sd = nusc.get("sample_data", nusc.get("sample", sample_token)["data"]["LIDAR_TOP"])
    pose = nusc.get("ego_pose", sd["ego_pose_token"])
    cs = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
    R_e, t_e = _quat_yaw_matrix(pose["rotation"]), np.asarray(pose["translation"])
    R_l = _quat_yaw_matrix(cs["rotation"])

    def f(xy):
        xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        p = np.column_stack([xy, np.full(len(xy), t_e[2])])          # map z at the ego's height
        ego = (p - t_e) @ R_e                                         # global -> ego
        lid = ego @ R_l                                               # ego origin, LIDAR_TOP axes [x right, y fwd]
        return np.column_stack([lid[:, 1], -lid[:, 0]])               # -> [X forward, Y left]
    return f


def gt_future(nusc, sample_token, n=6):
    """The ego positions of the next n samples (0.5 s apart), global xy; None if the scene ends."""
    out, s = [], nusc.get("sample", sample_token)
    for _ in range(n):
        if not s["next"]:
            return None
        s = nusc.get("sample", s["next"])
        sd = nusc.get("sample_data", s["data"]["LIDAR_TOP"])
        out.append(nusc.get("ego_pose", sd["ego_pose_token"])["translation"][:2])
    return np.asarray(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataroot", required=True)
    ap.add_argument("--version", default="v1.0-mini")
    ap.add_argument("--plan", required=True, help="plan.npz with tokens (e.g. uniad_plan_rec.npz)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--radius", type=float, default=50.0, help="[m] stop lines whose records are this close")
    ap.add_argument("--check-gt", default=None, help="vad_planning_inputs.npz (GT in LIDAR_TOP, dataset order)")
    a = ap.parse_args(argv)

    from nuscenes.nuscenes import NuScenes
    from nuscenes.map_expansion.map_api import NuScenesMap

    nusc = NuScenes(version=a.version, dataroot=a.dataroot, verbose=False)
    tokens = [str(t) for t in np.load(a.plan)["token"]]
    if not all(tokens):
        sys.exit(f"{a.plan} has empty tokens; use a plan with nuScenes sample tokens (UniAD's)")
    maps = {}
    frame_idx, kinds, offsets, verts = [], [], [0], []
    gt_err = []
    if a.check_gt:
        rec = np.load(a.check_gt)
        gt_ref, gt_valid = rec["gt"], rec["valid"]
    else:
        gt_ref = gt_valid = None
    for i, tok in enumerate(tokens):
        scene = nusc.get("scene", nusc.get("sample", tok)["scene_token"])
        loc = nusc.get("log", scene["log_token"])["location"]
        if loc not in maps:
            maps[loc] = NuScenesMap(dataroot=a.dataroot, map_name=loc)
        m = maps[loc]
        to_plan = global_to_plan(nusc, tok)
        sd = nusc.get("sample_data", nusc.get("sample", tok)["data"]["LIDAR_TOP"])
        x, y = nusc.get("ego_pose", sd["ego_pose_token"])["translation"][:2]
        for rec_tok in m.get_records_in_radius(x, y, a.radius, ["stop_line"])["stop_line"]:
            rec = m.get("stop_line", rec_tok)
            poly = m.extract_polygon(rec["polygon_token"])
            xy = np.asarray(poly.exterior.coords)[:-1, :2]
            frame_idx.append(i)
            kinds.append(rec["stop_line_type"])
            verts.append(to_plan(xy))
            offsets.append(offsets[-1] + len(xy))
        if gt_ref is not None and gt_valid[i]:
            fut = gt_future(nusc, tok, gt_ref.shape[1])
            if fut is not None:
                p = to_plan(fut)                                      # [X fwd, Y left]
                lidar = np.column_stack([-p[:, 1], p[:, 0]])          # back to LIDAR_TOP [x right, y fwd]
                gt_err.append(float(np.abs(lidar - gt_ref[i]).max()))

    np.savez(a.out, token=np.asarray(tokens), area_frame=np.asarray(frame_idx, dtype=np.int64),
             area_kind=np.asarray(kinds), area_offsets=np.asarray(offsets, dtype=np.int64),
             vertices=np.concatenate(verts) if verts else np.zeros((0, 2)))
    types, counts = np.unique(kinds, return_counts=True) if kinds else ([], [])
    print(f"[nusc_stop_areas] {len(tokens)} frames, {len(kinds)} stop lines within {a.radius} m: "
          + ", ".join(f"{t} {c}" for t, c in zip(types, counts)) + f" -> {a.out}")
    if gt_ref is not None:
        e = np.asarray(gt_err)
        print(f"[nusc_stop_areas] GT check vs {os.path.basename(a.check_gt)}: {len(e)} frames, "
              f"max |diff| {e.max():.4f} m, median {np.median(e):.4f} m")


if __name__ == "__main__":
    main()
