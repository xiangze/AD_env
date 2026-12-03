"""Record the inputs of UniAD's / VAD's open-loop planning metric, sample by sample (C2).

    # UniAD (its test.py only runs distributed, so one torchrun process like uniad_dist_eval.sh):
    cd /workspace/UniAD && torchrun --nproc_per_node=1 tools_cosim/record_planning_inputs.py \
        uniad work_dirs/uniad_planning_inputs.npz tools/test.py <cfg> <ckpt> --launcher pytorch
    # VAD (single process; vad_test_safe.py's evaluate patch is applied too):
    cd /workspace/VAD && python tools_cosim/record_planning_inputs.py \
        vad work_dirs/vad_planning_inputs.npz tools/test.py <cfg> <ckpt> --launcher none

Why: the planning metric needs ground truth that exists only inside the test loop (UniAD: the
GT trajectory, its mask and the future occupancy grid; VAD: the GT trajectory and the GT agent
boxes). Upstream drops it before writing results. To score another trajectory for the same
samples (the one a tracking controller actually drove, score_tracked.py), this wrapper records
exactly what upstream passes to its metric, in dataset order, and saves it with the upstream
predicted trajectory. Upstream code is not modified: the metric method is wrapped at runtime and
still runs unchanged, so the printed metrics are the normal ones.

Python 3.8 compatible (runs inside the uniad2 / vad containers).
"""
from __future__ import annotations

import atexit
import os
import runpy
import sys

import numpy as np

_RECORDS = []


def _np(t):
    return t.detach().cpu().numpy()


def _patch_uniad():
    from projects.mmdet3d_plugin.uniad.dense_heads.planning_head_plugin import planning_metrics as mod

    orig = mod.PlanningMetric.update

    def update(self, trajs, gt_trajs, gt_trajs_mask, segmentation):
        # record before calling: upstream update() negates x in place
        assert trajs.shape[0] == 1, "record_planning_inputs: batch size 1 expected"
        _RECORDS.append({
            "pred": _np(trajs[0]).astype(np.float64),
            "gt": _np(gt_trajs[0]).astype(np.float64),
            "mask": _np(gt_trajs_mask[0]).astype(np.float64),
            "seg": _np(segmentation[0]).astype(bool),
        })
        return orig(self, trajs, gt_trajs, gt_trajs_mask, segmentation)

    mod.PlanningMetric.update = update


def _patch_vad():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import vad_test_safe
    vad_test_safe._patch_evaluate()   # mini val: 0-count divisions -> NaN (planning untouched)
    import importlib
    # the package's __init__ re-exports the class VAD under the module's name, so import the module itself
    mod = importlib.import_module("projects.mmdet3d_plugin.VAD.VAD")

    orig = mod.VAD.compute_planner_metric_stp3

    def compute(self, pred_ego_fut_trajs, gt_ego_fut_trajs, gt_agent_boxes, gt_agent_feats,
                fut_valid_flag):
        _RECORDS.append({
            "pred": _np(pred_ego_fut_trajs[0]).astype(np.float64),
            "gt": _np(gt_ego_fut_trajs[0]).astype(np.float64),
            "boxes": _np(gt_agent_boxes.tensor).astype(np.float64),
            "box_dim": int(gt_agent_boxes.box_dim),
            "with_yaw": bool(gt_agent_boxes.with_yaw),
            "feats": _np(gt_agent_feats[0]).astype(np.float64),
            "valid": bool(fut_valid_flag),
        })
        return orig(self, pred_ego_fut_trajs, gt_ego_fut_trajs, gt_agent_boxes, gt_agent_feats,
                    fut_valid_flag)

    mod.VAD.compute_planner_metric_stp3 = compute


def save(model, path, records):
    """Write the records as flat arrays (variable-length VAD boxes as one array + offsets)."""
    if not records:
        raise RuntimeError("record_planning_inputs: the planning metric was never called")
    out = {"model": np.array(model), "pred": np.stack([r["pred"] for r in records]),
           "gt": np.stack([r["gt"] for r in records])}
    if model == "uniad":
        out["mask"] = np.stack([r["mask"] for r in records])
        out["seg"] = np.packbits(np.stack([r["seg"] for r in records]), axis=-1)
        out["seg_shape"] = np.array(np.stack([r["seg"] for r in records]).shape)
    else:
        out["valid"] = np.array([r["valid"] for r in records])
        out["box_dim"] = np.array([r["box_dim"] for r in records])
        out["with_yaw"] = np.array([r["with_yaw"] for r in records])
        out["box_offsets"] = np.cumsum([0] + [len(r["boxes"]) for r in records])
        out["boxes"] = np.concatenate([r["boxes"] for r in records]) if out["box_offsets"][-1] else \
            np.zeros((0, records[0]["boxes"].shape[1]))
        out["feats"] = np.concatenate([r["feats"] for r in records]) if out["box_offsets"][-1] else \
            np.zeros((0, records[0]["feats"].shape[1]))
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, **out)
    os.replace(tmp, path)
    print("[record_planning_inputs] %d samples -> %s" % (len(records), path), flush=True)


def main(argv):
    if len(argv) < 3 or argv[0] not in ("uniad", "vad"):
        sys.exit(__doc__)
    model, path, script = argv[0], argv[1], argv[2]
    root = os.getcwd()
    sys.path.insert(0, root)
    (_patch_uniad if model == "uniad" else _patch_vad)()

    def _save():
        if int(os.environ.get("RANK", "0")) == 0:
            save(model, path, _RECORDS)

    atexit.register(_save)
    sys.argv = [script] + argv[3:]
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main(sys.argv[1:])
