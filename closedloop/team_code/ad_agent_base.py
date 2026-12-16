"""
ad_agent_base.py — mixin shared by the AD_env closed-loop agents (UniAD / VAD / Hydra-NeXt)
=========================================================================================

What it changes on top of the upstream team_code agents:

1. Control: after the upstream setup(), `self.pidcontroller` is replaced by a TrajectoryTracker
   (B2D_CONTROLLER=pid|lqr|simple|acados). With `pid` the behaviour is identical to upstream,
   so the baseline and the hybrid (E2E planner + MPC/LQR) runs use the same code path.

2. Light save (UniAD / VAD): upstream save() writes 6 camera PNGs + BEV on every call, which
   fills the disk over 220 routes. By default only meta/*.json (every 10 steps) and
   metric_info.json are written; metric_info is what Bench2Drive's
   efficiency_smoothness_benchmark.py needs (20 Hz ego state). B2D_SAVE_IMAGES=1 restores the
   upstream behaviour. Hydra-NeXt's run_step writes metric_info itself and never calls save().

3. Backbone chunking (B2D_BACKBONE_CHUNK=k, default 0 = off): the image backbone runs on the
   B*N camera images k at a time instead of all at once. In eval mode the ResNet's conv and
   batch-norm layers treat each image independently, so the features are the same (up to cuDNN
   picking a different algorithm for a different batch size); only the peak activation memory
   drops. Needed to fit uniad_tiny next to Epic CARLA on a 12 GB GPU (A6 in TODO.md).

5. Tracker statistics (C3): <save>/tracker_stats.json per route — ticks by mode (tracked,
   low-speed PID, LQR fallback, PID fallback) and the solver's wall time per tick
   (TrajectoryTracker.stats()). Written with metric_info and in destroy(), also for Hydra-NeXt.

4. CUDA library warm-up (always): setup() creates the cuSOLVER / cuBLAS / cuDNN handles with tiny
   ops before the first inference. These handles are created lazily and take GPU memory outside
   PyTorch's cache; created in the middle of the first frame (torch.linalg.inv in UniAD's
   velo_update) they found no free memory next to CARLA and failed with
   CUSOLVER_STATUS_INTERNAL_ERROR. Output-neutral: the same handles, just created earlier.

6. Route for the traffic provider (C4): the leaderboard's dense route (set_global_plan, called before
   setup) goes to Lanelet2Traffic.set_route(), which the restart / approach plans follow at branches.
   The planner's own inputs are unchanged.

Usage (see ad_uniad_agent.py etc.):
    class ADUniadAgent(ADAgentMixin, UniadAgent): pass
"""
import json
import os

from trajectory_tracker import make_tracker_from_env


def _alloc_like(t, n):
    """Empty array/tensor shaped like t but with n rows (torch: new_empty, numpy: np.empty)."""
    if hasattr(t, "new_empty"):
        return t.new_empty((n,) + tuple(t.shape[1:]))
    import numpy as np
    return np.empty((n,) + tuple(t.shape[1:]), dtype=t.dtype)


def chunked_forward(forward, k):
    """Wrap a backbone forward so a batch of images is processed k images at a time.

    Each chunk's outputs are written into preallocated full-size outputs (not concatenated at
    the end, which would hold every chunk plus the copy and raise the peak). Keeps the container
    type the backbone returns: a tensor, a tuple/list of tensors, or a dict of tensors.
    Works with torch tensors and numpy arrays (the tests use numpy, no torch needed).
    """
    def wrapped(x):
        n = x.shape[0]
        if k <= 0 or n <= k:
            return forward(x)
        out = None
        for i in range(0, n, k):
            o = forward(x[i:i + k])
            if isinstance(o, dict):
                keys, parts = list(o), list(o.values())
            elif isinstance(o, (list, tuple)):
                keys, parts = None, list(o)
            else:
                keys, parts = None, [o]
            if out is None:
                kind = type(o)
                out = [_alloc_like(p, n) for p in parts]
            for dst, src in zip(out, parts):
                dst[i:i + src.shape[0]] = src
            del o, parts
        if kind is dict:
            return dict(zip(keys, out))
        if issubclass(kind, (list, tuple)):
            return kind(out)
        return out[0]

    return wrapped


def warm_up_cuda_libraries():
    """Create the lazily-initialised CUDA library handles now (see the module docstring, 4.)."""
    try:
        import torch
    except ImportError:
        return False
    if not torch.cuda.is_available():
        return False
    with torch.no_grad():
        eye = torch.eye(4, device="cuda")
        torch.linalg.inv(eye)                                   # cuSOLVER
        eye @ eye                                               # cuBLAS
        torch.nn.functional.conv2d(torch.zeros(1, 1, 8, 8, device="cuda"),
                                   torch.zeros(1, 1, 3, 3, device="cuda"))   # cuDNN
        torch.cuda.synchronize()
    return True


def chunk_backbone(model, k):
    """Apply chunked_forward to model.img_backbone (UniAD / VAD / Hydra-NeXt). Returns True if applied."""
    backbone = getattr(model, "img_backbone", None)
    if k <= 0 or backbone is None:
        return False
    if backbone.training:
        raise RuntimeError("B2D_BACKBONE_CHUNK needs the backbone in eval mode (batch norm must not use batch stats)")
    backbone.forward = chunked_forward(backbone.forward, k)
    return True


def _atomic_json(path, obj):
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


class ADAgentMixin:
    def set_global_plan(self, global_plan_gps, global_plan_world_coord):
        super().set_global_plan(global_plan_gps, global_plan_world_coord)
        self._ad_route = list(global_plan_world_coord)      # before the base class downsamples it

    def setup(self, path_to_conf_file):
        super().setup(path_to_conf_file)
        self.pidcontroller = make_tracker_from_env()
        if self.pidcontroller.traffic is not None:
            self.pidcontroller.traffic.set_route(getattr(self, "_ad_route", None))
        self._ad_save_images = os.environ.get("B2D_SAVE_IMAGES", "0") == "1"
        self._ad_metric_flush = max(1, int(os.environ.get("B2D_METRIC_FLUSH_STEPS", "100")))
        warmed = warm_up_cuda_libraries()
        chunk = int(os.environ.get("B2D_BACKBONE_CHUNK", "0") or 0)
        chunked = chunk_backbone(getattr(self, "model", None), chunk)
        print(f"[AD_env] {type(self).__name__}: controller={self.pidcontroller.controller} "
              f"longitudinal={self.pidcontroller.longitudinal} save_images={self._ad_save_images} "
              f"backbone_chunk={chunk if chunked else 0} cuda_warmup={warmed}",
              flush=True)

    # ---- light save ----------------------------------------------------------
    def save(self, tick_data):
        if self._ad_save_images:
            return super().save(tick_data)
        if getattr(self, "save_path", None) is None:
            return
        if self.step % 10 == 0 and getattr(self, "pid_metadata", None) is not None:
            meta_dir = self.save_path / "meta"
            meta_dir.mkdir(exist_ok=True)
            _atomic_json(meta_dir / ("%04d.json" % (self.step // 10)), self.pid_metadata)
        if self.step % self._ad_metric_flush == 0:
            self._ad_flush_metric_info()
            self._ad_flush_tracker_stats()

    def _ad_flush_metric_info(self):
        if getattr(self, "save_path", None) is not None and getattr(self, "metric_info", None):
            _atomic_json(self.save_path / "metric_info.json", self.metric_info)

    def _ad_flush_tracker_stats(self):
        tracker = getattr(self, "pidcontroller", None)
        if getattr(self, "save_path", None) is not None and hasattr(tracker, "stats"):
            _atomic_json(self.save_path / "tracker_stats.json", tracker.stats())

    def destroy(self):
        try:
            if not self._ad_save_images:
                self._ad_flush_metric_info()
            self._ad_flush_tracker_stats()
        finally:
            super().destroy()
