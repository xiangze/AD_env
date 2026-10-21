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

Usage (see ad_uniad_agent.py etc.):
    class ADUniadAgent(ADAgentMixin, UniadAgent): pass
"""
import json
import os

from trajectory_tracker import make_tracker_from_env


def _atomic_json(path, obj):
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


class ADAgentMixin:
    def setup(self, path_to_conf_file):
        super().setup(path_to_conf_file)
        self.pidcontroller = make_tracker_from_env()
        self._ad_save_images = os.environ.get("B2D_SAVE_IMAGES", "0") == "1"
        self._ad_metric_flush = max(1, int(os.environ.get("B2D_METRIC_FLUSH_STEPS", "100")))
        print(f"[AD_env] {type(self).__name__}: controller={self.pidcontroller.controller} "
              f"longitudinal={self.pidcontroller.longitudinal} save_images={self._ad_save_images}",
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

    def _ad_flush_metric_info(self):
        if getattr(self, "save_path", None) is not None and getattr(self, "metric_info", None):
            _atomic_json(self.save_path / "metric_info.json", self.metric_info)

    def destroy(self):
        try:
            if not self._ad_save_images:
                self._ad_flush_metric_info()
        finally:
            super().destroy()
