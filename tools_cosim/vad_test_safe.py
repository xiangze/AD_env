"""Run VAD's tools/test.py, with the motion-metric divisions made safe for small val sets.

    cd /workspace/VAD && python tools_cosim/vad_test_safe.py <config> <ckpt> [test.py args...]

Why: VADCustomNuScenesDataset.evaluate divides by the per-class counts
(gt_<cls>, cnt_ade_<cls>, cnt_fde_<cls>). On nuScenes v1.0-mini val (2 scenes) a class
can have zero matched agents, so evaluate raises ZeroDivisionError and the planning
metrics are never printed. Upstream VAD is a submodule and must not be modified, so this
wrapper rewrites only those divisions at runtime: when the denominator is 0, the metric
becomes NaN (not 0, so it cannot be mistaken for a perfect score). Everything else,
including the planning metrics, is upstream code unchanged.

Python 3.8 compatible (runs inside the vad container).
"""
from __future__ import annotations

import inspect
import os
import re
import runpy
import sys
import textwrap

VAD_ROOT = os.environ.get("VAD_ROOT", "/workspace/VAD")
_DENOM = re.compile(r"/\s*all_metric_dict\[('(?:gt|cnt_ade|cnt_fde)_'\s*\+\s*cls)\]")
_EXPECTED_REPLACEMENTS = 4  # EPA (gt), ADE (cnt_ade), FDE (cnt_fde), MR (cnt_fde)


def _nz(denominator):
    """Return the denominator, or NaN when it is zero (x / NaN == NaN)."""
    return denominator if denominator else float("nan")


def _patch_evaluate():
    from projects.mmdet3d_plugin.datasets import nuscenes_vad_dataset as mod

    cls = mod.VADCustomNuScenesDataset
    src = textwrap.dedent(inspect.getsource(cls.evaluate))
    new_src, n = _DENOM.subn(r"/ _nz(all_metric_dict[\1])", src)
    if n != _EXPECTED_REPLACEMENTS:
        raise RuntimeError(
            "vad_test_safe: expected %d divisions in evaluate(), found %d. "
            "Upstream VAD changed; update this wrapper." % (_EXPECTED_REPLACEMENTS, n)
        )
    namespace = dict(mod.__dict__)
    namespace["_nz"] = _nz
    exec(compile(new_src, inspect.getsourcefile(cls.evaluate), "exec"), namespace)
    cls.evaluate = namespace["evaluate"]
    print("[vad_test_safe] patched %d motion-metric divisions (0 count -> NaN)" % n)


def main():
    os.chdir(VAD_ROOT)
    sys.path.insert(0, VAD_ROOT)
    _patch_evaluate()
    sys.argv = [os.path.join("tools", "test.py")] + sys.argv[1:]
    runpy.run_path(sys.argv[0], run_name="__main__")


if __name__ == "__main__":
    main()
