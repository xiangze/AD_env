"""Self-check for the b2dzoo image (run inside b2d-zoo or b2d-hydranext).

    python /workspace/tools/verify_env.py [--model uniad_tiny|uniad_base|vad|hydranext]

  1. torch / CUDA / numpy pins
  2. which tree is active (ZOO_ROOT) and that `mmcv` is imported from it (not from PyPI)
  3. CUDA op check: multi-scale deformable attention, CUDA kernel vs PyTorch reference
  4. carla client wheel, CARLA_ROOT (CarlaUE4.sh, PythonAPI agents), Vulkan ICD
  5. Bench2Drive leaderboard / team_code links, AD_env trajectory tracker
  6. (with --model) build the model from the B2D config and load the checkpoint on the GPU
"""
import argparse
import glob
import os
import shutil
import subprocess
import sys

ok = True


def check(name, fn):
    global ok
    try:
        msg = fn()
        print(f"[ OK ] {name}" + (f": {msg}" if msg else ""))
    except Exception as e:  # noqa: BLE001
        ok = False
        print(f"[FAIL] {name}: {type(e).__name__}: {e}")


def warn(name, msg):
    print(f"[WARN] {name}: {msg}")


def _torch():
    import numpy
    import torch
    assert numpy.__version__ == "1.20.0", f"numpy {numpy.__version__} (need 1.20.0)"
    s = f"torch {torch.__version__} cuda {torch.version.cuda}, numpy {numpy.__version__}, cuda available={torch.cuda.is_available()}"
    if torch.cuda.is_available():
        s += f", {torch.cuda.get_device_name(0)} sm_{''.join(map(str, torch.cuda.get_device_capability(0)))}"
    return s


def _tree():
    import mmcv
    zoo = os.path.realpath(os.environ["ZOO_ROOT"])
    src = os.path.realpath(os.path.dirname(mmcv.__file__))
    assert src.startswith(zoo), f"mmcv imported from {src}, expected under {zoo}"
    so = glob.glob(os.path.join(zoo, "mmcv", "_ext*.so"))
    assert so, "mmcv/_ext*.so missing (CUDA ops not built for this tree; BUILD_ZOOS?)"
    return f"ZOO_ROOT={zoo}, {os.path.basename(so[0])}"


def _msda():
    import torch
    from mmcv.ops.multi_scale_deform_attn import (MultiScaleDeformableAttnFunction,
                                                  multi_scale_deformable_attn_pytorch)
    if not torch.cuda.is_available():
        return "skipped (no GPU)"
    torch.manual_seed(0)
    bs, nh, c, nl, npnt, nq = 1, 2, 8, 2, 2, 5
    shapes = torch.tensor([[6, 4], [3, 2]], dtype=torch.long, device="cuda")
    start = torch.cat((shapes.new_zeros((1,)), shapes.prod(1).cumsum(0)[:-1]))
    nk = int(shapes.prod(1).sum())
    value = torch.rand(bs, nk, nh, c, device="cuda")
    loc = torch.rand(bs, nq, nh, nl, npnt, 2, device="cuda")
    w = torch.rand(bs, nq, nh, nl, npnt, device="cuda")
    w = w / w.sum((-1, -2), keepdim=True)
    out_cuda = MultiScaleDeformableAttnFunction.apply(value, shapes, start, loc, w, 64)
    out_ref = multi_scale_deformable_attn_pytorch(value, shapes, loc, w)
    err = (out_cuda - out_ref).abs().max().item()
    assert err < 1e-4, f"max abs err {err}"
    return f"CUDA kernel matches PyTorch reference (max err {err:.1e})"


def _carla():
    import carla
    root = os.environ.get("CARLA_ROOT", "/opt/carla")
    s = f"carla client {getattr(carla, '__file__', '')}"
    if os.path.isfile(os.path.join(root, "CarlaUE4.sh")):
        import agents.navigation.global_route_planner  # noqa: F401  (PythonAPI/carla on PYTHONPATH)
        s += f"; server at {root}, PythonAPI agents OK"
        if not glob.glob(os.path.join(root, "CarlaUE4/Content/Carla/Maps/Town12*")):
            warn("CARLA", "Town12 not found: AdditionalMaps may be missing (re-run make b2d-carla)")
    else:
        warn("CARLA", f"{root}/CarlaUE4.sh not found -> make b2d-carla (needed for closed-loop runs)")
    return s


def _vulkan():
    # VK_ICD_FILENAMES (set in compose/b2dzoo.yml) overrides the toolkit-injected ICD file
    icds = [f for f in os.environ.get("VK_ICD_FILENAMES", "").split(":") if f]
    icds += glob.glob("/usr/share/vulkan/icd.d/nvidia_icd.json") + glob.glob("/etc/vulkan/icd.d/nvidia_icd.json")
    if not icds:
        warn("Vulkan", "nvidia_icd.json not injected; set NVIDIA_DRIVER_CAPABILITIES=all (CARLA renders with Vulkan)")
        return "no NVIDIA ICD"
    if shutil.which("vulkaninfo"):
        # plain vulkaninfo: the Ubuntu 20.04 build (1.2.131) has no --summary and prints usage instead
        r = subprocess.run(["vulkaninfo"], capture_output=True, text=True, timeout=60)
        dev = [l.strip() for l in r.stdout.splitlines() if "deviceName" in l]
        assert r.returncode == 0 and dev, (
            f"vulkaninfo rc={r.returncode}, no device ({icds[0]}): "
            + (r.stderr.strip().splitlines() or ["no stderr"])[-1]
            + " -- CARLA cannot start without Vulkan")
        return f"{icds[0]}; {dev[0]}"
    return icds[0]


def _leaderboard():
    b2d = os.environ.get("BENCH2DRIVE_ROOT", "/workspace/Bench2Drive")
    link = os.path.realpath(os.path.join(b2d, "Bench2DriveZoo"))
    assert link == os.path.realpath(os.environ["ZOO_ROOT"]), f"Bench2DriveZoo -> {link}"
    ev = open(os.path.join(b2d, "leaderboard/leaderboard/leaderboard_evaluator.py")).read()
    assert "[AD_env patch]" in ev, "leaderboard_evaluator.py not patched (CARLA_EXTERNAL support)"
    tc = os.path.join(b2d, "leaderboard/team_code")
    need = ["pid_controller.py", "trajectory_tracker.py", "ad_agent_base.py"]
    miss = [f for f in need if not os.path.exists(os.path.join(tc, f))]
    assert not miss, f"team_code links missing: {miss}"
    import py_trees  # noqa: F401
    import srunner  # noqa: F401
    return f"Bench2DriveZoo -> {link}; team_code has {len(os.listdir(tc))} files"


def _tracker():
    import numpy as np
    from trajectory_tracker import TrajectoryTracker
    wp = np.array([[0.05 * k * k, 3.0 * k] for k in range(1, 7)])
    res = []
    for c in ("pid", "lqr", "simple") + (("acados",) if os.path.isdir("/opt/acados/lib") else ()):
        s, t, b, m = TrajectoryTracker(controller=c, steer_rate_max=0).control_pid(wp, np.float64(6.0), wp[-1])
        res.append(f"{c}:steer={s:+.3f}({m.get('tracker_mode', c)})")
    return ", ".join(res)


MODELS = {
    "uniad_tiny": ("b2dzoo", "adzoo/uniad/configs/stage2_e2e/tiny_e2e_b2d.py", "uniad_tiny_b2d.pth"),
    "uniad_base": ("b2dzoo", "adzoo/uniad/configs/stage2_e2e/base_e2e_b2d.py", "uniad_base_b2d.pth"),
    "vad": ("b2dzoo", "adzoo/vad/configs/VAD/VAD_base_e2e_b2d.py", "vad_b2d_base.pth"),
    "hydranext": ("hydranext", "adzoo/vad/configs/hydra_next/hydra_next_eval.py", "hydra_next.pth"),
}


def _model(name):
    def run():
        import torch
        from mmcv import Config
        from mmcv.models import build_model
        from mmcv.utils import load_checkpoint
        zoo, cfg_rel, ck = MODELS[name]
        assert os.path.basename(os.environ["ZOO_ROOT"]) == zoo, f"{name} needs the {zoo} service"
        os.chdir(os.environ.get("BENCH2DRIVE_ROOT", "/workspace/Bench2Drive"))   # configs use paths relative to it
        cfg = Config.fromfile(os.path.join("Bench2DriveZoo", cfg_rel))
        if name.startswith("uniad"):
            cfg.model["motion_head"]["anchor_info_path"] = os.path.join("Bench2DriveZoo", cfg.model["motion_head"]["anchor_info_path"])
        model = build_model(cfg.model, train_cfg=cfg.get("train_cfg"), test_cfg=cfg.get("test_cfg"))
        n = sum(p.numel() for p in model.parameters()) / 1e6
        ckpt = os.path.join(os.environ.get("CKPT_DIR", "/workspace/ckpts"), ck)
        if not os.path.isfile(ckpt):
            return f"built {type(model).__name__} ({n:.1f}M params); checkpoint {ckpt} missing -> make b2d-weights"
        load_checkpoint(model, ckpt, map_location="cpu", strict=True)
        if torch.cuda.is_available():
            model.cuda().eval()
            mem = torch.cuda.memory_allocated() / 2**30
            return f"{type(model).__name__} {n:.1f}M params, strict load OK, {mem:.2f} GiB on GPU"
        return f"{type(model).__name__} {n:.1f}M params, strict load OK (CPU)"
    return run


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=sorted(MODELS), default=None)
    a = ap.parse_args()
    check("torch / numpy", _torch)
    check("code tree", _tree)
    check("CUDA op (ms_deform_attn)", _msda)
    check("CARLA", _carla)
    check("Vulkan", _vulkan)
    check("Bench2Drive leaderboard", _leaderboard)
    check("trajectory tracker", _tracker)
    if a.model:
        check(f"model {a.model}", _model(a.model))
    sys.exit(0 if ok else 1)
