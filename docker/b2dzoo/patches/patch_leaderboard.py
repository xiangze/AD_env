#!/usr/bin/env python3
"""Build-time patch for Bench2Drive leaderboard_evaluator.py (applied to the image copy only).

The upstream evaluator always launches CARLA itself:
    args.port = find_free_port(args.port)
    subprocess.Popen(f"{CARLA_ROOT}/CarlaUE4.sh -RenderOffScreen ... -carla-rpc-port={port}")
    time.sleep(30)

This patch keeps that default and adds CARLA_EXTERNAL=1, which skips the launch so the
evaluator connects to an already running server (`--host/--port`, e.g. the carla-server
service). If the upstream code changes, the patch fails, so the image build stops with it.

    python patch_leaderboard.py /workspace/Bench2Drive/leaderboard/leaderboard/leaderboard_evaluator.py
"""
import sys

OLD = """        self.carla_path = os.environ["CARLA_ROOT"]
        args.port = find_free_port(args.port)
        cmd1 = f"{os.path.join(self.carla_path, 'CarlaUE4.sh')} -RenderOffScreen -nosound -carla-rpc-port={args.port} -graphicsadapter={args.gpu_rank}"
        self.server = subprocess.Popen(cmd1, shell=True, preexec_fn=os.setsid)
        print(cmd1, self.server.returncode, flush=True)
        atexit.register(os.killpg, self.server.pid, signal.SIGKILL)
        time.sleep(30)
"""

NEW = """        self.carla_path = os.environ["CARLA_ROOT"]
        # [AD_env patch] CARLA_EXTERNAL=1: connect to an external CARLA server instead of launching one
        if os.environ.get("CARLA_EXTERNAL", "0") != "1":
            args.port = find_free_port(args.port)
            cmd1 = f"{os.path.join(self.carla_path, 'CarlaUE4.sh')} -RenderOffScreen -nosound -carla-rpc-port={args.port} -graphicsadapter={args.gpu_rank}"
            self.server = subprocess.Popen(cmd1, shell=True, preexec_fn=os.setsid)
            print(cmd1, self.server.returncode, flush=True)
            atexit.register(os.killpg, self.server.pid, signal.SIGKILL)
            time.sleep(int(os.environ.get("CARLA_BOOT_WAIT", "30")))
        else:
            print(f"[AD_env] CARLA_EXTERNAL=1 -> using server at {args.host}:{args.port}", flush=True)
"""

MARK = "[AD_env patch]"


def main(path: str) -> None:
    src = open(path).read()
    if MARK in src:
        print(f"already patched: {path}")
        return
    if src.count(OLD) != 1:
        sys.exit(f"patch_leaderboard: upstream _setup_simulation changed, refusing to patch {path}")
    open(path, "w").write(src.replace(OLD, NEW))
    print(f"patched: {path}")


if __name__ == "__main__":
    main(sys.argv[1])
