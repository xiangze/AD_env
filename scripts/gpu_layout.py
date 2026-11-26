#!/usr/bin/env python3
"""
gpu_layout.py — サービスごとの GPU 割り当て(GPU_* 変数)を 1 か所で定義・表示・検証する

compose ファイルは各サービスの NVIDIA_VISIBLE_DEVICES と deploy の device_ids を、ここに書いた
変数から決める(例: uniad2 → ${GPU_UNIAD2:-0})。値は nvidia-smi のホスト側 GPU 番号(または
UUID)のカンマ区切り、または all。コンテナ内では割り当てた GPU が 0 番から振り直される。

  python3 scripts/gpu_layout.py --show [--env-file .env]   割り当て表と検証(存在しない番号・重なり)
  python3 scripts/gpu_layout.py --suggest 2                GPU 2 枚向けの .env 行を出す

既定はすべて 0(GPU 1 枚)。旧変数(VAD_GPUS, SPARSE_GPUS, SPARSEV2_GPUS, B2D_GPUS, CL_GPUS)は
意味が同じ(NVIDIA_VISIBLE_DEVICES)なので、新変数が無ければそれを使う。UNIAD_GPUS / ALGE_GPUS /
SIME_GPUS はコンテナ内の CUDA_VISIBLE_DEVICES だった別物なので引き継がない。
"""
import argparse
import os
import shutil
import subprocess
import sys

# サービス → (変数, 旧変数, 系統)。compose ファイルの既定値と必ずそろえること(tests が確認する)。
SERVICES = {
    "uniad2":           ("GPU_UNIAD2",        None,            "nuScenes 開ループ"),
    "vad":              ("GPU_VAD",           "VAD_GPUS",      "nuScenes 開ループ"),
    "sparsedrive":      ("GPU_SPARSEDRIVE",   "SPARSE_GPUS",   "nuScenes 開ループ"),
    "sparsedrivev2":    ("GPU_SPARSEDRIVEV2", "SPARSEV2_GPUS", "NAVSIM"),
    "b2d-zoo":          ("GPU_B2D",           "B2D_GPUS",      "CARLA 閉ループ"),
    "b2d-hydranext":    ("GPU_B2D",           "B2D_GPUS",      "CARLA 閉ループ"),
    "b2d-carla":        ("GPU_B2D",           "B2D_GPUS",      "CARLA 閉ループ"),
    "b2d-nusc":         ("GPU_B2D",           "B2D_GPUS",      "CARLA 閉ループ"),
    "algengine":        ("GPU_ALGENGINE",     None,            "WorldEngine"),
    "simengine-head":   ("GPU_SIMENGINE",     None,            "WorldEngine"),
    "simengine-worker": ("GPU_SIMENGINE",     None,            "WorldEngine"),
    "hydranext":        ("GPU_LEGACY_CL",     "CL_GPUS",       "旧 CARLA"),
    "carla-server":     ("GPU_LEGACY_CL",     "CL_GPUS",       "旧 CARLA"),
}
DEFAULT = "0"


def load_env(path=None):
    """.env(KEY=VALUE、# コメント可)を読み、シェルの環境変数で上書きする(docker compose と同じ優先順)。"""
    env = {}
    if path and os.path.isfile(path):
        for line in open(path, encoding="utf-8"):
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            v = v.split(" #", 1)[0].strip().strip('"').strip("'")
            env[k.strip()] = v
    env.update({k: v for k, v in os.environ.items() if k.startswith(("GPU_", "VAD_", "SPARSE", "B2D_", "CL_"))})
    return env


def resolve(service, env):
    """サービスに割り当てる NVIDIA_VISIBLE_DEVICES の値(文字列)。"""
    var, legacy, _ = SERVICES[service]
    for k in (var, legacy):
        if k and env.get(k, "").strip():
            return env[k].strip()
    return DEFAULT


def host_gpus():
    """[(index:int, uuid:str, name:str)]。nvidia-smi が無ければ None。"""
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,name", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    gpus = []
    for line in out.strip().splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) >= 3 and p[0].isdigit():
            gpus.append((int(p[0]), p[1], p[2]))
    return gpus


def parse_ids(value, gpus=None):
    """'0,2' / 'all' / UUID → ホスト GPU 番号の集合。'none'・'void'・空 → 空集合。
    gpus(host_gpus の結果)が無いときは all を {0} とみなす。不明な番号はそのまま返す(検証は呼び出し側)。"""
    v = (value or "").strip().lower()
    if v in ("", "none", "void"):
        return set()
    if v == "all":
        return {g[0] for g in gpus} if gpus else {0}
    ids = set()
    for tok in value.split(","):
        tok = tok.strip()
        if tok.isdigit():
            ids.add(int(tok))
        elif tok:
            hit = [g[0] for g in (gpus or []) if g[1] == tok or g[1].startswith(tok)]
            ids.update(hit if hit else {tok})
    return ids


def show(env):
    gpus = host_gpus()
    n = len(gpus) if gpus is not None else None
    print(f"[gpu-layout] ホストの GPU: {n if n is not None else '不明(nvidia-smi なし)'}"
          + ("" if not gpus else "  " + ", ".join(f"{i}:{name}" for i, _, name in gpus)))
    print(f"  {'サービス':<18} {'変数':<19} {'割り当て':<10} 系統")
    problems, by_track = [], {}
    seen = set()
    for svc, (var, legacy, track) in SERVICES.items():
        val = resolve(svc, env)
        src = var if env.get(var) else (legacy if legacy and env.get(legacy) else "既定")
        print(f"  {svc:<18} {var:<19} {val:<10} {track}" + ("" if src == var else f"  ({src})"))
        ids = parse_ids(val, gpus)
        if gpus is not None:
            bad = [i for i in ids if not isinstance(i, int) or i >= len(gpus)]
            if bad and (var, val) not in seen:
                problems.append(f"{var}={val}: 存在しない GPU {bad}(コンテナが起動できません)")
        seen.add((var, val))
        by_track.setdefault(track, set()).update(i for i in ids if isinstance(i, int))
    tracks = [t for t in by_track if t != "旧 CARLA"]
    shared = [(a, b, by_track[a] & by_track[b]) for i, a in enumerate(tracks) for b in tracks[i + 1:]
              if by_track[a] & by_track[b]]
    if n and n > 1 and shared:
        for a, b, s in shared:
            print(f"  [info] {a} と {b} が GPU {sorted(s)} を共有(同時に回すと gpu-check が止めます)")
    for p in problems:
        print(f"  [NG]   {p}")
    return 1 if problems else 0


def suggest(n):
    """GPU n 枚向けの割り当て例。閉ループ(CARLA + モデル)を最優先で専有させ、残りを順に配る。"""
    if n < 1:
        raise SystemExit("--suggest には 1 以上を指定してください")
    groups = [("CARLA 閉ループ", ["GPU_B2D"]), ("nuScenes 開ループ", ["GPU_UNIAD2", "GPU_VAD", "GPU_SPARSEDRIVE"]),
              ("NAVSIM", ["GPU_SPARSEDRIVEV2"]), ("WorldEngine", ["GPU_ALGENGINE", "GPU_SIMENGINE"])]
    lines = [f"# GPU {n} 枚向けの割り当て例(scripts/gpu_layout.py --suggest {n})"]
    if n >= 5:
        lines.append("# CARLA 閉ループは 2 枚使う: コンテナ内 0 番でモデル、1 番で CARLA を描画")
    for i, (track, vars_) in enumerate(groups):
        gpu = i % n
        val = f"{gpu},{n - 1}" if (track == "CARLA 閉ループ" and n >= 5) else str(gpu)
        lines.append(f"# {track}")
        lines += [f"{v}={val}" for v in vars_]
    if n >= 5:
        lines += ["B2D_MODEL_GPU=0", "B2D_CARLA_GPU=1"]
    lines.append("GPU_LEGACY_CL=0")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description="サービスごとの GPU 割り当て")
    ap.add_argument("--env-file", default=".env")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--suggest", type=int, default=None, metavar="N")
    ap.add_argument("--get", default=None, metavar="SERVICE", help="サービスの割り当て値だけを出力")
    a = ap.parse_args(argv)
    env = load_env(a.env_file)
    if a.get:
        print(resolve(a.get, env))
        return 0
    if a.suggest is not None:
        print(suggest(a.suggest))
        return 0
    return show(env)


if __name__ == "__main__":
    sys.exit(main())
