#!/usr/bin/env python3
"""
gpu_precheck.py — GPU を使う make ターゲットの前に、ほかのコンテナが GPU を使っていないか確かめる

AD_env は GPU 1 枚(RTX 3080 Ti, 12 GB)を全コンテナで共有する。別系統の評価や学習が動いている
ところに新しい評価を重ねると、CUDA OOM で落ちるか、速度が大きく落ちる。このスクリプトは
ホスト側で実行し、次の場合に終了コード 1 で止める。

  1. これから使うコンテナ(--self)以外の GPU コンテナで、GPU プロセスが動いている
  2. --self のコンテナ自身に GPU プロセスが残っている(前回の評価や CARLA の消し忘れ)
  3. 対象 GPU の空きメモリが --min-free-mb 未満

GPU を割り当てられているが計算していないコンテナ(sleep infinity で待機中など)は警告だけ出す。

  python3 scripts/gpu_precheck.py --self uniad2 --min-free-mb 4000
  python3 scripts/gpu_precheck.py --report          # 状況の表示だけ(常に終了コード 0)

環境変数:
  GPU_CHECK_FORCE=1   問題があっても警告にとどめて続行する
  GPU_INDEX=0         メモリを見る GPU の番号(既定 0)

判定に使うもの(ホストで実行すること):
  docker ps / docker inspect / docker top   GPU を割り当てたコンテナと、その中のプロセス ID
  nvidia-smi --query-compute-apps           GPU を使っているプロセス ID と使用メモリ
  nvidia-smi --query-gpu                    空きメモリ
docker または nvidia-smi が無い環境では、その項目を飛ばして警告だけ出す。
"""
import argparse
import json
import os
import shutil
import subprocess
import sys


def run(cmd):
    """コマンドを実行して stdout を返す。失敗時は None。"""
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return r.stdout if r.returncode == 0 else None


def gpu_processes():
    """{pid: used_MiB}。nvidia-smi が無ければ None。"""
    if not shutil.which("nvidia-smi"):
        return None
    out = run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"])
    if out is None:
        return None
    procs = {}
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2 and parts[0].isdigit():
            procs[int(parts[0])] = int(parts[1]) if parts[1].isdigit() else 0
    return procs


def gpu_memory(index):
    """(total, used, free) MiB。取れなければ None。"""
    if not shutil.which("nvidia-smi"):
        return None
    out = run(["nvidia-smi", "--query-gpu=index,memory.total,memory.used,memory.free",
               "--format=csv,noheader,nounits"])
    if out is None:
        return None
    for line in out.strip().splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) == 4 and p[0] == str(index):
            return int(p[1]), int(p[2]), int(p[3])
    return None


def gpu_containers():
    """GPU を割り当てた実行中コンテナ: [{id, name, service}]。docker が無ければ None。"""
    if not shutil.which("docker"):
        return None
    out = run(["docker", "ps", "--format", '{{.ID}}\t{{.Names}}\t{{.Label "com.docker.compose.service"}}'])
    if out is None:
        return None
    result = []
    for line in out.strip().splitlines():
        cid, name, service = (line.split("\t") + ["", "", ""])[:3]
        info = run(["docker", "inspect", "--format",
                    "{{.HostConfig.Runtime}}|{{json .HostConfig.DeviceRequests}}", cid])
        if info is None:
            continue
        runtime, _, reqs = info.strip().partition("|")
        uses_gpu = runtime == "nvidia"
        try:
            for r in json.loads(reqs) or []:
                caps = [c for group in (r.get("Capabilities") or []) for c in group]
                if r.get("Driver") == "nvidia" or "gpu" in caps:
                    uses_gpu = True
        except ValueError:
            pass
        if uses_gpu:
            result.append({"id": cid, "name": name, "service": service})
    return result


def container_pids(cid):
    out = run(["docker", "top", cid, "-eo", "pid"])
    if out is None:
        return set()
    return {int(x) for x in out.split() if x.isdigit()}


def main(argv=None):
    ap = argparse.ArgumentParser(description="GPU 共有の事前チェック")
    ap.add_argument("--self", default="", help="これから使うコンテナ名/compose サービス名(カンマ区切り)")
    ap.add_argument("--min-free-mb", type=int, default=4000, help="必要な空き GPU メモリ [MiB]")
    ap.add_argument("--report", action="store_true", help="状況を表示するだけで止めない")
    a = ap.parse_args(argv)

    selves = {s.strip() for s in a.self.split(",") if s.strip()}
    force = os.environ.get("GPU_CHECK_FORCE", "0") == "1"
    index = os.environ.get("GPU_INDEX", "0")
    errors, warnings = [], []

    procs = gpu_processes()
    conts = gpu_containers()
    if procs is None:
        warnings.append("nvidia-smi が使えないため、GPU プロセスと空きメモリは確認していません")
    if conts is None:
        warnings.append("docker が使えないため、コンテナは確認していません")

    rows, claimed = [], set()
    for c in conts or []:
        pids = container_pids(c["id"]) if procs is not None else set()
        mine = {p: m for p, m in (procs or {}).items() if p in pids}
        claimed |= set(mine)
        is_self = c["name"] in selves or (c["service"] and c["service"] in selves)
        rows.append((c, is_self, mine))
        label = c["name"] + (f" ({c['service']})" if c["service"] and c["service"] != c["name"] else "")
        if mine:
            msg = f"{label}: GPU プロセス {len(mine)} 個・{sum(mine.values())} MiB 使用中"
            if is_self:
                errors.append(msg + "(このコンテナ内に前回のプロセスが残っています)")
            else:
                errors.append(msg)
        elif not is_self:
            warnings.append(f"{label}: GPU を割り当て済み(現在は GPU 計算なし)")

    host_only = {p: m for p, m in (procs or {}).items() if p not in claimed}
    if host_only:
        warnings.append(f"コンテナ外の GPU プロセス {len(host_only)} 個・{sum(host_only.values())} MiB "
                        f"(pid {', '.join(map(str, sorted(host_only)))})")

    mem = gpu_memory(index) if procs is not None else None
    if mem:
        total, used, free = mem
        if free < a.min_free_mb:
            errors.append(f"GPU {index} の空きメモリ {free} MiB < 必要量 {a.min_free_mb} MiB(使用 {used}/{total} MiB)")

    # ---- 表示 ----
    head = f"[gpu-check] self={','.join(sorted(selves)) or '-'}"
    if mem:
        head += f"  GPU{index}: free {mem[2]} / {mem[0]} MiB"
    print(head)
    for c, is_self, mine in rows:
        mark = "self " if is_self else "     "
        print(f"  {mark}{c['name']:<22} {('%d MiB' % sum(mine.values())) if mine else 'idle'}")
    for w in warnings:
        print(f"  [warn] {w}")
    for e in errors:
        print(f"  [NG]   {e}")

    if a.report or not errors:
        print("[gpu-check] OK" if not errors else "[gpu-check] (report only)")
        return 0
    if force:
        print("[gpu-check] GPU_CHECK_FORCE=1 のため続行します")
        return 0
    print("[gpu-check] 中止しました。ほかの評価を止める(make down / docker compose stop <service>)か、"
          "承知のうえで続けるなら GPU_CHECK_FORCE=1、チェック自体を外すなら GPU_CHECK=0 を付けて再実行してください。")
    return 1


if __name__ == "__main__":
    sys.exit(main())
