#!/usr/bin/env python3
"""
gpu_precheck.py — GPU を使う make ターゲットの前に、使う予定の GPU が空いているか確かめる

サービスごとの GPU 割り当ては GPU_* 変数(scripts/gpu_layout.py、.env)で決まる。GPU が 1 枚なら
全サービスがその 1 枚を共有し、複数枚なら系統ごとに分けられる。このスクリプトはホスト側で実行し、
これから使うサービス(--self)の GPU について、次の場合に終了コード 1 で止める。

  1. --self 以外のコンテナが、--self と同じ GPU で計算している(別の GPU なら止めない)
  2. --self のコンテナ自身に GPU プロセスが残っている(前回の評価や CARLA の消し忘れ)
  3. --self の GPU のどれかで、空きメモリが --min-free-mb 未満

GPU を割り当てられているが計算していないコンテナ(sleep infinity で待機中など)は、同じ GPU の
ときだけ警告する。

  python3 scripts/gpu_precheck.py --self uniad2 --min-free-mb 4000 [--env-file .env]
  python3 scripts/gpu_precheck.py --report          # 全 GPU の状況の表示だけ(常に終了コード 0)

環境変数:
  GPU_CHECK_FORCE=1   問題があっても警告にとどめて続行する

--self の GPU は、(1) 実行中の --self コンテナの device_ids / NVIDIA_VISIBLE_DEVICES、
(2) 無ければ .env とシェルの GPU_* 変数(gpu_layout.py と同じ規則)、の順で決める。
判定に使うもの(ホストで実行すること): docker ps / inspect / top、nvidia-smi。
docker または nvidia-smi が無い環境では、その項目を飛ばして警告だけ出す。
"""
import argparse
import json
import os
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gpu_layout  # noqa: E402


def run(cmd):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return r.stdout if r.returncode == 0 else None


def gpu_table():
    """[{index, uuid, total, used, free}]。nvidia-smi が無ければ None。"""
    if not shutil.which("nvidia-smi"):
        return None
    out = run(["nvidia-smi", "--query-gpu=index,uuid,memory.total,memory.used,memory.free",
               "--format=csv,noheader,nounits"])
    if out is None:
        return None
    rows = []
    for line in out.strip().splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) == 5 and p[0].isdigit():
            rows.append({"index": int(p[0]), "uuid": p[1], "total": int(p[2]), "used": int(p[3]), "free": int(p[4])})
    return rows


def gpu_processes(uuid_to_index):
    """{pid: (gpu_index, used_MiB)}。nvidia-smi が無ければ None。"""
    if not shutil.which("nvidia-smi"):
        return None
    out = run(["nvidia-smi", "--query-compute-apps=pid,used_memory,gpu_uuid", "--format=csv,noheader,nounits"])
    if out is None:
        return None
    procs = {}
    for line in out.strip().splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) >= 3 and p[0].isdigit():
            procs[int(p[0])] = (uuid_to_index.get(p[2], -1), int(p[1]) if p[1].isdigit() else 0)
    return procs


def gpu_containers(gl):
    """GPU を割り当てた実行中コンテナ: [{id, name, service, gpus:set}]。docker が無ければ None。"""
    if not shutil.which("docker"):
        return None
    out = run(["docker", "ps", "--format", '{{.ID}}\t{{.Names}}\t{{.Label "com.docker.compose.service"}}'])
    if out is None:
        return None
    result = []
    for line in out.strip().splitlines():
        cid, name, service = (line.split("\t") + ["", "", ""])[:3]
        info = run(["docker", "inspect", "--format",
                    "{{.HostConfig.Runtime}}|{{json .HostConfig.DeviceRequests}}|{{json .Config.Env}}", cid])
        if info is None:
            continue
        runtime, reqs, envs = (info.strip().split("|", 2) + ["", "", ""])[:3]
        uses_gpu, ids = runtime == "nvidia", None
        try:
            for r in json.loads(reqs) or []:
                caps = [c for group in (r.get("Capabilities") or []) for c in group]
                if r.get("Driver") == "nvidia" or "gpu" in caps:
                    uses_gpu = True
                    if r.get("DeviceIDs"):
                        ids = gpu_layout.parse_ids(",".join(r["DeviceIDs"]), gl)
                    elif r.get("Count", 0) == -1:
                        ids = gpu_layout.parse_ids("all", gl)
        except ValueError:
            pass
        if not uses_gpu:
            continue
        if ids is None:
            try:
                env = dict(e.split("=", 1) for e in (json.loads(envs) or []) if "=" in e)
            except ValueError:
                env = {}
            ids = gpu_layout.parse_ids(env.get("NVIDIA_VISIBLE_DEVICES", "all"), gl)
        result.append({"id": cid, "name": name, "service": service, "gpus": ids})
    return result


def container_pids(cid):
    out = run(["docker", "top", cid, "-eo", "pid"])
    return {int(x) for x in out.split() if x.isdigit()} if out else set()


def _fmt(ids):
    return ",".join(str(x) for x in sorted(ids, key=str)) or "-"


def main(argv=None):
    ap = argparse.ArgumentParser(description="GPU 共有の事前チェック")
    ap.add_argument("--self", default="", help="これから使うコンテナ名/compose サービス名(カンマ区切り)")
    ap.add_argument("--min-free-mb", type=int, default=4000, help="--self の各 GPU に必要な空きメモリ [MiB]")
    ap.add_argument("--env-file", default=".env", help="GPU_* 変数を読む .env")
    ap.add_argument("--report", action="store_true", help="状況を表示するだけで止めない")
    a = ap.parse_args(argv)

    selves = [s.strip() for s in a.self.split(",") if s.strip()]
    force = os.environ.get("GPU_CHECK_FORCE", "0") == "1"
    env = gpu_layout.load_env(a.env_file)
    errors, warnings, infos = [], [], []

    gpus = gpu_table()
    uuid_to_index = {g["uuid"]: g["index"] for g in gpus or []}
    gl = [(g["index"], g["uuid"], "") for g in gpus] if gpus else None
    procs = gpu_processes(uuid_to_index) if gpus is not None else None
    conts = gpu_containers(gl)
    if gpus is None or procs is None:
        warnings.append("nvidia-smi が使えないため、GPU プロセスと空きメモリは確認していません")
    if conts is None:
        warnings.append("docker が使えないため、コンテナは確認していません")

    def is_self(c):
        return c["name"] in selves or bool(c["service"] and c["service"] in selves)

    # --self の GPU: 実行中ならコンテナの実際の割り当て、無ければ GPU_* 変数
    self_gpus, src = set(), []
    for c in conts or []:
        if is_self(c):
            self_gpus |= c["gpus"]
            src.append(c["name"])
    if not src:
        for s in selves:
            if s in gpu_layout.SERVICES:
                val = gpu_layout.resolve(s, env)
                self_gpus |= gpu_layout.parse_ids(val, gl)
                src.append(f"{gpu_layout.SERVICES[s][0]}={val}")
    if not self_gpus and selves:
        self_gpus = {0}
    if gpus is not None:
        unknown = [g for g in self_gpus if g not in uuid_to_index.values()]
        if unknown:
            errors.append(f"割り当てられた GPU {_fmt(unknown)} がホストにありません(.env の GPU_* を確認、make gpu-layout)")

    rows, claimed = [], set()
    for c in conts or []:
        pids = container_pids(c["id"]) if procs is not None else set()
        mine = {p: procs[p] for p in pids if p in (procs or {})}
        claimed |= set(mine)
        me = is_self(c)
        busy = {g for g, _ in mine.values()}
        mem = sum(m for _, m in mine.values())
        label = c["name"] + (f" ({c['service']})" if c["service"] and c["service"] != c["name"] else "")
        rows.append((c, me, mem))
        if me:
            if mine:
                errors.append(f"{label}: GPU プロセス {len(mine)} 個・{mem} MiB が残っています(前回の評価や CARLA の消し忘れ)")
            continue
        overlap = (busy or c["gpus"]) & self_gpus
        if mine and overlap:
            errors.append(f"{label}: GPU {_fmt(overlap)} で計算中(プロセス {len(mine)} 個・{mem} MiB)")
        elif mine:
            infos.append(f"{label}: 別の GPU {_fmt(busy)} で計算中(影響なし)")
        elif c["gpus"] & self_gpus:
            warnings.append(f"{label}: GPU {_fmt(c['gpus'] & self_gpus)} を割り当て済み(現在は計算なし)")

    host_only = {p: v for p, v in (procs or {}).items() if p not in claimed and v[0] in self_gpus}
    if host_only:
        warnings.append(f"コンテナ外の GPU プロセス {len(host_only)} 個・{sum(m for _, m in host_only.values())} MiB "
                        f"(pid {', '.join(map(str, sorted(host_only)))})")

    for g in gpus or []:
        if g["index"] in self_gpus and g["free"] < a.min_free_mb:
            errors.append(f"GPU {g['index']} の空きメモリ {g['free']} MiB < 必要量 {a.min_free_mb} MiB"
                          f"(使用 {g['used']}/{g['total']} MiB)")

    # ---- 表示 ----
    print(f"[gpu-check] self={','.join(selves) or '-'}  GPU={_fmt(self_gpus)}" + (f"  ({'; '.join(src)})" if src else ""))
    for g in gpus or []:
        print(f"  {'*' if g['index'] in self_gpus else ' '}GPU{g['index']}: free {g['free']:>6} / {g['total']} MiB")
    for c, me, mem in rows:
        print(f"  {'self ' if me else '     '}{c['name']:<22} GPU {_fmt(c['gpus']):<6} {('%d MiB' % mem) if mem else 'idle'}")
    for i in infos:
        print(f"  [info] {i}")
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
    print("[gpu-check] 中止しました。同じ GPU を使っている評価を止める(docker compose stop <service>)、"
          ".env の GPU_* で別の GPU に割り当てる(make gpu-layout)、承知のうえで続けるなら GPU_CHECK_FORCE=1、"
          "チェック自体を外すなら GPU_CHECK=0 を付けて再実行してください。")
    return 1


if __name__ == "__main__":
    sys.exit(main())
