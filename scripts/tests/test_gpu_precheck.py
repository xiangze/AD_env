"""scripts/gpu_precheck.py のテスト(本物の docker / GPU は不要)。

偽の docker / nvidia-smi を PATH の先頭に置き、シナリオ(JSON)どおりの出力を返させる。
    python3 -m pytest -q scripts/tests
"""
import json
import os
import subprocess
import sys
import textwrap

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "..", "gpu_precheck.py")

FAKE_DOCKER = r'''#!/usr/bin/env python3
import json, os, sys
sc = json.load(open(os.environ["FAKE_SCENARIO"]))
a = sys.argv[1:]
cs = sc["containers"]
if a[0] == "ps":
    for c in cs:
        print(f"{c['id']}\t{c['name']}\t{c.get('service', '')}")
elif a[0] == "inspect":
    c = next(c for c in cs if c["id"] == a[-1])
    print(f"{c.get('runtime', 'runc')}|{json.dumps(c.get('device_requests'))}")
elif a[0] == "top":
    c = next(c for c in cs if c["id"] == a[1])
    print("PID")
    for p in c.get("pids", []):
        print(p)
'''

FAKE_SMI = r'''#!/usr/bin/env python3
import json, os, sys
sc = json.load(open(os.environ["FAKE_SCENARIO"]))
q = " ".join(sys.argv[1:])
if "compute-apps" in q:
    for pid, mem in sc["gpu_procs"].items():
        print(f"{pid}, {mem}")
else:
    t, u = sc["mem_total"], sc["mem_used"]
    print(f"0, {t}, {u}, {t - u}")
'''

GPU_REQ = [{"Driver": "", "Count": -1, "Capabilities": [["gpu"]]}]


def run_check(tmp_path, scenario, *args, env_extra=None, with_smi=True):
    bindir = tmp_path / "bin"
    bindir.mkdir(exist_ok=True)
    (bindir / "docker").write_text(FAKE_DOCKER)
    (bindir / "docker").chmod(0o755)
    if with_smi:
        (bindir / "nvidia-smi").write_text(FAKE_SMI)
        (bindir / "nvidia-smi").chmod(0o755)
    sc = tmp_path / "scenario.json"
    sc.write_text(json.dumps(scenario))
    # 本物の nvidia-smi / docker を拾わないよう、PATH は偽物 + python のある場所だけにする
    env = {"PATH": f"{bindir}:{os.path.dirname(sys.executable)}:/usr/bin:/bin",
           "FAKE_SCENARIO": str(sc)}
    if not with_smi:
        env["PATH"] = f"{bindir}:{os.path.dirname(sys.executable)}"
    env.update(env_extra or {})
    r = subprocess.run([sys.executable, SCRIPT, *args], capture_output=True, text=True, env=env)
    return r.returncode, r.stdout


def scenario(containers, procs, used=1000, total=12288):
    return {"containers": containers, "gpu_procs": {str(k): v for k, v in procs.items()},
            "mem_total": total, "mem_used": used}


UNIAD = {"id": "c1", "name": "uniad2", "service": "uniad2", "runtime": "nvidia", "pids": [101, 102]}
VAD = {"id": "c2", "name": "vad", "service": "vad", "device_requests": GPU_REQ, "pids": [201]}
ACADOS = {"id": "c3", "name": "acados", "service": "acados", "pids": [301]}           # GPU なし
B2D = {"id": "c4", "name": "b2d-zoo", "service": "b2d-zoo", "runtime": "nvidia", "pids": [401, 402]}


def test_ok_when_only_self_container_exists(tmp_path):
    rc, out = run_check(tmp_path, scenario([UNIAD, ACADOS], {}), "--self", "uniad2")
    assert rc == 0 and "[gpu-check] OK" in out


def test_idle_gpu_container_is_only_a_warning(tmp_path):
    rc, out = run_check(tmp_path, scenario([UNIAD, VAD], {}), "--self", "uniad2")
    assert rc == 0 and "vad: GPU を割り当て済み" in out


def test_busy_other_container_blocks(tmp_path):
    rc, out = run_check(tmp_path, scenario([UNIAD, VAD], {201: 5200}, used=6000), "--self", "uniad2")
    assert rc == 1 and "[NG]   vad: GPU プロセス 1 個・5200 MiB" in out


def test_leftover_process_in_self_blocks(tmp_path):
    # 例: b2d-zoo 内に前回の CARLA が残っている
    rc, out = run_check(tmp_path, scenario([B2D], {402: 3100}, used=3500), "--self", "b2d-zoo")
    assert rc == 1 and "前回のプロセスが残っています" in out


def test_low_free_memory_blocks(tmp_path):
    rc, out = run_check(tmp_path, scenario([B2D], {}, used=6000), "--self", "b2d-zoo", "--min-free-mb", "8000")
    assert rc == 1 and "空きメモリ 6288 MiB < 必要量 8000 MiB" in out


def test_self_matches_compose_service_label(tmp_path):
    c = dict(UNIAD, name="ad_env-uniad2-1")      # container_name なしの compose 既定名
    rc, out = run_check(tmp_path, scenario([c, VAD], {201: 900}), "--self", "uniad2")
    assert rc == 1 and "vad" in out and "self ad_env-uniad2-1" in out


def test_multiple_self_containers(tmp_path):
    head = {"id": "h", "name": "simengine-head", "service": "simengine-head", "runtime": "nvidia", "pids": [1]}
    worker = {"id": "w", "name": "simengine-worker", "service": "simengine-worker", "runtime": "nvidia", "pids": [2]}
    rc, _ = run_check(tmp_path, scenario([head, worker], {}), "--self", "simengine-head,simengine-worker")
    assert rc == 0


def test_force_and_report_do_not_block(tmp_path):
    sc = scenario([UNIAD, VAD], {201: 5200})
    rc, out = run_check(tmp_path, sc, "--self", "uniad2", env_extra={"GPU_CHECK_FORCE": "1"})
    assert rc == 0 and "GPU_CHECK_FORCE=1" in out
    rc, out = run_check(tmp_path, sc, "--report")
    assert rc == 0 and "[NG]" in out


def test_host_process_outside_containers_is_reported(tmp_path):
    rc, out = run_check(tmp_path, scenario([UNIAD], {999: 400}), "--self", "uniad2")
    assert rc == 0 and "コンテナ外の GPU プロセス 1 個・400 MiB (pid 999)" in out


def test_without_nvidia_smi_only_warns(tmp_path):
    rc, out = run_check(tmp_path, scenario([UNIAD, VAD], {}), "--self", "uniad2", with_smi=False)
    assert rc == 0 and "nvidia-smi が使えない" in out
