"""scripts/gpu_precheck.py / gpu_layout.py のテスト(本物の docker / GPU は不要)。

偽の docker / nvidia-smi を PATH の先頭に置き、シナリオ(JSON)どおりの出力を返させる。
    python3 -m pytest -q scripts/tests
"""
import json
import os
import shutil
import subprocess
import sys

import pytest
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
SCRIPT = os.path.join(REPO, "scripts", "gpu_precheck.py")
LAYOUT = os.path.join(REPO, "scripts", "gpu_layout.py")
sys.path.insert(0, os.path.join(REPO, "scripts"))
import gpu_layout  # noqa: E402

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
    env = [f"NVIDIA_VISIBLE_DEVICES={c['nvd']}"] if "nvd" in c else []
    print(f"{c.get('runtime', 'runc')}|{json.dumps(c.get('device_requests'))}|{json.dumps(env)}")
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
gpus = sc["gpus"]          # [[total, used], ...]
if "compute-apps" in q:
    for pid, (gpu, mem) in sc["gpu_procs"].items():
        print(f"{pid}, {mem}, GPU-{gpu:04d}")
elif "index,uuid,name" in q:
    for i, _ in enumerate(gpus):
        print(f"{i}, GPU-{i:04d}, NVIDIA GeForce RTX 3080 Ti")
else:
    for i, (t, u) in enumerate(gpus):
        print(f"{i}, GPU-{i:04d}, {t}, {u}, {t - u}")
'''


def run_tool(tmp_path, script, scenario, *args, env_extra=None, with_smi=True, env_file=""):
    bindir = tmp_path / "bin"
    bindir.mkdir(exist_ok=True)
    (bindir / "docker").write_text(FAKE_DOCKER)
    (bindir / "docker").chmod(0o755)
    if with_smi:
        (bindir / "nvidia-smi").write_text(FAKE_SMI)
        (bindir / "nvidia-smi").chmod(0o755)
    elif (bindir / "nvidia-smi").exists():
        (bindir / "nvidia-smi").unlink()
    sc = tmp_path / "scenario.json"
    sc.write_text(json.dumps(scenario))
    ef = tmp_path / "test.env"
    ef.write_text(env_file)
    env = {"PATH": f"{bindir}:{os.path.dirname(sys.executable)}", "FAKE_SCENARIO": str(sc)}
    env.update(env_extra or {})
    r = subprocess.run([sys.executable, script, "--env-file", str(ef), *args],
                       capture_output=True, text=True, env=env)
    return r.returncode, r.stdout + r.stderr


def check(tmp_path, scenario, *args, **kw):
    return run_tool(tmp_path, SCRIPT, scenario, *args, **kw)


def scenario(containers, procs, gpus=((12288, 1000),)):
    return {"containers": containers, "gpus": [list(g) for g in gpus],
            "gpu_procs": {str(k): list(v) for k, v in procs.items()}}


def cont(cid, name, gpus="0", pids=(), via="device_ids"):
    c = {"id": cid, "name": name, "service": name, "pids": list(pids)}
    if via == "device_ids":
        c["device_requests"] = [{"Driver": "nvidia", "DeviceIDs": [gpus], "Capabilities": [["gpu"]]}]
    elif via == "count_all":
        c["device_requests"] = [{"Driver": "nvidia", "Count": -1, "Capabilities": [["gpu"]]}]
    else:  # runtime: nvidia + NVIDIA_VISIBLE_DEVICES
        c["runtime"], c["nvd"] = "nvidia", gpus
    return c


ONE = ((12288, 1000),)
TWO = ((12288, 1000), (12288, 1000))


# ---------------------------------------------------------------- 1 枚(既定)
def test_single_gpu_ok_when_only_self(tmp_path):
    rc, out = check(tmp_path, scenario([cont("c1", "uniad2", pids=[101])], {}), "--self", "uniad2")
    assert rc == 0 and "[gpu-check] OK" in out and "GPU=0" in out


def test_single_gpu_busy_other_blocks(tmp_path):
    sc = scenario([cont("c1", "uniad2"), cont("c2", "vad", pids=[201])], {201: (0, 5200)}, ONE)
    rc, out = check(tmp_path, sc, "--self", "uniad2")
    assert rc == 1 and "vad: GPU 0 で計算中" in out


def test_idle_container_on_same_gpu_only_warns(tmp_path):
    rc, out = check(tmp_path, scenario([cont("c1", "uniad2"), cont("c2", "vad")], {}), "--self", "uniad2")
    assert rc == 0 and "vad: GPU 0 を割り当て済み" in out


def test_leftover_process_in_self_blocks(tmp_path):
    sc = scenario([cont("c4", "b2d-zoo", pids=[401, 402])], {402: (0, 3100)})
    rc, out = check(tmp_path, sc, "--self", "b2d-zoo")
    assert rc == 1 and "前回の評価や CARLA の消し忘れ" in out


def test_low_free_memory_blocks(tmp_path):
    rc, out = check(tmp_path, scenario([cont("c4", "b2d-zoo")], {}, ((12288, 6000),)),
                    "--self", "b2d-zoo", "--min-free-mb", "8000")
    assert rc == 1 and "GPU 0 の空きメモリ 6288 MiB < 必要量 8000 MiB" in out


# ---------------------------------------------------------------- 複数枚
def test_busy_container_on_other_gpu_does_not_block(tmp_path):
    sc = scenario([cont("c1", "uniad2", "0"), cont("c4", "b2d-zoo", "1", pids=[401])], {401: (1, 9000)}, TWO)
    rc, out = check(tmp_path, sc, "--self", "uniad2")
    assert rc == 0 and "別の GPU 1 で計算中(影響なし)" in out


def test_overlap_on_one_of_several_gpus_blocks(tmp_path):
    # b2d-zoo が GPU 0,1 を持ち、GPU 1 で vad が計算中
    sc = scenario([cont("c4", "b2d-zoo", "0,1"), cont("c2", "vad", "1", pids=[201], via="env")],
                  {201: (1, 4000)}, TWO)
    rc, out = check(tmp_path, sc, "--self", "b2d-zoo")
    assert rc == 1 and "vad: GPU 1 で計算中" in out and "GPU=0,1" in out


def test_self_gpus_from_env_file_when_not_running(tmp_path):
    # b2d-zoo はまだ起動していない → .env の GPU_B2D=1 を使う。GPU 0 の uniad2 は無関係
    sc = scenario([cont("c1", "uniad2", "0", pids=[101])], {101: (0, 7000)}, TWO)
    rc, out = check(tmp_path, sc, "--self", "b2d-zoo", env_file="GPU_B2D=1\n")
    assert rc == 0 and "GPU_B2D=1" in out and "GPU=1" in out


def test_legacy_variable_is_used_when_new_one_is_empty(tmp_path):
    sc = scenario([cont("c2", "vad", "1", pids=[201])], {201: (1, 4000)}, TWO)
    rc, out = check(tmp_path, sc, "--self", "sparsedrivev2", env_file="SPARSEV2_GPUS=1\n")
    assert rc == 1 and "GPU_SPARSEDRIVEV2=1" in out and "vad: GPU 1 で計算中" in out


def test_memory_checked_on_every_self_gpu(tmp_path):
    sc = scenario([], {}, ((12288, 1000), (12288, 11000)))
    rc, out = check(tmp_path, sc, "--self", "b2d-zoo", env_file="GPU_B2D=0,1\n")
    assert rc == 1 and "GPU 1 の空きメモリ" in out and "GPU 0 の空きメモリ" not in out


def test_assigned_gpu_missing_on_host(tmp_path):
    rc, out = check(tmp_path, scenario([], {}, ONE), "--self", "b2d-zoo", env_file="GPU_B2D=1\n")
    assert rc == 1 and "がホストにありません" in out


def test_count_all_container_overlaps_everything(tmp_path):
    sc = scenario([cont("c9", "other", via="count_all", pids=[901])], {901: (1, 3000)}, TWO)
    rc, out = check(tmp_path, sc, "--self", "uniad2", env_file="GPU_UNIAD2=1\n")
    assert rc == 1 and "other: GPU 1 で計算中" in out


def test_multiple_self_containers_and_compose_names(tmp_path):
    head = cont("h", "ad_env-simengine-head-1", "1")
    head["service"] = "simengine-head"
    rc, out = check(tmp_path, scenario([head], {}, TWO), "--self", "simengine-head,simengine-worker")
    assert rc == 0 and "self ad_env-simengine-head-1" in out


def test_host_process_on_self_gpu_is_reported(tmp_path):
    rc, out = check(tmp_path, scenario([cont("c1", "uniad2")], {999: (0, 400)}), "--self", "uniad2")
    assert rc == 0 and "コンテナ外の GPU プロセス 1 個・400 MiB (pid 999)" in out


def test_force_and_report_do_not_block(tmp_path):
    sc = scenario([cont("c1", "uniad2"), cont("c2", "vad", pids=[201])], {201: (0, 5200)})
    rc, out = check(tmp_path, sc, "--self", "uniad2", env_extra={"GPU_CHECK_FORCE": "1"})
    assert rc == 0 and "GPU_CHECK_FORCE=1" in out
    rc, out = check(tmp_path, sc, "--report")
    assert rc == 0


def test_without_nvidia_smi_only_warns(tmp_path):
    rc, out = check(tmp_path, scenario([cont("c1", "uniad2"), cont("c2", "vad")], {}), "--self", "uniad2",
                    with_smi=False)
    assert rc == 0 and "nvidia-smi が使えない" in out


# ---------------------------------------------------------------- gpu_layout
def test_layout_resolve_and_parse():
    env = {"GPU_B2D": "0,1", "VAD_GPUS": "1", "GPU_SPARSEDRIVE": ""}
    assert gpu_layout.resolve("b2d-zoo", env) == "0,1"
    assert gpu_layout.resolve("vad", env) == "1"              # 旧変数
    assert gpu_layout.resolve("sparsedrive", env) == "0"      # 空 → 既定
    gl = [(0, "GPU-0000", ""), (1, "GPU-0001", "")]
    assert gpu_layout.parse_ids("all", gl) == {0, 1}
    assert gpu_layout.parse_ids("GPU-0001", gl) == {1}
    assert gpu_layout.parse_ids("none", gl) == set()


def test_layout_show_flags_missing_gpu(tmp_path):
    rc, out = run_tool(tmp_path, LAYOUT, scenario([], {}, ONE), "--show", env_file="GPU_B2D=1\nGPU_VAD=0\n")
    assert rc == 1 and "GPU_B2D=1: 存在しない GPU [1]" in out
    rc, out = run_tool(tmp_path, LAYOUT, scenario([], {}, TWO), "--show", env_file="GPU_B2D=1\n")
    assert rc == 0 and "CARLA 閉ループ" in out


def test_layout_suggest():
    s1 = gpu_layout.suggest(1)
    assert "GPU_B2D=0" in s1 and "GPU_UNIAD2=0" in s1
    s2 = gpu_layout.suggest(2)
    assert "GPU_B2D=0" in s2 and "GPU_UNIAD2=1" in s2 and "GPU_SPARSEDRIVEV2=0" in s2
    s5 = gpu_layout.suggest(5)
    assert "GPU_B2D=0,4" in s5 and "B2D_CARLA_GPU=1" in s5


# ---------------------------------------------------------------- compose と gpu_layout の一致
COMPOSE_FILES = ["compose/docker-compose.yml", "compose/multimodel.yml", "compose/sparsedrivev2.yml", "compose/b2dzoo.yml"]


@pytest.mark.skipif(not shutil.which("docker"), reason="docker compose が無い")
@pytest.mark.parametrize("assign", [{}, {"GPU_B2D": "1", "GPU_VAD": "1", "GPU_SIMENGINE": "1"}])
def test_compose_matches_layout(tmp_path, assign):
    envf = tmp_path / ".env"
    envf.write_text("".join(f"{k}={v}\n" for k, v in assign.items()))
    cmd = ["docker", "compose"] + sum([["-f", os.path.join(REPO, f)] for f in COMPOSE_FILES], []) + \
          ["--profile", "external-carla", "--profile", "nuscenes", "--env-file", str(envf), "config"]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=REPO,
                       env={k: v for k, v in os.environ.items() if not k.startswith(("GPU_", "B2D_", "VAD_"))})
    if r.returncode != 0:
        pytest.skip(f"docker compose config failed: {r.stderr[:200]}")
    services = yaml.safe_load(r.stdout)["services"]
    env = gpu_layout.load_env(str(envf))
    for name, svc in services.items():
        if name not in gpu_layout.SERVICES:
            continue
        want = gpu_layout.resolve(name, env)
        got = (svc.get("environment") or {}).get("NVIDIA_VISIBLE_DEVICES")
        assert got == want, (name, got, want)
        assert "CUDA_VISIBLE_DEVICES" not in (svc.get("environment") or {}), name
        devs = (((svc.get("deploy") or {}).get("resources") or {}).get("reservations") or {}).get("devices") or []
        for d in devs:
            assert d.get("device_ids") == [want], (name, d)
