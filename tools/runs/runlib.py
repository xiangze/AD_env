#!/usr/bin/env python3
"""runlib — one self-contained directory per evaluation run (stdlib only, Python >= 3.8).

    runs/<run_id>/
      manifest.json   who/what/where: git + submodule SHAs, image, checkpoints, config, seed, host
      metrics.json    common schema for every mode (closed_loop / open_loop / video / sim)
      failures.jsonl  one JSON object per failure event (route infraction, frame, clip ...)
      artifacts/      plots, clips, raw outputs (large files: symlink instead of copy)
      raw/            upstream outputs copied as-is (summary.json, result.json, ...)
      compare.{md,json}, report.html   written by compare.py / report.py

Library:
    from tools.runs.runlib import Run
    run = Run.create("runs", mode="video", benchmark="video/drive01", planner="uniad", controller="none")
    run.add_failure("plan_deviation", severity=0.8, t=123.4, clip="artifacts/clip_0123.mp4")
    run.write_metrics({"plan_jitter_mean": 0.21}, status="ok")
    run.finalize(exit_code=0)

CLI (shell scripts / Makefile / coding agents):
    python3 -m tools.runs.runlib new --mode video --benchmark video/drive01 --planner uniad --controller none
    python3 -m tools.runs.runlib metrics  RUN --set plan_jitter_mean=0.21 --status ok
    python3 -m tools.runs.runlib failure  RUN --kind plan_deviation --severity 0.8 --t 123.4
    python3 -m tools.runs.runlib finalize RUN --exit-code 0
    python3 -m tools.runs.runlib validate RUN [RUN ...]      # exit 1 if any run is invalid
    python3 -m tools.runs.runlib latest [--filter dev10]     # print newest run dir
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

SCHEMA_VERSION = 1
MODES = ("closed_loop", "open_loop", "video", "sim")
STATUSES = ("ok", "partial", "failed", "running")
NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")
ENV_PREFIXES = ("B2D_", "ADENV_", "CUDA_VISIBLE_DEVICES", "ALGO", "CONTROLLER", "ROUTES", "TAG", "ZOO_ROOT")
SECRET_RE = re.compile(r"TOKEN|KEY|SECRET|PASSWORD|CREDENTIAL", re.I)
HEAD_TAIL_BYTES = 16 * 1024 * 1024

REPO_ROOT = Path(__file__).resolve().parents[2]


# --------------------------------------------------------------------------- helpers
def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sh(cmd: List[str], cwd: Optional[Path] = None, timeout: float = 20.0) -> Optional[str]:
    try:
        out = subprocess.run(cmd, cwd=str(cwd) if cwd else None, capture_output=True, text=True,
                             timeout=timeout, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", s).strip("-") or "x"


def _read_json(p: Path) -> Any:
    with open(p) as f:
        return json.load(f)


def _write_json(p: Path, obj: Any) -> None:
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, sort_keys=False)
        f.write("\n")
    os.replace(tmp, p)  # atomic: a crashed run never leaves half-written JSON


def git_info(repo: Path = REPO_ROOT) -> Dict[str, Any]:
    sha = _sh(["git", "rev-parse", "HEAD"], repo)
    if sha is None:
        return {"available": False}
    dirty = _sh(["git", "status", "--porcelain", "--untracked-files=no"], repo)
    subs: Dict[str, Dict[str, str]] = {}
    for line in (_sh(["git", "submodule", "status"], repo, timeout=60) or "").splitlines():
        # " <sha> <path> (<describe>)"; prefix '-' = not initialised, '+' = checked-out sha differs
        m = re.match(r"^([ +\-U])([0-9a-f]+) (\S+)", line)
        if m:
            state = {" ": "clean", "+": "modified", "-": "uninitialized", "U": "conflict"}[m.group(1)]
            subs[m.group(3)] = {"sha": m.group(2), "state": state}
    return {
        "available": True,
        "sha": sha,
        "branch": _sh(["git", "rev-parse", "--abbrev-ref", "HEAD"], repo),
        "dirty": bool(dirty),
        "dirty_files": (dirty or "").splitlines()[:50],
        "submodules": subs,
    }


def image_info(image: Optional[str]) -> Dict[str, Any]:
    image = image or os.environ.get("ADENV_IMAGE")
    if not image:
        return {"image": None}
    fmt = "{{json .RepoDigests}}|{{.Id}}"
    out = _sh(["docker", "image", "inspect", "--format", fmt, image])
    info: Dict[str, Any] = {"image": image, "repo_digests": None, "id": None}
    if out and "|" in out:
        dig, iid = out.split("|", 1)
        try:
            info["repo_digests"] = json.loads(dig)
        except ValueError:
            pass
        info["id"] = iid
    return info


def file_fingerprint(path: str, full: bool = False) -> Dict[str, Any]:
    """sha256 of size + first/last 16 MiB by default (checkpoints are GBs); full=True hashes everything."""
    p = Path(path)
    if not p.is_file():
        return {"path": str(path), "exists": False}
    size = p.stat().st_size
    h = hashlib.sha256(str(size).encode())
    with open(p, "rb") as f:
        if full or size <= 2 * HEAD_TAIL_BYTES:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
            method = "sha256_full"
        else:
            h.update(f.read(HEAD_TAIL_BYTES))
            f.seek(-HEAD_TAIL_BYTES, os.SEEK_END)
            h.update(f.read(HEAD_TAIL_BYTES))
            method = "sha256_head_tail_16MiB"
    return {"path": str(path), "exists": True, "size": size, "method": method, "digest": h.hexdigest()}


def host_info() -> Dict[str, Any]:
    gpus = _sh(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"])
    return {"hostname": socket.gethostname(), "python": sys.version.split()[0],
            "gpus": gpus.splitlines() if gpus else []}


def env_subset() -> Dict[str, str]:
    return {k: v for k, v in sorted(os.environ.items())
            if k.startswith(ENV_PREFIXES) and not SECRET_RE.search(k)}


# --------------------------------------------------------------------------- Run
class Run:
    def __init__(self, path: Path):
        self.path = Path(path)

    # ---- construction -------------------------------------------------------
    @classmethod
    def create(cls, root: str, mode: str, benchmark: str, planner: str, controller: str = "none",
               config: Optional[Dict[str, Any]] = None, seed: Optional[int] = None, tag: str = "",
               checkpoints: Iterable[str] = (), image: Optional[str] = None, full_hash: bool = False,
               command: Optional[List[str]] = None, run_id: Optional[str] = None) -> "Run":
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        g = git_info()
        short = (g.get("sha") or "nogit")[:7] + ("-dirty" if g.get("dirty") else "")
        stamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%d-%H%M%S")
        rid = run_id or "_".join(_slug(x) for x in (stamp, planner, controller, benchmark.replace("/", "-"), short))
        path = Path(root) / rid
        if path.exists() and run_id:
            raise FileExistsError(path)
        n = 1
        while path.exists():  # several runs within the same second (e.g. ingesting a whole matrix)
            n += 1
            path = Path(root) / f"{rid}-{n}"
        rid = path.name
        (path / "artifacts").mkdir(parents=True)
        (path / "raw").mkdir()
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "run_id": rid,
            "tag": tag,
            "mode": mode,
            "benchmark": benchmark,
            "planner": planner,
            "controller": controller,
            "seed": seed,
            "config": config or {},
            "command": command if command is not None else sys.argv,
            "created_at": _now(),
            "finished_at": None,
            "exit_code": None,
            "git": g,
            "image": image_info(image),
            "checkpoints": [file_fingerprint(c, full_hash) for c in checkpoints],
            "host": host_info(),
            "env": env_subset(),
        }
        _write_json(path / "manifest.json", manifest)
        _write_json(path / "metrics.json", {
            "schema_version": SCHEMA_VERSION, "run_id": rid, "mode": mode, "benchmark": benchmark,
            "planner": planner, "controller": controller, "status": "running",
            "metrics": {}, "counts": {}, "extra": {},
        })
        (path / "failures.jsonl").touch()
        return cls(path)

    @classmethod
    def open(cls, path: str) -> "Run":
        p = Path(path)
        if not (p / "manifest.json").is_file():
            raise FileNotFoundError(f"not a run directory (no manifest.json): {p}")
        return cls(p)

    # ---- accessors ----------------------------------------------------------
    @property
    def manifest(self) -> Dict[str, Any]:
        return _read_json(self.path / "manifest.json")

    @property
    def metrics(self) -> Dict[str, Any]:
        return _read_json(self.path / "metrics.json")

    def failures(self) -> List[Dict[str, Any]]:
        out = []
        with open(self.path / "failures.jsonl") as f:
            for line in f:
                line = line.strip()
                if line:
                    out.append(json.loads(line))
        return out

    # ---- writers ------------------------------------------------------------
    def write_metrics(self, metrics: Dict[str, Any], counts: Optional[Dict[str, int]] = None,
                      status: Optional[str] = None, extra: Optional[Dict[str, Any]] = None,
                      merge: bool = True) -> None:
        doc = self.metrics
        for k in metrics:
            if not NAME_RE.match(k):
                raise ValueError(f"metric name must be snake_case: {k!r}")
        if merge:
            doc["metrics"].update(metrics)
            doc["counts"].update(counts or {})
            doc["extra"].update(extra or {})
        else:
            doc["metrics"], doc["counts"], doc["extra"] = dict(metrics), dict(counts or {}), dict(extra or {})
        if status is not None:
            if status not in STATUSES:
                raise ValueError(f"status must be one of {STATUSES}")
            doc["status"] = status
        _write_json(self.path / "metrics.json", doc)

    def add_failure(self, kind: str, severity: float = 1.0, t: Optional[float] = None,
                    frame: Optional[int] = None, ref: Optional[Dict[str, Any]] = None,
                    clip: Optional[str] = None, note: str = "") -> Dict[str, Any]:
        if not NAME_RE.match(kind):
            raise ValueError(f"failure kind must be snake_case: {kind!r}")
        with open(self.path / "failures.jsonl") as f:
            n = sum(1 for _ in f)
        rec = {"id": n, "kind": kind, "severity": float(severity), "t": t, "frame": frame,
               "ref": ref or {}, "clip": clip, "note": note}
        with open(self.path / "failures.jsonl", "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    def add_artifact(self, src: str, name: Optional[str] = None, link: bool = False, subdir: str = "artifacts") -> str:
        """Copy (or symlink, for big videos) a file into the run; returns the run-relative path."""
        src_p = Path(src).resolve()
        dst = self.path / subdir / (name or src_p.name)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if link:
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            dst.symlink_to(src_p)
        elif src_p.is_dir():
            shutil.copytree(src_p, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(src_p, dst)
        return str(dst.relative_to(self.path))

    def finalize(self, exit_code: int = 0, status: Optional[str] = None) -> None:
        man = self.manifest
        man["finished_at"] = _now()
        man["exit_code"] = int(exit_code)
        _write_json(self.path / "manifest.json", man)
        doc = self.metrics
        if status is not None:
            doc["status"] = status
        elif doc["status"] == "running":
            doc["status"] = "ok" if exit_code == 0 else "failed"
        _write_json(self.path / "metrics.json", doc)


# --------------------------------------------------------------------------- validation
def validate(path: str) -> List[str]:
    """Return a list of human-readable problems (empty = valid)."""
    p = Path(path)
    errs: List[str] = []
    for fn in ("manifest.json", "metrics.json", "failures.jsonl"):
        if not (p / fn).is_file():
            errs.append(f"missing {fn}")
    if errs:
        return errs
    try:
        man, met = _read_json(p / "manifest.json"), _read_json(p / "metrics.json")
    except ValueError as e:
        return [f"invalid JSON: {e}"]
    for k in ("schema_version", "run_id", "mode", "benchmark", "planner", "controller", "created_at", "git"):
        if k not in man:
            errs.append(f"manifest.{k} missing")
    for k in ("schema_version", "run_id", "mode", "benchmark", "planner", "controller", "status", "metrics"):
        if k not in met:
            errs.append(f"metrics.{k} missing")
    if met.get("mode") not in MODES:
        errs.append(f"metrics.mode={met.get('mode')!r} not in {MODES}")
    if met.get("status") not in STATUSES:
        errs.append(f"metrics.status={met.get('status')!r} not in {STATUSES}")
    if met.get("status") == "running":
        errs.append("run not finalized (status=running)")
    if man.get("run_id") != met.get("run_id"):
        errs.append("run_id differs between manifest and metrics")
    for k, v in (met.get("metrics") or {}).items():
        if not NAME_RE.match(k):
            errs.append(f"metric name not snake_case: {k}")
        if v is not None and not isinstance(v, (int, float)):
            errs.append(f"metric {k} is not numeric: {v!r}")
    with open(p / "failures.jsonl") as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                errs.append(f"failures.jsonl line {i + 1}: invalid JSON")
                continue
            for k in ("id", "kind", "severity"):
                if k not in rec:
                    errs.append(f"failures.jsonl line {i + 1}: '{k}' missing")
            clip = rec.get("clip")
            if clip and not (p / clip).exists():
                errs.append(f"failures.jsonl line {i + 1}: clip not found: {clip}")
    return errs


def latest(root: str, flt: str = "") -> Optional[Path]:
    runs = sorted(d for d in Path(root).glob("*/manifest.json") if flt in d.parent.name)
    return runs[-1].parent if runs else None


def flatten_numeric(obj: Any, prefix: str = "") -> Dict[str, float]:
    """{'L2': {'1s': 0.4}} -> {'l2_1s': 0.4}; non-numeric leaves are dropped."""
    out: Dict[str, float] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = re.sub(r"[^a-z0-9]+", "_", f"{prefix}_{k}".lower()).strip("_")
            out.update(flatten_numeric(v, key))
    elif isinstance(obj, bool):
        pass
    elif isinstance(obj, (int, float)):
        if not re.match(r"^[a-z]", prefix):
            prefix = "m_" + prefix
        out[prefix] = obj
    return out


# --------------------------------------------------------------------------- CLI
def _parse_kv(items: List[str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for it in items:
        k, _, v = it.partition("=")
        if v.lower() in ("null", "none", ""):
            out[k] = None
        else:
            try:
                out[k] = int(v)
            except ValueError:
                out[k] = float(v)
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="runlib", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("new", help="create a run dir and print its path")
    a.add_argument("--root", default=os.environ.get("RUNS_ROOT", "runs"))
    a.add_argument("--mode", required=True, choices=MODES)
    a.add_argument("--benchmark", required=True, help="e.g. bench2drive/dev10, nuscenes/mini, video/drive01")
    a.add_argument("--planner", required=True)
    a.add_argument("--controller", default="none")
    a.add_argument("--tag", default="")
    a.add_argument("--seed", type=int)
    a.add_argument("--config", help="JSON file stored into manifest.config")
    a.add_argument("--ckpt", action="append", default=[], help="checkpoint path (repeatable)")
    a.add_argument("--image", help="docker image name (default $ADENV_IMAGE)")
    a.add_argument("--full-hash", action="store_true")

    m = sub.add_parser("metrics", help="set metrics on a run")
    m.add_argument("run")
    m.add_argument("--set", nargs="*", default=[], metavar="NAME=VALUE")
    m.add_argument("--count", nargs="*", default=[], metavar="NAME=INT")
    m.add_argument("--from-json", help="merge numeric leaves of a JSON file (flattened, snake_case)")
    m.add_argument("--prefix", default="", help="prefix for --from-json keys")
    m.add_argument("--status", choices=STATUSES)

    f = sub.add_parser("failure", help="append one failure event")
    f.add_argument("run")
    f.add_argument("--kind", required=True)
    f.add_argument("--severity", type=float, default=1.0)
    f.add_argument("--t", type=float)
    f.add_argument("--frame", type=int)
    f.add_argument("--clip")
    f.add_argument("--note", default="")
    f.add_argument("--ref", default="{}", help="JSON object")

    z = sub.add_parser("finalize", help="stamp finished_at / exit_code")
    z.add_argument("run")
    z.add_argument("--exit-code", type=int, default=0)
    z.add_argument("--status", choices=STATUSES)

    v = sub.add_parser("validate", help="check run dirs against the contract")
    v.add_argument("runs", nargs="+")

    lt = sub.add_parser("latest", help="print the newest run dir")
    lt.add_argument("--root", default=os.environ.get("RUNS_ROOT", "runs"))
    lt.add_argument("--filter", default="")

    args = ap.parse_args(argv)
    if args.cmd == "new":
        cfg = _read_json(Path(args.config)) if args.config else {}
        run = Run.create(args.root, args.mode, args.benchmark, args.planner, args.controller, config=cfg,
                         seed=args.seed, tag=args.tag, checkpoints=args.ckpt, image=args.image,
                         full_hash=args.full_hash)
        print(run.path)
    elif args.cmd == "metrics":
        run = Run.open(args.run)
        vals = _parse_kv(args.set)
        if args.from_json:
            vals = {**flatten_numeric(_read_json(Path(args.from_json)), args.prefix), **vals}
        run.write_metrics(vals, counts={k: int(v) for k, v in _parse_kv(args.count).items()}, status=args.status)
    elif args.cmd == "failure":
        Run.open(args.run).add_failure(args.kind, args.severity, args.t, args.frame, json.loads(args.ref),
                                       args.clip, args.note)
    elif args.cmd == "finalize":
        Run.open(args.run).finalize(args.exit_code, args.status)
    elif args.cmd == "validate":
        bad = 0
        for r in args.runs:
            errs = validate(r)
            print(f"{'OK  ' if not errs else 'FAIL'} {r}")
            for e in errs:
                print(f"     - {e}")
            bad += bool(errs)
        return 1 if bad else 0
    elif args.cmd == "latest":
        p = latest(args.root, args.filter)
        if p is None:
            print(f"no runs under {args.root}", file=sys.stderr)
            return 1
        print(p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
