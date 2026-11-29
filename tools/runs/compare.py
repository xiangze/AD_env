#!/usr/bin/env python3
"""compare — regression gate: one run vs its baseline, with per-metric tolerances.

    python3 -m tools.runs.compare RUN                      # baseline = runs/baselines/<key>.json
    python3 -m tools.runs.compare RUN --baseline OTHER_RUN # or any run dir / baseline json
    python3 -m tools.runs.compare RUN --promote            # make RUN the new baseline (ask a human first)
    python3 -m tools.runs.compare RUN_A RUN_B ... --table  # Markdown table of many runs, no gating

<key> = <benchmark>__<planner>__<controller> with '/' -> '-', e.g. bench2drive-dev10__vad__lqr

Writes RUN/compare.md and RUN/compare.json. Exit codes (stable, for CI and agents):
    0  pass (no metric regressed beyond tolerance)
    1  regression
    2  invalid input (run fails validation, required metric missing, bad thresholds)
    3  no baseline found (use --allow-missing-baseline to turn this into 0)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:  # works both as `python -m tools.runs.compare` and as a plain script
    from tools.runs.runlib import REPO_ROOT, _read_json, _write_json, validate
except ImportError:  # pragma: no cover
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from tools.runs.runlib import REPO_ROOT, _read_json, _write_json, validate

DEFAULT_THRESHOLDS = REPO_ROOT / "runs" / "baselines" / "thresholds.json"
DEFAULT_BASELINES = REPO_ROOT / "runs" / "baselines"
EXIT_PASS, EXIT_REGRESSION, EXIT_INVALID, EXIT_NO_BASELINE = 0, 1, 2, 3


def baseline_key(met: Dict[str, Any]) -> str:
    return "__".join(str(met[k]).replace("/", "-") for k in ("benchmark", "planner", "controller"))


def load_metrics_doc(path: Path) -> Dict[str, Any]:
    """Accept a run dir, a metrics.json or a baseline json (same schema + 'source_run')."""
    p = Path(path)
    return _read_json(p / "metrics.json" if p.is_dir() else p)


def load_thresholds(path: Path, mode: str) -> Dict[str, Dict[str, Any]]:
    doc = _read_json(path)
    rules: Dict[str, Dict[str, Any]] = {}
    rules.update(doc.get("metrics", {}))
    rules.update(doc.get("by_mode", {}).get(mode, {}))
    for name, r in rules.items():
        if r.get("direction") not in ("higher", "lower"):
            raise ValueError(f"thresholds: {name}.direction must be 'higher' or 'lower'")
    return rules


def judge(name: str, cur: Optional[float], base: Optional[float], rule: Optional[Dict[str, Any]]) -> Tuple[str, str]:
    """Return (verdict, detail). verdict in pass|regression|improved|missing|info."""
    if rule is None:
        return "info", "no threshold"
    if cur is None:
        return ("missing", "required metric missing") if rule.get("required") else ("info", "absent (optional)")
    if base is None:
        return "info", "no baseline value"
    tol = max(float(rule.get("abs_tol", 0.0)), float(rule.get("rel_tol", 0.0)) * abs(base))
    worse = (base - cur) if rule["direction"] == "higher" else (cur - base)
    if worse > tol:
        return "regression", f"worse by {worse:.4g} > tol {tol:.4g}"
    if worse < -tol:
        return "improved", f"better by {-worse:.4g}"
    return "pass", f"within tol {tol:.4g}"


def compare(run: Path, baseline: Path, thresholds: Path) -> Tuple[int, Dict[str, Any]]:
    cur_doc, base_doc = load_metrics_doc(run), load_metrics_doc(baseline)
    rules = load_thresholds(thresholds, cur_doc["mode"])
    cur, base = cur_doc.get("metrics", {}), base_doc.get("metrics", {})
    rows = []
    for name in sorted(set(cur) | set(base) | set(rules)):
        if name not in cur and name not in base:
            continue  # threshold for a metric this benchmark does not produce
        verdict, detail = judge(name, cur.get(name), base.get(name), rules.get(name))
        rows.append({"metric": name, "current": cur.get(name), "baseline": base.get(name),
                     "delta": (None if cur.get(name) is None or base.get(name) is None
                               else cur[name] - base[name]),
                     "direction": (rules.get(name) or {}).get("direction"), "verdict": verdict, "detail": detail})
    if any(r["verdict"] == "missing" for r in rows):
        code = EXIT_INVALID
    elif any(r["verdict"] == "regression" for r in rows):
        code = EXIT_REGRESSION
    else:
        code = EXIT_PASS
    result = {"run": cur_doc["run_id"], "baseline": base_doc.get("source_run", base_doc.get("run_id")),
              "baseline_path": str(baseline), "thresholds": str(thresholds),
              "exit_code": code, "verdict": {0: "pass", 1: "regression", 2: "invalid"}[code], "rows": rows}
    return code, result


def to_markdown(res: Dict[str, Any]) -> str:
    icon = {"pass": "✅", "improved": "⬆️", "regression": "❌", "missing": "⚠️", "info": "·"}
    lines = [f"# compare: {res['run']}", "",
             f"- baseline: `{res['baseline']}` ({res['baseline_path']})",
             f"- verdict: **{res['verdict']}** (exit {res['exit_code']})", "",
             "| metric | current | baseline | Δ | better | verdict | detail |", "|---|---|---|---|---|---|---|"]
    fmt = lambda x: "-" if x is None else (f"{x:.4g}" if isinstance(x, float) else str(x))  # noqa: E731
    for r in res["rows"]:
        lines.append(f"| {r['metric']} | {fmt(r['current'])} | {fmt(r['baseline'])} | {fmt(r['delta'])} | "
                     f"{r['direction'] or '-'} | {icon[r['verdict']]} {r['verdict']} | {r['detail']} |")
    return "\n".join(lines) + "\n"


def table(runs: List[Path]) -> str:
    docs = [load_metrics_doc(r) for r in runs]
    names = sorted({k for d in docs for k in d.get("metrics", {})})
    hdr = ["run", "status"] + names
    out = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for d in docs:
        vals = [d["run_id"], d.get("status", "?")] + [
            "-" if d["metrics"].get(n) is None else f"{d['metrics'][n]:.4g}" for n in names]
        out.append("| " + " | ".join(vals) + " |")
    return "\n".join(out) + "\n"


def promote(run: Path, baselines: Path) -> Path:
    errs = validate(str(run))
    if errs:
        raise SystemExit(f"refusing to promote invalid run {run}: {errs}")
    doc = load_metrics_doc(run)
    if doc.get("status") != "ok":
        raise SystemExit(f"refusing to promote run with status={doc.get('status')}")
    man = _read_json(Path(run) / "manifest.json")
    doc = dict(doc)
    doc["source_run"] = doc["run_id"]
    doc["source_git"] = {k: man.get("git", {}).get(k) for k in ("sha", "branch", "dirty")}
    doc["source_checkpoints"] = man.get("checkpoints", [])
    dst = Path(baselines) / f"{baseline_key(doc)}.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    _write_json(dst, doc)
    return dst


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--baseline", type=Path, help="run dir or baseline json (default: auto by key)")
    ap.add_argument("--baselines-dir", type=Path, default=DEFAULT_BASELINES)
    ap.add_argument("--thresholds", type=Path, default=DEFAULT_THRESHOLDS)
    ap.add_argument("--allow-missing-baseline", action="store_true")
    ap.add_argument("--promote", action="store_true", help="write RUN as the baseline for its key")
    ap.add_argument("--table", action="store_true", help="print a table of all given runs and exit 0")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)

    if a.table:
        print(table(a.runs), end="")
        return EXIT_PASS
    if len(a.runs) != 1:
        ap.error("give exactly one RUN (or use --table)")
    run = a.runs[0]
    errs = validate(str(run))
    if errs:
        print(f"invalid run {run}:", *errs, sep="\n  - ", file=sys.stderr)
        return EXIT_INVALID
    if a.promote:
        print(f"baseline written: {promote(run, a.baselines_dir)}")
        return EXIT_PASS

    base = a.baseline or (a.baselines_dir / f"{baseline_key(load_metrics_doc(run))}.json")
    if not Path(base).exists():
        msg = f"no baseline: {base}  (create one with: python3 -m tools.runs.compare {run} --promote)"
        print(msg, file=sys.stderr)
        res = {"run": load_metrics_doc(run)["run_id"], "verdict": "no_baseline", "exit_code": EXIT_NO_BASELINE,
               "baseline_path": str(base)}
        _write_json(Path(run) / "compare.json", res)
        (Path(run) / "compare.md").write_text(f"# compare\n\n{msg}\n")
        return EXIT_PASS if a.allow_missing_baseline else EXIT_NO_BASELINE
    try:
        code, res = compare(run, Path(base), a.thresholds)
    except (ValueError, KeyError, FileNotFoundError) as e:
        print(f"compare failed: {type(e).__name__}: {e}", file=sys.stderr)
        return EXIT_INVALID
    md = to_markdown(res)
    _write_json(Path(run) / "compare.json", res)
    (Path(run) / "compare.md").write_text(md)
    if not a.quiet:
        print(md, end="")
    return code


if __name__ == "__main__":
    sys.exit(main())
