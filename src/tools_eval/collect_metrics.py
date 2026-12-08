#!/usr/bin/env python3
"""collect_metrics.py — 全系統の指標を 1 つの表（縦長の CSV / JSON）にまとめる（標準ライブラリのみ）

系統ごとに出力の形が違うので、「どのファイルを・どの読み方で・どの記録として」読むかを
sources ファイル（JSON）に書き、ここではその読み方（adapter）だけを持つ。

  python src/tools_eval/collect_metrics.py docs/metrics_sources.json \
      --csv docs/metrics_table.csv --json docs/metrics_table.json

出力の 1 行 = 1 指標:
  record, track, planner, controller, data, commit, metric, value

指標名は定義ごとに別にする（同じ名前に違う定義の値を入れない）。定義は docs/metrics.md、
名前の一覧は METRIC_PATTERNS。ここに無い名前を adapter が出したら ValueError で止まる。

Python 3.8 互換（コンテナ内でも動かすため）。
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import statistics
import sys
from typing import Callable, Dict, Iterable, List, Optional, Tuple

COLUMNS = ["record", "track", "planner", "controller", "data", "commit", "metric", "value"]

# 追従制御の入力の境界（src/control/lqr_tracker.py と uniad_vad_acados_mpc.py で同じ）
A_BOUNDS = (-4.0, 2.0)
DELTA_BOUNDS = (-0.6, 0.6)
SAT_TOL = 1e-6

# 出してよい指標名（正規表現）。docs/metrics.md に同じ名前で定義を書く。
METRIC_PATTERNS = [
    # 開ループ: UniAD の定義（各時刻の値）
    r"l2_at_\d\.\ds", r"col_obj_at_\d\.\ds", r"col_box_at_\d\.\ds",
    # 開ループ: VAD（ST-P3）の定義（0〜t の平均）
    r"l2_avg_upto_\ds", r"col_obj_avg_upto_\ds", r"col_box_avg_upto_\ds",
    # 追従: replay（run_cosim.py）
    r"replay_frames", r"replay_solve_rate", r"replay_abs_a_p95", r"replay_abs_delta_p95",
    r"replay_sat_a_rate", r"replay_sat_delta_rate", r"replay_delta_pos_frames", r"replay_delta_neg_frames",
    # 追従: rollout（rollout_tracking.py）
    r"rollout_frames", r"rollout_err_max_mean", r"rollout_err_max_p95", r"rollout_fail_rate",
    r"rollout_sat_delta_rate",
    # NAVSIM（navsim_cosim.py score）
    r"pdms_plan", r"pdms_tracked", r"pdms_delta", r"pdms_tokens", r"pdms_n_worse", r"pdms_n_better",
    # 閉ループ（Bench2Drive。summarize_closedloop.py の summary.json / runs/<id>/metrics.json）
    r"driving_score", r"success_rate", r"driving_efficiency", r"driving_smoothness",
    r"n_routes", r"n_recorded", r"n_completed", r"infr_[a-z_]+", r"vram_peak_mib",
    # 閉ループの追従器の統計（C3。summary.json の tracker）
    r"tracker_solve_ms_p50", r"tracker_solve_ms_p99", r"tracker_solve_ms_max",
    r"tracker_fallback_rate", r"tracker_fallback_lqr_rate", r"tracker_lowspeed_rate",
    # 停止線の制約（C4。traffic_rollout.py）
    r"stop_scenes", r"stop_scenes_feasible", r"stop_violations", r"stop_violations_feasible",
    r"stop_error_abs_mean_feasible", r"stop_error_abs_max_feasible",
]
_METRIC_RE = re.compile("^(?:" + "|".join(METRIC_PATTERNS) + ")$")


def check_metric_name(name: str) -> None:
    if not _METRIC_RE.match(name):
        raise ValueError(f"metric {name!r} has no definition (add it to METRIC_PATTERNS and docs/metrics.md)")


def pct(xs: List[float], q: float) -> float:
    """最近傍順位の百分位（summarize_cosim.py と同じ。docs/baseline.md の p95 はこれ）。"""
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q / 100 * (len(xs) - 1))))] if xs else float("nan")


def _saturated(x: float, lo: float, hi: float) -> bool:
    return x <= lo + SAT_TOL or x >= hi - SAT_TOL


# ---- adapters: path -> {metric: value} -----------------------------------------------------

def read_uniad_openloop_log(path: str) -> Dict[str, float]:
    """UniAD の評価ログの「uniad's definition planning metrics」の表（各時刻の値）。"""
    text = open(path, errors="replace").read()
    m = re.search(r"(\w+)'s definition planning metrics", text)
    if not m:
        raise ValueError(f"{path}: planning metrics table not found")
    if m.group(1) != "uniad":
        # stp3 の定義で出した表は 0〜t の平均。名前を変えずに混ぜないよう止める
        raise ValueError(f"{path}: table uses the {m.group(1)!r} definition, expected 'uniad'")
    tail = text[m.end():]
    header = re.search(r"\|\s*metrics\s*\|(.*)\|", tail)
    times = [h.strip() for h in header.group(1).split("|")]
    names = {"L2": "l2_at_{}", "obj_col": "col_obj_at_{}", "obj_box_col": "col_box_at_{}"}
    out = {}
    for key, fmt in names.items():
        row = re.search(r"\|\s*" + key + r"\s*\|(.*)\|", tail)
        if not row:
            raise ValueError(f"{path}: row {key} not found")
        for t, v in zip(times, row.group(1).split("|")):
            out[fmt.format(t)] = float(v)
    return out


def read_vad_openloop_log(path: str) -> Dict[str, float]:
    """VAD の評価ログの plan_L2_1s:... の行（0〜t の平均。VAD.py の compute_planner_metric_stp3）。"""
    names = {"L2": "l2_avg_upto_{}s", "obj_col": "col_obj_avg_upto_{}s", "obj_box_col": "col_box_avg_upto_{}s"}
    out = {}
    for line in open(path, errors="replace"):
        m = re.match(r"^plan_(L2|obj_col|obj_box_col)_(\d)s:(\S+)\s*$", line)
        if m:
            out[names[m.group(1)].format(m.group(2))] = float(m.group(3))
    if not out:
        raise ValueError(f"{path}: no plan_* lines")
    return out


def read_replay_trace(path: str) -> Dict[str, float]:
    """run_cosim.py の *_control_trace*.csv（フレームごとの最初の [a, δ] とソルバ状態）。"""
    rows = list(csv.DictReader(open(path)))
    if not rows:
        raise ValueError(f"{path}: empty")
    a = [float(r["a_mps2"]) for r in rows]
    d = [float(r["delta_rad"]) for r in rows]
    n = len(rows)
    return {
        "replay_frames": n,
        "replay_solve_rate": sum(r["solver_status"] == "0" for r in rows) / n,
        "replay_abs_a_p95": pct([abs(x) for x in a], 95),
        "replay_abs_delta_p95": pct([abs(x) for x in d], 95),
        "replay_sat_a_rate": sum(_saturated(x, *A_BOUNDS) for x in a) / n,
        "replay_sat_delta_rate": sum(_saturated(x, *DELTA_BOUNDS) for x in d) / n,
        "replay_delta_pos_frames": sum(x > 0 for x in d),
        "replay_delta_neg_frames": sum(x < 0 for x in d),
    }


def read_rollout_csv(path: str) -> Dict[str, float]:
    """rollout_tracking.py の *_tracked_*.csv（1 行 = 1 フレームの計画を追従器で走らせた結果）。"""
    rows = list(csv.DictReader(open(path)))
    if not rows:
        raise ValueError(f"{path}: empty")
    em = [float(r["err_max_m"]) for r in rows]
    return {
        "rollout_frames": len(rows),
        "rollout_err_max_mean": statistics.mean(em),
        "rollout_err_max_p95": pct(em, 95),
        "rollout_fail_rate": statistics.mean(float(r["fail_rate"]) for r in rows),
        "rollout_sat_delta_rate": statistics.mean(float(r["sat_delta"]) for r in rows),
    }


def read_navsim_score(path: str) -> Dict[str, float]:
    """navsim_cosim.py score の sv2_score_<ctrl>.json（計画と追従後軌跡の PDMS）。"""
    s = json.load(open(path))
    return {
        "pdms_plan": s["plan_score"], "pdms_tracked": s["tracked_score"], "pdms_delta": s["delta_score"],
        "pdms_tokens": s["n_tokens"], "pdms_n_worse": s["n_worse"], "pdms_n_better": s["n_better"],
    }


def read_b2d_summary(path: str) -> Dict[str, float]:
    """summarize_closedloop.py の summary.json（Bench2Drive 閉ループ）。"""
    s = json.load(open(path))
    out = {k: s[k] for k in ("driving_score", "success_rate", "n_routes", "n_recorded") if s.get(k) is not None}
    for k in ("driving_efficiency", "driving_smoothness"):
        if s.get(k) is not None:
            out[k] = s[k]
    out["n_completed"] = (s.get("status") or {}).get("Completed", 0)
    for k, v in (s.get("infractions") or {}).items():
        out["infr_" + k] = v
    t = s.get("tracker") or {}
    for k in ("solve_ms_p50", "solve_ms_p99", "solve_ms_max", "fallback_rate", "fallback_lqr_rate", "lowspeed_rate"):
        if t.get(k) is not None:
            out["tracker_" + k] = t[k]
    return out


def read_runs_metrics(path: str) -> Dict[str, float]:
    """runs/<id>/metrics.json（runs/README.md の schema_version 1）の閉ループ分。

    開ループの metrics.json の l2_1s などは定義（UniAD / VAD のどちらか）が名前から分からないので読まない。
    """
    s = json.load(open(path))
    if s.get("schema_version") != 1:
        raise ValueError(f"{path}: schema_version {s.get('schema_version')!r}")
    if s.get("mode") != "closed_loop":
        raise ValueError(f"{path}: mode {s.get('mode')!r}; only closed_loop metrics.json can be collected")
    out = {}
    for k, v in list((s.get("metrics") or {}).items()) + list((s.get("counts") or {}).items()):
        if v is None:
            continue
        # 閉ループの違反数は summary.json 経由と同じ名前（infr_*）にそろえる
        out[k if k in ("driving_score", "success_rate", "driving_efficiency", "driving_smoothness",
                       "n_routes", "n_recorded") else "infr_" + k] = v
    return out


def _read_score_tracked(path: str, part: str) -> Dict[str, float]:
    s = json.load(open(path))
    if part not in s or not isinstance(s[part], dict):
        raise ValueError(f"{path}: no {part!r} part (not a score_tracked.py result?)")
    return dict(s[part])


def read_score_tracked_plan(path: str) -> Dict[str, float]:
    """score_tracked.py の JSON の plan（計画そのものを、記録した入力で採点し直した値）。"""
    return _read_score_tracked(path, "plan")


def read_score_tracked_tracked(path: str) -> Dict[str, float]:
    """score_tracked.py の JSON の tracked（追従器が走った軌跡を、同じ指標で採点した値）。

    指標名は開ループと同じ（定義が同じなので）。計画か追従後かは track と controller の列で分ける。
    """
    return _read_score_tracked(path, "tracked")


def _read_traffic(path: str, part: str) -> Dict[str, float]:
    s = json.load(open(path))["summary"]
    p = s[part]
    return {"stop_scenes": s["n_frames_with_stop"], "stop_scenes_feasible": s["n_feasible"],
            "stop_violations": p["violations"], "stop_violations_feasible": p["violations_feasible"],
            "stop_error_abs_mean_feasible": p["stop_error_abs_mean_feasible"],
            "stop_error_abs_max_feasible": p["stop_error_abs_max_feasible"]}


def read_traffic_raw(path: str) -> Dict[str, float]:
    """traffic_rollout.py の JSON のうち、制約なしで追従した結果。"""
    return _read_traffic(path, "raw")


def read_traffic_constrained(path: str) -> Dict[str, float]:
    """traffic_rollout.py の JSON のうち、停止線の制約ありで追従した結果。"""
    return _read_traffic(path, "constrained")


ADAPTERS: Dict[str, Callable[[str], Dict[str, float]]] = {
    "uniad_openloop_log": read_uniad_openloop_log,
    "vad_openloop_log": read_vad_openloop_log,
    "replay_trace": read_replay_trace,
    "rollout_csv": read_rollout_csv,
    "navsim_score": read_navsim_score,
    "b2d_summary": read_b2d_summary,
    "runs_metrics": read_runs_metrics,
    "score_tracked_plan": read_score_tracked_plan,
    "score_tracked_tracked": read_score_tracked_tracked,
    "traffic_raw": read_traffic_raw,
    "traffic_constrained": read_traffic_constrained,
}


# ---- collect --------------------------------------------------------------------------------

def _number(v):
    """件数は int のまま、それ以外は float（None はそのまま）。"""
    if v is None:
        return None
    if isinstance(v, bool):
        raise ValueError(f"boolean metric value {v!r}")
    return v if isinstance(v, int) else float(v)


def collect(sources: List[dict], base_dir: str = ".", allow_missing: bool = False) -> List[dict]:
    """sources の各項目を読んで縦長の行にする。(record, track, planner, controller, data, metric) の重複は ValueError。"""
    rows: List[dict] = []
    seen = set()
    for i, src in enumerate(sources):
        for k in ("record", "track", "planner", "controller", "data", "commit", "adapter", "path"):
            if k not in src:
                raise ValueError(f"sources[{i}]: missing {k!r}")
        if src["adapter"] not in ADAPTERS:
            raise ValueError(f"sources[{i}]: unknown adapter {src['adapter']!r} (one of {sorted(ADAPTERS)})")
        path = src["path"] if os.path.isabs(src["path"]) else os.path.join(base_dir, src["path"])
        if not os.path.exists(path):
            if allow_missing:
                print(f"[collect_metrics] skip (missing): {path}", file=sys.stderr)
                continue
            raise FileNotFoundError(path)
        metrics = ADAPTERS[src["adapter"]](path)
        # ファイルに無い値（例: 評価中に nvidia-smi で測った vram_peak_mib）を sources に直接書くとき
        for name, value in (src.get("values") or {}).items():
            if name in metrics:
                raise ValueError(f"sources[{i}]: values.{name} is also read from {path}")
            metrics[name] = value
        # 1 つのファイルから一部の指標だけを取りたいとき（例: 開ループの L2 だけ）
        only = src.get("metrics")
        for name, value in metrics.items():
            if only is not None and name not in only:
                continue
            check_metric_name(name)
            key = (src["record"], src["track"], src["planner"], src["controller"], src["data"], name)
            if key in seen:
                raise ValueError(f"duplicate metric {key}")
            seen.add(key)
            rows.append({
                "record": src["record"], "track": src["track"], "planner": src["planner"],
                "controller": src["controller"], "data": src["data"], "commit": src["commit"],
                "metric": name, "value": _number(value),
            })
    return rows


def load_sources(path: str) -> Tuple[List[dict], str]:
    """sources ファイルを読む。相対パスは、このファイルがあるリポジトリのルート（base_dir）からとする。"""
    doc = json.load(open(path))
    base = doc.get("base_dir", ".")
    if not os.path.isabs(base):
        base = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(path)), base))
    return doc["sources"], base


def _write_rows(f, rows: Iterable[dict]) -> None:
    w = csv.DictWriter(f, fieldnames=COLUMNS)
    w.writeheader()
    for r in rows:
        w.writerow({k: ("" if r[k] is None else (repr(r[k]) if isinstance(r[k], float) else r[k]))
                    for k in COLUMNS})


def write_csv(rows: Iterable[dict], path: str) -> None:
    if path == "-":
        _write_rows(sys.stdout, rows)
        return
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as f:
        _write_rows(f, rows)
    os.replace(tmp, path)


def write_json(rows: List[dict], path: str) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump({"columns": COLUMNS, "rows": rows}, f, indent=1, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp, path)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("sources", help="sources ファイル（例: docs/metrics_sources.json）")
    ap.add_argument("--csv", help="縦長の CSV を書く先")
    ap.add_argument("--json", help="JSON を書く先")
    ap.add_argument("--allow-missing", action="store_true", help="無いファイルを飛ばす（既定は止まる）")
    args = ap.parse_args(argv)
    sources, base = load_sources(args.sources)
    rows = collect(sources, base, allow_missing=args.allow_missing)
    if args.csv:
        write_csv(rows, args.csv)
    if args.json:
        write_json(rows, args.json)
    if not args.csv and not args.json:
        write_csv(rows, "-")
    print(f"[collect_metrics] {len(rows)} rows from {len(sources)} sources", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
