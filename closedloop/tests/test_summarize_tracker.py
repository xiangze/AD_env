"""C3: summarize_closedloop.aggregate_tracker_stats — combining per-route tracker_stats.json."""
import importlib.util
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
# repository layout, or inside the b2dzoo container (tools at /workspace/tools, make b2d-test)
_CANDIDATES = [os.path.join(REPO, "docker", "b2dzoo", "tools", "summarize_closedloop.py"),
               "/workspace/tools/summarize_closedloop.py"]
_spec = importlib.util.spec_from_file_location(
    "summarize_closedloop", next(p for p in _CANDIDATES if os.path.isfile(p)))
sc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sc)


def _write(tmp_path, name, counts, times):
    p = tmp_path / name
    p.write_text(json.dumps({"controller": "acados", "counts": counts, "solve_ms": times}))
    return str(p)


def test_aggregate_counts_rates_and_exact_percentiles(tmp_path):
    rng = np.random.default_rng(1)
    t1, t2 = list(rng.gamma(2, 0.3, 400)), list(rng.gamma(2, 0.5, 250))
    p1 = _write(tmp_path, "r1.json", {"ticks": 500, "lowspeed": 100, "solved": 395, "fallback_lqr": 4, "fallback_pid": 1}, t1)
    p2 = _write(tmp_path, "r2.json", {"ticks": 300, "lowspeed": 50, "solved": 250, "fallback_lqr": 0, "fallback_pid": 0}, t2)
    agg = sc.aggregate_tracker_stats([p1, p2, str(tmp_path / "missing.json")])
    assert agg["n_routes"] == 2 and agg["controller"] == "acados"
    assert agg["counts"] == {"ticks": 800, "lowspeed": 150, "solved": 645, "fallback_lqr": 4, "fallback_pid": 1}
    assert agg["fallback_rate"] == round(5 / 650, 6) and agg["fallback_lqr_rate"] == round(4 / 650, 6)
    assert agg["lowspeed_rate"] == round(150 / 800, 6)
    allt = np.array(t1 + t2)
    assert agg["solve_ms_p50"] == round(float(np.percentile(allt, 50)), 4)
    assert agg["solve_ms_p99"] == round(float(np.percentile(allt, 99)), 4)
    assert agg["solve_ms_max"] == round(float(allt.max()), 4)


def test_no_stats_gives_none(tmp_path):
    assert sc.aggregate_tracker_stats([str(tmp_path / "nope.json")]) is None
