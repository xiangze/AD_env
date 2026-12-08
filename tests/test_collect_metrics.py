"""C1: collect_metrics.py — docs/baseline.md の記録を 1 つの表に再生成できること。

fixtures は tests/fixtures/metrics/ にある元ファイルの写し（A2・A3 の取り直し、B4 の追従）。
期待値は docs/baseline.md に書いてある値。sv2_score_lqr.json だけは NAVSIM 未実行のため形式確認用の合成データ。
"""
import csv
import json
import os
import re

import pytest

from tools_eval import collect_metrics as cm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FX = os.path.join(ROOT, "tests", "fixtures", "metrics")


@pytest.fixture(scope="module")
def table():
    sources, base = cm.load_sources(os.path.join(FX, "sources.json"))
    rows = cm.collect(sources, base)
    return {(r["record"], r["track"], r["planner"], r["controller"], r["metric"]): r["value"] for r in rows}, rows


def test_columns(table):
    _, rows = table
    assert rows and all(list(r) == cm.COLUMNS for r in rows)


# ---- docs/baseline.md の値を再生成できる ------------------------------------------------------

def test_open_loop_uniad_a2(table):
    t, _ = table
    l2 = [t[("A2-rebase", "open_loop", "uniad", "none", f"l2_at_{s}s")] for s in ("0.5", "1.0", "1.5", "2.0", "2.5", "3.0")]
    assert l2 == [0.3794, 0.8996, 1.3972, 1.5339, 1.8930, 2.3100]
    assert t[("A2-rebase", "open_loop", "uniad", "none", "col_box_at_1.5s")] == 0.0123
    assert t[("A2-rebase", "open_loop", "uniad", "none", "col_box_at_2.5s")] == 0.0247


def test_open_loop_vad_a3(table):
    t, _ = table
    got = [round(t[("A3-rebase", "open_loop", "vad", "none", f"l2_avg_upto_{s}s")], 4) for s in (1, 2, 3)]
    assert got == [0.7746, 1.3310, 2.0046]
    assert round(t[("A3-rebase", "open_loop", "vad", "none", "col_box_avg_upto_3s")], 4) == 0.0145


# (planner, controller): solve 率, |a| p95, δ 飽和, a 飽和, δ>0, δ<0 — baseline.md の A5 の表と B4 の VAD acados
REPLAY = {
    ("uniad", "acados"): (1.0, 3.80, 0.321, 0.049, 58, 22),
    ("uniad", "lqr"): (1.0, 0.00, 0.370, 0.000, 59, 22),
    ("vad", "acados"): (1.0, 0.26, 0.148, 0.000, None, None),   # B4 で変わった（フレーム 14〜31）
    ("vad", "lqr"): (1.0, 0.00, 0.148, 0.000, 46, 35),
}


@pytest.mark.parametrize("key", sorted(REPLAY))
def test_tracking_replay_b4(table, key):
    t, _ = table
    solve, a95, sat_d, sat_a, pos, neg = REPLAY[key]
    g = lambda m: t[("B4", "tracking_replay", key[0], key[1], m)]  # noqa: E731
    assert g("replay_frames") == 81
    assert g("replay_solve_rate") == solve
    assert round(g("replay_abs_a_p95"), 2) == a95
    assert round(g("replay_abs_delta_p95"), 3) == 0.600
    assert round(g("replay_sat_delta_rate"), 3) == sat_d
    assert round(g("replay_sat_a_rate"), 3) == sat_a
    if pos is not None:
        assert (g("replay_delta_pos_frames"), g("replay_delta_neg_frames")) == (pos, neg)


# (planner, controller): err_max 平均, err_max p95, 失敗率, δ 飽和 — baseline.md の B4 の rollout（「後」）
ROLLOUT = {
    ("uniad", "acados"): (0.514, 2.709, 0.0, 0.1683),
    ("uniad", "lqr"): (1.154, 6.085, 0.0, 0.2041),
    ("vad", "acados"): (0.039, 0.082, 0.0, 0.0337),
    ("vad", "lqr"): (0.014, 0.043, 0.0037, 0.0317),
}


@pytest.mark.parametrize("key", sorted(ROLLOUT))
def test_tracking_rollout_b4(table, key):
    t, _ = table
    mean, p95, fail, sat = ROLLOUT[key]
    g = lambda m: t[("B4", "tracking_rollout", key[0], key[1], m)]  # noqa: E731
    assert round(g("rollout_err_max_mean"), 3) == mean
    assert round(g("rollout_err_max_p95"), 3) == p95
    assert round(g("rollout_fail_rate"), 4) == fail
    assert round(g("rollout_sat_delta_rate"), 4) == sat


def test_closed_loop_and_navsim_formats(table):
    t, _ = table
    assert t[("fixture", "closed_loop", "uniad_tiny", "lqr", "driving_score")] == 41.237
    assert t[("fixture", "closed_loop", "uniad_tiny", "lqr", "n_completed")] == 4
    assert t[("fixture", "closed_loop", "uniad_tiny", "lqr", "infr_collisions_vehicle")] == 3
    assert t[("fixture", "navsim", "sparsedrivev2", "lqr", "pdms_delta")] == -0.0375


# ---- 定義の約束 --------------------------------------------------------------------------------

def test_every_metric_is_defined_in_docs(table):
    """表に出る指標名はすべて docs/metrics.md に書いてある（{t} や <種類> の形も含めて）。"""
    _, rows = table
    doc = open(os.path.join(ROOT, "docs", "metrics.md")).read()
    names = set(re.findall(r"`([^`\s]+)`", doc))
    pats = [re.compile("^" + re.escape(n).replace(r"\{t\}", r"[0-9.]+").replace("<種類>", "[a-z_]+") + "$")
            for n in names]
    missing = sorted({r["metric"] for r in rows if not any(p.match(r["metric"]) for p in pats)})
    assert not missing, f"not in docs/metrics.md: {missing}"


def test_unknown_metric_name_is_rejected():
    with pytest.raises(ValueError, match="no definition"):
        cm.check_metric_name("l2_3s")          # どちらの定義か分からない名前は通さない
    cm.check_metric_name("l2_at_3.0s")
    cm.check_metric_name("l2_avg_upto_3s")


def test_uniad_table_with_stp3_definition_is_rejected(tmp_path):
    src = open(os.path.join(FX, "openloop", "uniad_mini_eval.log")).read().replace("uniad's definition", "stp3's definition")
    p = tmp_path / "stp3.log"
    p.write_text(src)
    with pytest.raises(ValueError, match="stp3"):
        cm.read_uniad_openloop_log(str(p))


def _src(**kw):
    d = dict(record="r", track="tracking_replay", planner="uniad", controller="lqr", data="d", commit="c",
             adapter="replay_trace", path=os.path.join(FX, "cosim", "uniad_control_trace_lqr.csv"))
    d.update(kw)
    return d


def test_duplicate_record_is_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        cm.collect([_src(), _src()])


def test_missing_file_stops_unless_allowed(tmp_path):
    with pytest.raises(FileNotFoundError):
        cm.collect([_src(path=str(tmp_path / "nope.csv"))])
    assert cm.collect([_src(path=str(tmp_path / "nope.csv"))], allow_missing=True) == []


def test_values_and_metrics_filter():
    rows = cm.collect([_src(metrics=["replay_solve_rate"])])
    assert [r["metric"] for r in rows] == ["replay_solve_rate"]
    rows = cm.collect([_src(adapter="b2d_summary", track="closed_loop",
                            path=os.path.join(FX, "closedloop", "summary.json"),
                            values={"vram_peak_mib": 8913}, metrics=["vram_peak_mib"])])
    assert rows[0]["value"] == 8913
    with pytest.raises(ValueError, match="no definition"):
        cm.collect([_src(values={"made_up": 1})])
    with pytest.raises(ValueError, match="also read"):
        cm.collect([_src(values={"replay_frames": 1})])


def test_runs_metrics_only_closed_loop(tmp_path):
    p = tmp_path / "metrics.json"
    p.write_text(json.dumps({"schema_version": 1, "mode": "open_loop", "metrics": {"l2_1s": 0.5}}))
    with pytest.raises(ValueError, match="closed_loop"):
        cm.read_runs_metrics(str(p))
    p.write_text(json.dumps({"schema_version": 1, "mode": "closed_loop",
                             "metrics": {"driving_score": 41.2, "collisions": 3}, "counts": {"n_routes": 10}}))
    assert cm.read_runs_metrics(str(p)) == {"driving_score": 41.2, "infr_collisions": 3, "n_routes": 10}


def test_cli_writes_csv_and_json(tmp_path):
    out_csv, out_json = tmp_path / "t.csv", tmp_path / "t.json"
    assert cm.main([os.path.join(FX, "sources.json"), "--csv", str(out_csv), "--json", str(out_json)]) == 0
    rows = list(csv.DictReader(open(out_csv)))
    js = json.load(open(out_json))
    assert js["columns"] == cm.COLUMNS and len(js["rows"]) == len(rows) > 0
    assert rows[0].keys() == set(cm.COLUMNS)


def test_repo_sources_file_is_valid():
    """docs/metrics_sources.json の形（元ファイルの有無はこのマシンでしか確かめられないので見ない）。"""
    sources, _ = cm.load_sources(os.path.join(ROOT, "docs", "metrics_sources.json"))
    keys = set()
    for s in sources:
        assert s["adapter"] in cm.ADAPTERS
        k = (s["record"], s["planner"], s["controller"], s["data"], s["track"])
        assert k not in keys
        keys.add(k)


def test_score_tracked_adapters(tmp_path):
    p = tmp_path / "uniad_score_tracked_lqr.json"
    p.write_text(json.dumps({"plan": {"l2_at_1.0s": 0.9}, "tracked": {"l2_at_1.0s": 1.1},
                             "delta": {"l2_at_1.0s": 0.2}, "controller": "lqr"}))
    rows = cm.collect([
        _src(track="open_loop_tracked", controller="none", adapter="score_tracked_plan", path=str(p)),
        _src(track="open_loop_tracked", controller="lqr", adapter="score_tracked_tracked", path=str(p)),
    ])
    assert [(r["controller"], r["metric"], r["value"]) for r in rows] == [
        ("none", "l2_at_1.0s", 0.9), ("lqr", "l2_at_1.0s", 1.1)]
    bad = tmp_path / "bad.json"
    bad.write_text("{}")
    with pytest.raises(ValueError, match="score_tracked"):
        cm.read_score_tracked_tracked(str(bad))


def test_b2d_summary_tracker_stats(tmp_path):
    s = json.load(open(os.path.join(FX, "closedloop", "summary.json")))
    s["tracker"] = {"controller": "acados", "solve_ms_p50": 0.34, "solve_ms_p99": 0.57, "solve_ms_max": 2.1,
                    "fallback_rate": 0.001, "fallback_lqr_rate": 0.001, "lowspeed_rate": 0.2, "counts": {}}
    p = tmp_path / "summary.json"
    p.write_text(json.dumps(s))
    m = cm.read_b2d_summary(str(p))
    assert m["tracker_solve_ms_p99"] == 0.57 and m["tracker_fallback_rate"] == 0.001
    for k in m:
        cm.check_metric_name(k)


def test_traffic_adapters(tmp_path):
    part = {"violations": 2, "violations_feasible": 0, "stop_error_abs_mean_feasible": 0.3,
            "stop_error_abs_max_feasible": 0.4}
    p = tmp_path / "vad_traffic_lqr.json"
    p.write_text(json.dumps({"summary": {"n_frames_with_stop": 5, "n_feasible": 3,
                                         "raw": dict(part, violations=5, violations_feasible=3),
                                         "constrained": part}}))
    raw, con = cm.read_traffic_raw(str(p)), cm.read_traffic_constrained(str(p))
    assert raw["stop_violations_feasible"] == 3 and con["stop_violations_feasible"] == 0
    assert con["stop_scenes"] == 5 and con["stop_error_abs_mean_feasible"] == 0.3
    for k in list(raw) + list(con):
        cm.check_metric_name(k)
