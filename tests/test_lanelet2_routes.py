"""src/tools_cosim/lanelet2_routes.py: the parts without CARLA (route repair, stop events, selection)."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, os.path.join(HERE, "..", "src", "tools_cosim"))

import lanelet2_routes as lr  # noqa: E402

FOLLOW = {1: {2, 3}, 2: {4}, 3: {4}, 4: set()}   # 1 splits into siblings 2 and 3, both join 4


def following(lid):
    return FOLLOW.get(lid, set())


def test_drop_sibling_hop():
    seq, opts, n = lr.drop_sibling_hops([1, 2, 3, 4], [["A"], ["B"], ["C"], ["D"]], following)
    assert seq == [1, 3, 4] and n == 1
    assert opts == [["A", "B"], ["C"], ["D"]]


def test_no_drop_when_connected():
    seq, _, n = lr.drop_sibling_hops([1, 2, 4], [[], [], []], following)
    assert seq == [1, 2, 4] and n == 0


def test_classify_pairs():
    pairs = lr.classify_pairs([1, 2, 7, 9], [["LANEFOLLOW"], ["CHANGELANELEFT"], ["LANEFOLLOW"]], following)
    assert pairs == ["following", "lane_change", "gap"]


def test_stop_events_crossing_and_merge():
    poly = np.column_stack([np.linspace(0, 100, 101), np.zeros(101)])
    sig = {1: [{"kind": "STOP_SIGN", "signal_id": "a", "stop_line": [[20, 2], [20, -2]]},
               {"kind": "STOP_SIGN", "signal_id": "b", "stop_line": [[24, 2], [24, -2]]}],
           2: [{"kind": "TRAFFIC_LIGHT", "signal_id": "t", "stop_line": [[60, 2], [60, -2]]},
               {"kind": "TRAFFIC_LIGHT", "signal_id": "x", "stop_line": [[70, 10], [70, 6]]}]}  # off the route
    ev = lr.stop_events(poly, [1, 2], sig)
    assert [(round(e[0]), e[1], e[2]) for e in ev] == [(20, "STOP_SIGN", "a"), (24, "STOP_SIGN", "b"),
                                                       (60, "TRAFFIC_LIGHT", "t")]
    merged = lr.merge_events(ev, tol=6.0)
    assert [(e[1], e[2]) for e in merged] == [("STOP_SIGN", "a+b"), ("TRAFFIC_LIGHT", "t")]
    assert len(lr.merge_events(ev, tol=3.0)) == 3


def _row(rid, town, length, tl, stop, gap=0):
    return {"id": rid, "town": town, "length_m": length, "traffic_lights": tl, "stop_signs": stop,
            "pairs": {"gap": gap}, "unmatched_points": 0}


def test_select_alternates_and_caps_towns():
    rows = [_row("1", "A", 50, 0, 1), _row("2", "A", 50, 0, 1), _row("3", "A", 60, 1, 0),
            _row("4", "B", 100, 1, 0), _row("5", "B", 40, 0, 0), _row("6", "C", 30, 2, 0, gap=1)]
    sel = lr.select(rows, 4, per_town=2)
    ids = [r["id"] for r in sel]
    assert ids == ["1", "3", "4"]          # stop, light, (A full) light; 5 has no event, 6 has a gap
