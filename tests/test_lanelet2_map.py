"""adenv.traffic.lanelet2_map on synthetic lanes Needs the lanelet2 wheel pinned in external/lock.json: `make lanelet2-test` runs this in the
b2dzoo image (not part of the host's fast tests)."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from adenv.traffic import lanelet2_map as lm  # noqa: E402


def _line(x0, y0, x1, y1, n=11):
    return np.column_stack([np.linspace(x0, x1, n), np.linspace(y0, y1, n)])


def _y_junction():
    """A (0..50 along x) -> B (50..100 straight) and C (50 -> 100, 30 left); D is unrelated."""
    a = lm.LaneSpec([(1, 0, -1)], _line(0, 0, 50, 0), 3.5)
    b = lm.LaneSpec([(2, 0, -1)], _line(50, 0, 100, 0), 3.5, junction=True)
    # leaves tangent to A (as CARLA's junction lanes do), then turns left
    c = lm.LaneSpec([(3, 0, -1)], np.vstack([[50, 0], _line(55, 0, 100, 30)]), 3.5, junction=True)
    d = lm.LaneSpec([(4, 0, -1)], _line(0, 20, 50, 20), 3.5)
    return [a, b, c, d]


def test_flip_is_involution():
    p = np.array([[1.0, 2.0], [-3.0, 4.0]])
    assert np.allclose(lm.carla_to_rh(p), [[1, -2], [-3, -4]])
    assert np.allclose(lm.rh_to_carla(lm.carla_to_rh(p)), p)


def test_bounds_left_is_left():
    ln = lm.LaneSpec([(1, 0, -1)], _line(0, 0, 10, 0), 4.0)
    left, right = ln.bounds()
    assert np.allclose(left[:, 1], 2.0) and np.allclose(right[:, 1], -2.0)


def test_joints_and_routing_following():
    lanes = _y_junction()
    group, succ = lm.merge_joints(lanes)
    assert succ[0] == [1, 2] and succ[1] == [] and succ[3] == []
    lmap, index = lm.build_map(lanes)
    graph = lm.routing_graph(lmap)
    ids = {k: v for k, v in index["key_to_lanelet"].items()}
    a = lmap.laneletLayer[ids["1:0:-1"]]
    following = sorted(f.id for f in graph.following(a))
    assert following == sorted([ids["2:0:-1"], ids["3:0:-1"]])
    assert graph.following(lmap.laneletLayer[ids["4:0:-1"]]) == []
    assert graph.getRoute(a, lmap.laneletLayer[ids["3:0:-1"]]) is not None


def test_joint_not_merged_against_direction():
    a = lm.LaneSpec([(1, 0, -1)], _line(0, 0, 50, 0), 3.5)
    back = lm.LaneSpec([(2, 0, 1)], _line(50, 0, 0, 0), 3.5)   # starts where a ends, opposite way
    _, succ = lm.merge_joints([a, back])
    assert succ[0] == []


def test_speed_limit_carried_forward_and_rules():
    lanes = _y_junction()
    lmap, index = lm.build_map(lanes, speeds={(1, 0, -1): 30.0})
    rules = lm.traffic_rules()
    ids = index["key_to_lanelet"]
    for k in ("1:0:-1", "2:0:-1", "3:0:-1"):
        ll = lmap.laneletLayer[ids[k]]
        assert lm.speed_limit_mps(rules, ll) == pytest.approx(30.0 / 3.6)
    assert lmap.laneletLayer[ids["1:0:-1"]].attributes["speed_limit_source"] == "sign"
    assert lmap.laneletLayer[ids["2:0:-1"]].attributes["speed_limit_source"] == "propagated"
    unsigned = lmap.laneletLayer[ids["4:0:-1"]]
    assert "speed_limit" not in unsigned.attributes
    assert lm.speed_limit_mps(rules, unsigned) > 50 / 3.6   # nonurban default: no practical cap


def test_signals_roundtrip(tmp_path):
    lanes = _y_junction()
    sigs = [lm.SignalSpec("TRAFFIC_LIGHT", "393", (1, 0, -1), [[45, 1.75], [45, -1.75]], [46, 3]),
            lm.SignalSpec("STOP_SIGN", "2378", (4, 0, -1), [[40, 21.75], [40, 18.25]]),
            lm.SignalSpec("STOP_SIGN", "9", (99, 0, -1), [[0, 0], [0, 1]])]          # no such lane
    lmap, index = lm.build_map(lanes, sigs, meta={"town": "Toy"})
    assert index["stats"]["traffic_lights"] == 1 and index["stats"]["stop_signs"] == 1
    assert index["stats"]["signals_unmatched"] == 1
    osm, js = str(tmp_path / "toy.osm"), str(tmp_path / "toy.json")
    lm.write_map(lmap, index, osm, js)
    lmap2, index2 = lm.load_map(osm, js)
    assert index2["meta"]["town"] == "Toy"
    ids = index2["key_to_lanelet"]
    a = lmap2.laneletLayer[ids["1:0:-1"]]
    (kind, sid, line), = lm.stop_lines_of(a)
    assert kind == "TRAFFIC_LIGHT" and sid == "393"
    assert np.allclose(line, [[45, 1.75], [45, -1.75]], atol=1e-5)
    (kind, sid, line), = lm.stop_lines_of(lmap2.laneletLayer[ids["4:0:-1"]])
    assert kind == "STOP_SIGN" and sid == "2378"
    # geometry survives the OSM round trip (LocalCartesian projection)
    b0 = lmap2.laneletLayer[ids["2:0:-1"]].leftBound[0]
    assert abs(b0.x - 50) < 1e-5 and abs(b0.y - 1.75) < 1e-5
    # joints survive too: routing still sees a -> b, c
    graph = lm.routing_graph(lmap2)
    assert len(graph.following(a)) == 2
