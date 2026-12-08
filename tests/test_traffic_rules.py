"""C4: adenv.traffic — stop areas and speed limits applied to an ego-frame plan (numpy only)."""
import numpy as np
import pytest

from adenv.traffic import StopArea, apply_constraints, arc_length, first_stop, retime_plan, speed_cap

DT = 0.5


def straight(v, n=6):
    """Plan on the X axis at constant speed v, origin first (X forward, Y left)."""
    return np.column_stack([v * DT * np.arange(n + 1), np.zeros(n + 1)])


def box(x0, x1, y0=-2.0, y1=2.0):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def test_point_in_polygon_and_entry():
    a = StopArea(box(10, 12))
    assert a.contains((11, 0)) and a.contains((10, 0)) and not a.contains((9.9, 0))
    assert a.entry_along((0, 0), (20, 0)) == pytest.approx(0.5)
    assert a.entry_along((0, 5), (20, 5)) is None


def test_first_stop_margin_inactive_and_passed():
    pts = straight(5.0)                                  # 0 .. 15 m
    s, area = first_stop(pts, [StopArea(box(10, 12), "STOP_SIGN")], margin=1.0)
    assert s == pytest.approx(9.0) and area.kind == "STOP_SIGN"
    assert first_stop(pts, [StopArea(box(10, 12), active=False)])[0] is None        # green light
    assert first_stop(pts, [StopArea(box(-1, 1))])[0] is None                       # already on it
    assert first_stop(pts, [StopArea(box(30, 32))])[0] is None                      # beyond the plan
    s2, a2 = first_stop(pts, [StopArea(box(12, 13), "B"), StopArea(box(6, 7), "A")], margin=0.5)
    assert a2.kind == "A" and s2 == pytest.approx(5.5)                              # the nearest one


def test_unconstrained_retime_is_identity():
    pts = np.column_stack([np.cumsum([0, 2, 2.5, 3, 3, 2.8, 2.6]), [0, 0, .1, .3, .6, 1, 1.5]])
    assert np.array_equal(retime_plan(pts, DT), pts)


def test_stop_never_passes_stop_point_and_respects_braking():
    pts = straight(6.0)                                  # 0 .. 18 m, 6 m/s
    out, info = apply_constraints(pts, DT, [StopArea(box(10, 12))], margin=1.0, a_brake=3.0)
    s_out = arc_length(out)
    assert info["s_stop"] == pytest.approx(9.0)
    assert out[-1, 0] <= 9.0 + 1e-9 and np.all(np.diff(out[:, 0]) >= -1e-12)       # monotone, stops at 9 m
    assert out[-1, 0] == pytest.approx(9.0, abs=0.05)                               # reaches the stop point
    v = np.diff(out[:, 0]) / DT                                                     # never above the cap
    cap = speed_cap(out[:-1, 0], 9.0, None, 3.0)
    assert np.all(v <= np.maximum(cap, v[0]) + 1e-6)
    np.testing.assert_allclose(out[:, 1], 0.0)                                      # path shape kept
    assert s_out[-1] < arc_length(pts)[-1]


def test_speed_limit_slows_and_keeps_path():
    t = np.arange(7) * DT
    pts = np.column_stack([8.0 * t, 0.02 * (8.0 * t) ** 2])          # 8 m/s on a gentle curve
    out, info = apply_constraints(pts, DT, v_max=5.0)
    # the path is the plan's polyline: measure speed as arc length along it, not as the chord
    # between output points (shorter on a curve)
    s_out = np.interp(out[:, 0], pts[:, 0], arc_length(pts))
    v_arc = np.diff(s_out) / DT
    np.testing.assert_allclose(v_arc, 5.0, atol=1e-6)                 # exactly at the limit
    # every output point lies on that polyline
    np.testing.assert_allclose(out[:, 1], np.interp(out[:, 0], pts[:, 0], pts[:, 1]), atol=1e-9)
    slow = straight(3.0)
    assert np.allclose(retime_plan(slow, DT, v_max=5.0), slow)       # already below the limit


def test_stopped_plan_stays_stopped():
    pts = np.zeros((7, 2))
    out, _ = apply_constraints(pts, DT, [StopArea(box(1, 2))], v_max=5.0)
    assert np.array_equal(out, pts)


def test_bad_polygon():
    with pytest.raises(ValueError):
        StopArea([(0, 0), (1, 1)])
