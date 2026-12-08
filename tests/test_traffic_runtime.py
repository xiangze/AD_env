"""adenv.traffic.runtime: ego-frame stop lines -> constrained Bench2Drive plan (numpy only)."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from adenv.traffic import runtime as rt  # noqa: E402


def _straight_b2d(v=8.0, dt=0.5, m=6):
    """Plan at constant speed straight ahead, B2D frame [x right, y forward], no origin."""
    return np.column_stack([np.zeros(m), v * dt * np.arange(1, m + 1)])


def test_world_to_ego():
    # ego at (10, 5) heading +90 deg (map +y): a point 3 m further along +y is 3 m ahead
    p = rt.world_to_ego([[10.0, 8.0], [9.0, 5.0]], [10.0, 5.0], np.pi / 2)
    assert np.allclose(p, [[3.0, 0.0], [0.0, 1.0]])


def test_frame_roundtrip():
    p = np.array([[1.0, 2.0], [-3.0, 0.5]])
    assert np.allclose(rt.mpc_to_b2d(rt.b2d_to_mpc(p)), p)


def test_stop_area_points_forward():
    ar = rt.stop_area([[20.0, 1.75], [20.0, -1.75]], "TRAFFIC_LIGHT", depth=2.0)
    assert ar.contains([21.0, 0.0]) and not ar.contains([19.0, 0.0])
    with pytest.raises(ValueError):
        rt.stop_area([[1, 1], [1, 1]])


def test_unconstrained_is_identity():
    wp = _straight_b2d()
    out, info = rt.constrain_b2d_plan(wp, 0.5, [])
    assert np.array_equal(out, wp) and not info["constrained"]
    inactive = rt.stop_area([[10.0, 2], [10.0, -2]], "TRAFFIC_LIGHT", active=False)
    out, info = rt.constrain_b2d_plan(wp, 0.5, [inactive])
    assert np.array_equal(out, wp)


def test_stop_before_line_and_margin():
    wp = _straight_b2d()                                   # reaches 24 m
    line = rt.stop_area([[15.0, 2], [15.0, -2]], "TRAFFIC_LIGHT")
    out, info = rt.constrain_b2d_plan(wp, 0.5, [line], margins={"TRAFFIC_LIGHT": 3.5})
    assert info["s_stop"] == pytest.approx(11.5)
    assert out[:, 1].max() <= 11.5 + 1e-9                  # never past the stop point
    assert np.allclose(out[:, 0], 0.0)                     # same path
    assert out.shape == wp.shape


def test_line_beyond_plan_end_slows_down():
    wp = _straight_b2d()                                   # 24 m
    far = rt.stop_area([[30.0, 2], [30.0, -2]], "STOP_SIGN")
    out, info = rt.constrain_b2d_plan(wp, 0.5, [far], margins={"STOP_SIGN": 2.0})
    assert info["s_stop"] == pytest.approx(28.0)
    assert out[-1, 1] < wp[-1, 1]                          # the cap sqrt(2 a (28 - s)) bites
    near_only, _ = rt.constrain_b2d_plan(wp, 0.5, [far], search_extend=0.0)
    assert np.array_equal(near_only, wp)                   # without the search extension: missed


def test_earliest_stop_wins_with_kind_margins():
    wp = _straight_b2d()
    tl = rt.stop_area([[14.0, 2], [14.0, -2]], "TRAFFIC_LIGHT")
    st = rt.stop_area([[13.0, 2], [13.0, -2]], "STOP_SIGN")
    _, info = rt.constrain_b2d_plan(wp, 0.5, [tl, st], margins={"TRAFFIC_LIGHT": 3.5, "STOP_SIGN": 1.0})
    assert info["stop_kind"] == "TRAFFIC_LIGHT" and info["s_stop"] == pytest.approx(10.5)


def test_speed_limit_only():
    wp = _straight_b2d(v=10.0)
    out, info = rt.constrain_b2d_plan(wp, 0.5, [], v_max=5.0)
    step = np.diff(np.vstack([[0, 0], out]), axis=0)
    assert np.all(np.linalg.norm(step, axis=1) <= 5.0 * 0.5 + 1e-9)
    assert info["v_max"] == 5.0 and info["s_stop"] is None


def test_stop_sign_latch_cycle():
    latch = rt.StopSignLatch(hold=0.5, near=6.0, release=30.0, forget=3.0)
    dt = 0.05
    assert latch.active("s", 20.0, 5.0, dt)                # approaching
    for _ in range(9):
        assert latch.active("s", 3.0, 0.05, dt)            # stopped, not long enough yet
    assert not latch.active("s", 3.0, 0.05, dt)            # 0.5 s still -> released
    assert not latch.active("s", 2.0, 3.0, dt)             # driving off: stays released
    assert not latch.active("s", None, 3.0, dt)            # briefly off the path: still released
    assert latch.cleared() == ["s"]
    for _ in range(int(3.0 / dt)):
        latch.active("s", None, 5.0, dt)
    assert latch.active("s", 20.0, 5.0, dt)                # forgotten -> armed for the next visit


def test_stop_sign_latch_needs_to_be_near():
    latch = rt.StopSignLatch(hold=0.1)
    for _ in range(10):
        assert latch.active("s", 15.0, 0.0, 0.05)          # stopped too far away: does not count
