"""Unit / kinematic closed-loop tests for closedloop/team_code/trajectory_tracker.py (no CARLA, no GPU).

    # in the container (make b2d-test), or on the host:
    PYTHONPATH=closedloop/team_code:Bench2DriveZoo/team_code AD_CONTROL_ROOT=$PWD \
        python -m pytest -q closedloop/tests

Runs without submodules too: if Bench2DriveZoo/team_code/pid_controller.py is absent,
closedloop/tests/_upstream/pid_controller.py (verbatim copy, same SHA) is used instead.
"""
import math
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
os.environ.setdefault("AD_CONTROL_ROOT", REPO)
for p in (os.path.join(REPO, "closedloop", "team_code"), os.path.join(REPO, "Bench2DriveZoo", "team_code")):
    if p not in sys.path:
        sys.path.insert(0, p)
# Without the Bench2DriveZoo submodule (e.g. CPU-only CI), use the verbatim copy of its
# team_code/pid_controller.py pinned to the submodule SHA (see _upstream/NOTICE.md).
_UPSTREAM_COPY = os.path.join(HERE, "_upstream")
if not os.path.isfile(os.path.join(REPO, "Bench2DriveZoo", "team_code", "pid_controller.py")) \
        and _UPSTREAM_COPY not in sys.path:
    sys.path.append(_UPSTREAM_COPY)

import trajectory_tracker as tt  # noqa: E402
from pid_controller import PIDController  # noqa: E402

GAIN = 0.36848336
L_EFF = 1.327
TRACKERS = ["lqr", "simple"]  # acados needs the WITH_ACADOS=1 image


def arc_waypoints(v, curvature, n=6, dt=0.5):
    """Ego-frame plan on a circular arc. B2D frame: x right, y forward. curvature>0 = turn right."""
    s = v * dt * np.arange(1, n + 1)
    if abs(curvature) < 1e-9:
        return np.stack([np.zeros(n), s], axis=1)
    r = 1.0 / curvature
    th = s / r
    return np.stack([r * (1 - np.cos(th)), r * np.sin(th)], axis=1)


def test_pid_mode_is_identical_to_upstream():
    wp = arc_waypoints(6.0, 0.02)
    target = np.array([1.0, 20.0])
    ref = PIDController()
    tr = tt.TrajectoryTracker(controller="pid")
    for speed in (0.0, 3.0, 6.0, 9.0):
        a = ref.control_pid(wp, np.float64(speed), target)
        b = tr.control_pid(wp, np.float64(speed), target)
        assert a[0] == b[0] and a[1] == b[1] and a[2] == b[2]


def test_frame_conversion():
    m = tt.b2d_to_mpc(np.array([[1.0, 5.0]]))  # 1 m right, 5 m ahead
    np.testing.assert_allclose(m, [[5.0, -1.0]])


@pytest.mark.parametrize("controller", TRACKERS)
def test_steer_sign(controller):
    target = np.array([0.0, 20.0])
    for curv, sign in ((0.0, 0), (0.03, +1), (-0.03, -1)):
        tr = tt.TrajectoryTracker(controller=controller, steer_rate_max=0)
        steer, thr, brk, meta = tr.control_pid(arc_waypoints(6.0, curv), np.float64(6.0), target)
        assert meta["tracker_mode"] == controller, meta
        if sign == 0:
            assert abs(steer) < 0.05
        else:
            assert np.sign(steer) == sign, (curv, steer)


@pytest.mark.parametrize("controller", TRACKERS)
def test_low_speed_falls_back_to_pid(controller):
    tr = tt.TrajectoryTracker(controller=controller)
    *_, meta = tr.control_pid(arc_waypoints(0.2, 0.0), np.float64(0.2), np.array([0.0, 10.0]))
    assert meta["tracker_mode"] == "pid_lowspeed"


def test_solver_exception_falls_back(monkeypatch):
    tr = tt.TrajectoryTracker(controller="lqr")

    def boom(*a, **k):
        raise RuntimeError("synthetic")

    monkeypatch.setattr(tr, "_solve", boom)
    steer, *_, meta = tr.control_pid(arc_waypoints(6.0, 0.02), np.float64(6.0), np.array([0.0, 20.0]))
    assert meta["tracker_mode"] == "pid_fallback" and "synthetic" in meta["tracker_error"]
    assert steer == meta["steer_pid"]


def _acados_like(monkeypatch, fail_every):
    """A tracker that behaves like controller=acados without acados: the primary solve fails on
    every `fail_every`-th call (0 = never) and otherwise returns a fixed command."""
    monkeypatch.setattr(tt.TrajectoryTracker, "_make_backend", lambda self: object())
    tr = tt.TrajectoryTracker(controller="acados", steer_rate_max=0)
    calls = {"n": 0}

    def solve(ref, tf, v):
        calls["n"] += 1
        if fail_every and calls["n"] % fail_every == 0:
            raise RuntimeError("acados fallback=solver_error")
        return 0.0, 0.05, {"status": 0}

    monkeypatch.setattr(tr, "_solve", solve)
    return tr


def test_acados_failure_falls_back_to_lqr_and_is_counted(monkeypatch):
    tr = _acados_like(monkeypatch, fail_every=4)
    wp, v, tgt = arc_waypoints(6.0, 0.02), np.float64(6.0), np.array([0.0, 20.0])
    modes = [tr.control_pid(wp, v, tgt)[3]["tracker_mode"] for _ in range(20)]
    assert modes.count("lqr_fallback") == 5 and modes.count("acados") == 15
    *_, meta = tr.control_pid(wp, v, tgt)          # 21st call succeeds
    st = tr.stats()
    assert st["counts"] == {"ticks": 21, "lowspeed": 0, "solved": 16, "fallback_lqr": 5, "fallback_pid": 0}
    assert st["fallback_rate"] == pytest.approx(5 / 21)
    assert len(st["solve_ms"]) == 21 and st["solve_ms_p50"] >= 0 and st["solve_ms_p99"] >= st["solve_ms_p50"]


def test_lqr_fallback_steers_like_the_lqr(monkeypatch):
    """The fallback command is the LQR's own command for the same tick."""
    lqr = tt.TrajectoryTracker(controller="lqr", steer_rate_max=0)   # before _acados_like patches the class
    tr = _acados_like(monkeypatch, fail_every=1)
    wp, v, tgt = arc_waypoints(6.0, 0.03), np.float64(6.0), np.array([0.0, 20.0])
    s_fb, *_, m_fb = tr.control_pid(wp, v, tgt)
    s_lqr, *_, m_lqr = lqr.control_pid(wp, v, tgt)
    assert m_lqr["tracker_mode"] == "lqr"
    assert m_fb["tracker_mode"] == "lqr_fallback" and "solver_error" in m_fb["tracker_error"]
    assert s_fb == pytest.approx(s_lqr)


def test_lowspeed_and_pid_fallback_counts(monkeypatch):
    tr = tt.TrajectoryTracker(controller="lqr")
    tr.control_pid(arc_waypoints(0.2, 0.0), np.float64(0.2), np.array([0.0, 10.0]))   # low speed
    monkeypatch.setattr(tr, "_solve", lambda *a: (_ for _ in ()).throw(RuntimeError("x")))
    tr.control_pid(arc_waypoints(6.0, 0.02), np.float64(6.0), np.array([0.0, 20.0]))  # lqr fails -> PID
    c = tr.stats()["counts"]
    assert c == {"ticks": 2, "lowspeed": 1, "solved": 0, "fallback_lqr": 0, "fallback_pid": 1}
    assert tr.stats()["fallback_rate"] == 1.0          # of the ticks that were tracked (not low speed)


@pytest.mark.parametrize("n_wp", [6, 8])
def test_reference_grid(n_wp):
    ref, tf = tt.plan_to_reference(arc_waypoints(5.0, 0.0, n=n_wp), 20, 0.5, 5.0)
    assert ref.shape == (21, 4) and math.isclose(tf, 0.5 * n_wp)
    np.testing.assert_allclose(ref[1:, 3], 5.0, atol=1e-6)


@pytest.mark.parametrize("controller", ["pid"] + TRACKERS)
def test_closed_loop_kinematic_arc(controller):
    """Drive a kinematic bicycle (same calibrated gain/wheelbase) along a R=40 m right curve.
    The planner always outputs the ideal arc relative to the current pose; the tracker has to
    keep the cross-track error small (checks frame, sign and gain consistency end to end)."""
    R, v, dt = 40.0, 6.0, 0.05
    tr = tt.TrajectoryTracker(controller=controller)
    # world frame: X forward at start, Y left; circle centre at (0, -R) -> right turn
    x, y, yaw = 0.0, 0.0, 0.0
    errs = []
    for _ in range(400):  # 20 s
        # ideal path points ahead, expressed in the ego B2D frame
        phi0 = math.atan2(x, y + R)  # angle around the centre (0 at the start point)
        pts = []
        for k in range(1, 7):
            phi = phi0 + v * 0.5 * k / R
            px, py = R * math.sin(phi), -R + R * math.cos(phi)
            dx, dy = px - x, py - y
            fwd = dx * math.cos(yaw) + dy * math.sin(yaw)
            left = -dx * math.sin(yaw) + dy * math.cos(yaw)
            pts.append([-left, fwd])
        steer, *_ = tr.control_pid(np.array(pts), np.float64(v), np.array(pts[-1]))
        delta = -GAIN * steer  # CARLA +right -> wheel angle +left
        x += v * math.cos(yaw) * dt
        y += v * math.sin(yaw) * dt
        yaw += v / L_EFF * math.tan(delta) * dt
        errs.append(abs(math.hypot(x, y + R) - R))
    assert max(errs[100:]) < 1.0, (controller, max(errs[100:]))


# ---------------------------------------------------------------- ADAgentMixin (no CARLA / model)
class _FakeUpstreamAgent:
    """Mimics the parts of UniadAgent/VadAgent the mixin touches."""

    def setup(self, path_to_conf_file):
        self.pidcontroller = PIDController()
        self.step = -1
        self.metric_info = {}
        self.pid_metadata = None
        self.save_path = None
        self.upstream_saved = 0
        self.destroyed = False

    def save(self, tick_data):
        self.upstream_saved += 1

    def destroy(self):
        self.destroyed = True


def test_agent_mixin_light_save(tmp_path, monkeypatch):
    import json
    import pathlib
    from ad_agent_base import ADAgentMixin

    class Agent(ADAgentMixin, _FakeUpstreamAgent):
        pass

    monkeypatch.setenv("B2D_CONTROLLER", "lqr")
    monkeypatch.setenv("B2D_METRIC_FLUSH_STEPS", "50")
    ag = Agent()
    ag.setup("cfg.py+ckpt.pth+route_save_name")
    assert isinstance(ag.pidcontroller, tt.TrajectoryTracker) and ag.pidcontroller.controller == "lqr"
    ag.save_path = pathlib.Path(tmp_path)
    for s in range(0, 121):
        ag.step = s
        ag.metric_info[s] = {"location": [s, 0, 0]}
        ag.pid_metadata = {"step": s}
        ag.save({"imgs": None})
    assert ag.upstream_saved == 0                      # no PNGs
    assert len(list((tmp_path / "meta").glob("*.json"))) == 13   # every 10 steps: 0..120
    assert len(json.load(open(tmp_path / "metric_info.json"))) == 101   # last flush at step 100
    ag.destroy()
    assert ag.destroyed and len(json.load(open(tmp_path / "metric_info.json"))) == 121
    st = json.load(open(tmp_path / "tracker_stats.json"))        # C3: per-route tracker statistics
    assert st["controller"] == "lqr" and set(st["counts"]) >= {"ticks", "solved", "fallback_lqr", "fallback_pid"}


def test_agent_mixin_save_images_passthrough(monkeypatch):
    from ad_agent_base import ADAgentMixin

    class Agent(ADAgentMixin, _FakeUpstreamAgent):
        pass

    monkeypatch.setenv("B2D_SAVE_IMAGES", "1")
    ag = Agent()
    ag.setup("x")
    ag.save({})
    assert ag.upstream_saved == 1


# ---------------------------------------------------------------- traffic constraints (C4)
class _FakeTraffic:
    """Stands in for lanelet2_traffic.Lanelet2Traffic: stops the plan at s_stop (no CARLA)."""

    def __init__(self, s_stop=None, fail=False):
        self.s_stop, self.fail, self.calls = s_stop, fail, 0

    def constrain(self, wp, speed, wp_dt):
        self.calls += 1
        if self.fail:
            raise RuntimeError("map not found")
        if self.s_stop is None:
            return wp, {"constrained": False}
        out = wp.copy()
        out[:, 1] = np.minimum(out[:, 1], self.s_stop)
        out[:, 0] = np.where(wp[:, 1] > self.s_stop, np.interp(self.s_stop, wp[:, 1], wp[:, 0]), wp[:, 0])
        return out, {"constrained": True, "s_stop": self.s_stop, "stop_kind": "TRAFFIC_LIGHT"}

    def stats(self):
        return {"counts": {"ticks": self.calls}}


@pytest.mark.parametrize("controller", ["pid", "lqr"])
def test_traffic_off_by_default_and_unconstrained_is_identical(controller, monkeypatch):
    monkeypatch.delenv("B2D_TRAFFIC", raising=False)
    assert tt.make_tracker_from_env().traffic is None
    wp, target = arc_waypoints(6.0, 0.02), np.array([0.0, 20.0])
    base = tt.TrajectoryTracker(controller=controller)
    free = tt.TrajectoryTracker(controller=controller, traffic=_FakeTraffic(None))
    for _ in range(5):
        a = base.control_pid(wp, np.array(6.0), target)
        b = free.control_pid(wp, np.array(6.0), target)
        assert a[0] == pytest.approx(b[0]) and a[1] == pytest.approx(b[1]) and bool(a[2]) == bool(b[2])
    assert free.stats()["traffic"]["counts"]["ticks"] == 5


@pytest.mark.parametrize("controller", ["pid", "lqr"])
def test_traffic_stop_brakes_but_keeps_steering(controller):
    wp, target = arc_waypoints(6.0, 0.02), np.array([0.0, 20.0])
    base = tt.TrajectoryTracker(controller=controller)
    stop = tt.TrajectoryTracker(controller=controller, traffic=_FakeTraffic(s_stop=0.0))
    for _ in range(3):
        sb, tb, bb, _ = base.control_pid(wp, np.array(6.0), target)
        ss, ts, bs, meta = stop.control_pid(wp, np.array(6.0), target)
    assert ss == pytest.approx(sb)                       # steering from the original plan
    assert bs and ts == 0.0 and not bb                   # brake only with the stop
    assert meta["traffic"]["constrained"] and meta["traffic"]["stop_kind"] == "TRAFFIC_LIGHT"


def test_traffic_error_drives_unconstrained_and_is_counted():
    wp, target = arc_waypoints(6.0, 0.0), np.array([0.0, 20.0])
    base = tt.TrajectoryTracker(controller="pid")
    bad = tt.TrajectoryTracker(controller="pid", traffic=_FakeTraffic(fail=True))
    a = base.control_pid(wp, np.array(6.0), target)
    b = bad.control_pid(wp, np.array(6.0), target)
    assert a[1] == pytest.approx(b[1]) and bool(a[2]) == bool(b[2])
    assert "traffic_error" in b[3] and bad.stats()["traffic"]["tracker_errors"] == 1


# ---- C3a: route-target gate ------------------------------------------------------------------
@pytest.mark.parametrize("controller", TRACKERS)
def test_target_gate_hands_steering_to_the_pid_when_it_aims_at_the_target(controller):
    wp = arc_waypoints(6.0, -0.05)                 # the plan bends left
    target = np.array([0.0, 20.0])                 # the route goes straight on: smaller angle
    ref = PIDController()
    steer_ref, *_ , meta_ref = ref.control_pid(wp, np.float64(6.0), target)
    assert tt.pid_aims_at_target(meta_ref)
    off = tt.TrajectoryTracker(controller=controller, steer_rate_max=0)
    *_, meta_off = off.control_pid(wp, np.float64(6.0), target)
    assert meta_off["tracker_mode"] == controller             # default: the tracker steers
    on = tt.TrajectoryTracker(controller=controller, steer_rate_max=0, target_gate=True)
    steer, thr, brk, meta = on.control_pid(wp, np.float64(6.0), target)
    assert meta["tracker_mode"] == "pid_target" and steer == steer_ref
    assert on.stats()["counts"]["target_gate"] == 1


@pytest.mark.parametrize("controller", TRACKERS)
def test_target_gate_keeps_the_tracker_when_the_plan_is_closer(controller):
    wp = arc_waypoints(6.0, 0.0)                   # straight plan
    target = np.array([8.0, 20.0])                 # target off to the right: larger angle
    ref = PIDController()
    *_, meta_ref = ref.control_pid(wp, np.float64(6.0), target)
    assert not tt.pid_aims_at_target(meta_ref)
    on = tt.TrajectoryTracker(controller=controller, steer_rate_max=0, target_gate=True)
    *_, meta = on.control_pid(wp, np.float64(6.0), target)
    assert meta["tracker_mode"] == controller


def test_target_gate_env(monkeypatch):
    monkeypatch.setenv("B2D_CONTROLLER", "lqr")
    assert tt.make_tracker_from_env().target_gate is False
    monkeypatch.setenv("B2D_TRACK_TARGET_GATE", "1")
    assert tt.make_tracker_from_env().target_gate is True


def test_tuning_weights_reach_the_lqr(monkeypatch):
    monkeypatch.setenv("B2D_CONTROLLER", "lqr")
    monkeypatch.setenv("B2D_LQR_Q", "1,1,1,1")
    monkeypatch.setenv("B2D_LQR_R", "0.1,100")
    tr = tt.make_tracker_from_env()
    np.testing.assert_allclose(np.diag(tr._backend.Q), [1, 1, 1, 1])
    np.testing.assert_allclose(np.diag(tr._backend.R), [0.1, 100])
    monkeypatch.setenv("B2D_LQR_Q", "")
    monkeypatch.setenv("B2D_LQR_R", "")
    tr = tt.make_tracker_from_env()                       # empty = the LQR defaults
    np.testing.assert_allclose(np.diag(tr._backend.Q), [10, 10, 1, 1])


def test_heavier_steering_weight_steers_less():
    wp = arc_waypoints(6.0, -0.05)
    target = np.array([-3.0, 20.0])
    a = tt.TrajectoryTracker(controller="lqr", steer_rate_max=0)
    b = tt.TrajectoryTracker(controller="lqr", steer_rate_max=0, lqr_q=(1, 1, 1, 1), lqr_r=(0.1, 100))
    sa = a.control_pid(wp, np.float64(6.0), target)[0]
    sb = b.control_pid(wp, np.float64(6.0), target)[0]
    assert np.sign(sa) == np.sign(sb) == -1 and abs(sb) < abs(sa)
