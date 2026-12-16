"""closedloop/team_code/lanelet2_traffic.py on a real map without a CARLA server.

Town01's Lanelet2 map is built from CARLA's OpenDRIVE into tmp_path; the leaderboard's
CarlaDataProvider is replaced by a stand-in that serves the offline carla.Map, a hero transform and
fake traffic-light actors. Needs carla (PythonAPI), /opt/carla/.../Town01.xodr and lanelet2:
`make lanelet2-test` (b2dzoo image).
"""
import math
import os
import sys
import types

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
for p in (os.path.join(REPO, "src"), os.path.join(REPO, "src", "tools_cosim"),
          os.path.join(REPO, "closedloop", "team_code")):
    if p not in sys.path:
        sys.path.insert(0, p)

import carla  # noqa: E402

import carla_lanelet2_map as builder  # noqa: E402
from adenv.traffic import lanelet2_map as lm  # noqa: E402

CARLA_ROOT = os.environ.get("CARLA_ROOT_OFFLINE", "/opt/carla")


class _TL:
    def __init__(self, sid, state, stop_locs=()):
        self.sid, self.state, self._stops = sid, state, list(stop_locs)

    def get_opendrive_id(self):
        return self.sid

    def get_stop_waypoints(self):
        return [types.SimpleNamespace(transform=types.SimpleNamespace(location=l)) for l in self._stops]


class _Actors(list):
    def filter(self, pattern):
        return [a for a in self if pattern == "traffic.traffic_light" and isinstance(a, _TL)]


class _CDP:
    cmap = None
    hero_tf = None
    actors = _Actors()

    @staticmethod
    def get_map():
        return _CDP.cmap

    @staticmethod
    def get_world():
        return types.SimpleNamespace(get_actors=lambda: _CDP.actors)

    @staticmethod
    def get_hero_actor():
        return types.SimpleNamespace(get_transform=lambda: _CDP.hero_tf)


@pytest.fixture(scope="module")
def town01(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("maps"))
    builder.build_town("Town01", CARLA_ROOT, out, step=2.0, dedup=5.0)
    with open(builder.find_xodr(CARLA_ROOT, "Town01")) as f:
        cmap = carla.Map("Town01", f.read())
    _, index = lm.load_map(os.path.join(out, "Town01.osm"), os.path.join(out, "Town01.json"))
    mod = types.ModuleType("srunner.scenariomanager.carla_data_provider")
    mod.CarlaDataProvider = _CDP
    sys.modules.setdefault("srunner", types.ModuleType("srunner"))
    sys.modules.setdefault("srunner.scenariomanager", types.ModuleType("srunner.scenariomanager"))
    sys.modules["srunner.scenariomanager.carla_data_provider"] = mod
    _CDP.cmap = cmap
    return out, cmap, index


def _approach(index, cmap, back=12.0):
    """A light whose lane is straight for `back` m before the line:
    (signal id, line, ego position, forward unit vector, lanelet of the line)."""
    for sg in index["signals"]:
        if sg["kind"] != "TRAFFIC_LIGHT":
            continue
        line = np.array(sg["stop_line"])
        d = line[1] - line[0]
        fwd = np.array([-d[1], d[0]]) / np.linalg.norm(d)
        ego = line.mean(axis=0) - back * fwd
        loc = carla.Location(x=float(ego[0]), y=float(-ego[1]), z=0.0)
        wp = cmap.get_waypoint(loc)
        if wp is None or wp.is_junction:
            continue
        lane_fwd = wp.transform.get_forward_vector()
        if np.dot([lane_fwd.x, -lane_fwd.y], fwd) > 0.99 and wp.transform.location.distance(loc) < 0.5:
            return sg["signal_id"], line, ego, fwd, sg["lanelet"]
    raise AssertionError("no straight approach to a light in Town01")


def _set_ego(ego, fwd):
    yaw_deg = -math.degrees(math.atan2(fwd[1], fwd[0]))      # map frame -> CARLA yaw
    _CDP.hero_tf = carla.Transform(carla.Location(x=float(ego[0]), y=float(-ego[1]), z=0.0),
                                   carla.Rotation(yaw=yaw_deg))


def _plan(v=8.0):
    return np.column_stack([np.zeros(6), v * 0.5 * np.arange(1, 7)])   # B2D frame, 24 m straight


def test_red_stops_green_goes(town01):
    import lanelet2_traffic as l2t
    maps, cmap, index = town01
    sid, line, ego, fwd, lid = _approach(index, cmap, back=12.0)
    _set_ego(ego, fwd)
    tl = _TL(sid, carla.TrafficLightState.Red)
    _CDP.actors = _Actors([tl])
    tr = l2t.Lanelet2Traffic(maps, geom="lanelet2", speed_limit=False)
    out, info = tr.constrain(_plan(), 8.0, 0.5)
    assert info["constrained"] and info["stop_kind"] == "TRAFFIC_LIGHT"
    assert info["s_stop"] == pytest.approx(12.0 - 3.5, abs=0.3)          # line 12 m ahead, 3.5 m margin
    assert out[:, 1].max() <= info["s_stop"] + 1e-6
    tl.state = carla.TrafficLightState.Green
    out, info = tr.constrain(_plan(), 8.0, 0.5)
    assert not info["constrained"] and np.allclose(out, _plan())
    assert tr.stats()["counts"]["stop_tl"] == 1 and tr.stats()["town"] == "Town01"


def test_actor_geometry_moves_the_line(town01):
    import lanelet2_traffic as l2t
    maps, cmap, index = town01
    sid, line, ego, fwd, lid = _approach(index, cmap, back=12.0)
    _set_ego(ego, fwd)
    stop = line.mean(axis=0) + 2.0 * fwd                                 # the actor's line 2 m further
    tl = _TL(sid, carla.TrafficLightState.Red, [carla.Location(x=float(stop[0]), y=float(-stop[1]), z=0.0)])
    _CDP.actors = _Actors([tl])
    tr = l2t.Lanelet2Traffic(maps, geom="actor", speed_limit=False)
    _, info = tr.constrain(_plan(), 8.0, 0.5)
    assert info["s_stop"] == pytest.approx(14.0 - 3.5, abs=0.3)
    offset = tr.stats()["geom_offsets_m"]["TRAFFIC_LIGHT:%s:%d" % (sid, lid)]
    assert offset == pytest.approx(2.0, abs=0.05)


def test_speed_limit_from_lanelet2(town01):
    import lanelet2_traffic as l2t
    maps, cmap, index = town01
    sid, line, ego, fwd, lid = _approach(index, cmap, back=12.0)
    _set_ego(ego, fwd)
    _CDP.actors = _Actors([_TL(sid, carla.TrafficLightState.Green)])
    tr = l2t.Lanelet2Traffic(maps, geom="lanelet2", speed_limit=True)
    out, info = tr.constrain(_plan(v=20.0), 20.0, 0.5)
    assert info["v_max"] is not None and info["v_max"] < 20.0
    step = np.linalg.norm(np.diff(np.vstack([[0, 0], out]), axis=0), axis=1)
    assert np.all(step <= info["v_max"] * 0.5 + 1e-6)


def test_off_the_map_is_unconstrained(town01):
    import lanelet2_traffic as l2t
    maps, cmap, index = town01
    _CDP.hero_tf = carla.Transform(carla.Location(x=1e5, y=1e5, z=0.0), carla.Rotation(yaw=0.0))
    tr = l2t.Lanelet2Traffic(maps, geom="lanelet2")
    out, info = tr.constrain(_plan(), 8.0, 0.5)
    # get_waypoint projects to the nearest road, so far away it still finds a lane; either way the
    # call must not fail and returns a plan of the same shape
    assert out.shape == _plan().shape


def test_lines_at_the_start_are_ignored(town01):
    import lanelet2_traffic as l2t
    maps, cmap, index = town01
    sid, line, ego, fwd, lid = _approach(index, cmap, back=12.0)
    tl = _TL(sid, carla.TrafficLightState.Red)
    _CDP.actors = _Actors([tl])
    near = line.mean(axis=0) - 6.0 * fwd
    # spawned 6 m before a red light: ignored for the whole route
    _set_ego(near, fwd)
    tr = l2t.Lanelet2Traffic(maps, geom="lanelet2", speed_limit=False)
    for _ in range(3):
        out, info = tr.constrain(_plan(), 0.0, 0.5)
        assert not info["constrained"] and np.allclose(out, _plan())
    st = tr.stats()
    assert st["start_ignored"] == ["TRAFFIC_LIGHT:%s" % sid] and st["counts"]["start_ignored"] == 1
    # spawned 12 m before it and driven to 6 m: still a stop
    _set_ego(ego, fwd)
    tr = l2t.Lanelet2Traffic(maps, geom="lanelet2", speed_limit=False)
    tr.constrain(_plan(), 8.0, 0.5)
    _set_ego(near, fwd)
    _, info = tr.constrain(_plan(), 8.0, 0.5)
    assert info["stop_kind"] == "TRAFFIC_LIGHT" and tr.stats()["start_ignored"] == []
    # start_ignore=0 turns it off
    tr = l2t.Lanelet2Traffic(maps, geom="lanelet2", speed_limit=False, start_ignore=0.0)
    _, info = tr.constrain(_plan(), 0.0, 0.5)
    assert info["stop_kind"] == "TRAFFIC_LIGHT"


def _as_stop_sign(tr):
    """Town01 has no stop signs: relabel its lights as stop signs (geometry is the same)."""
    orig = tr._stop_lines

    def lines(lid):
        return [("STOP_SIGN", sid, line) for _, sid, line in orig(lid)]
    tr._stop_lines = lines


def test_stop_sign_at_the_start_is_deferred_until_the_ego_has_moved(town01):
    import lanelet2_traffic as l2t
    maps, cmap, index = town01
    sid, line, ego, fwd, lid = _approach(index, cmap, back=12.0)
    _CDP.actors = _Actors([])
    tr = l2t.Lanelet2Traffic(maps, geom="lanelet2", speed_limit=False, stop_near=3.5)
    tr._ensure_town()
    _as_stop_sign(tr)
    mid = line.mean(axis=0)
    _set_ego(mid - 6.0 * fwd, fwd)                     # spawned 6 m before the sign
    for _ in range(20):                                # standing at the spawn point does not count
        _, info = tr.constrain(_plan(), 0.0, 0.5)
        assert not info["constrained"]
    assert tr.stats()["start_deferred"] == ["STOP_SIGN:%s" % sid] and tr.stats()["start_ignored"] == []
    _set_ego(mid - 3.0 * fwd, fwd)                     # moved 3 m: the sign applies again
    _, info = tr.constrain(_plan(), 2.0, 0.5)
    assert info["stop_kind"] == "STOP_SIGN"
    for _ in range(10):                                # stops 3 m before it for 0.5 s: released
        _, info = tr.constrain(_plan(), 0.0, 0.5)
    _, info = tr.constrain(_plan(), 0.0, 0.5)
    assert not info["constrained"]


def test_stop_sign_latch_counts_only_close_to_the_sign(town01):
    import lanelet2_traffic as l2t
    maps, cmap, index = town01
    sid, line, ego, fwd, lid = _approach(index, cmap, back=12.0)
    _CDP.actors = _Actors([])
    mid = line.mean(axis=0)
    for near, released in ((3.5, False), (6.0, True)):
        tr = l2t.Lanelet2Traffic(maps, geom="lanelet2", speed_limit=False, stop_near=near)
        tr._ensure_town()
        _as_stop_sign(tr)
        _set_ego(ego, fwd)                             # spawned 12 m before: not a start line
        tr.constrain(_plan(), 8.0, 0.5)
        _set_ego(mid - 5.0 * fwd, fwd)                 # stands still 5 m before the sign
        for _ in range(11):
            _, info = tr.constrain(_plan(), 0.0, 0.5)
        assert (not info["constrained"]) == released, near


def test_light_at_the_start_is_still_ignored_with_the_defer(town01):
    import lanelet2_traffic as l2t
    maps, cmap, index = town01
    sid, line, ego, fwd, lid = _approach(index, cmap, back=12.0)
    _CDP.actors = _Actors([_TL(sid, carla.TrafficLightState.Red)])
    _set_ego(line.mean(axis=0) - 6.0 * fwd, fwd)
    tr = l2t.Lanelet2Traffic(maps, geom="lanelet2", speed_limit=False)
    tr.constrain(_plan(), 0.0, 0.5)
    _set_ego(line.mean(axis=0) - 3.0 * fwd, fwd)       # moved 3 m: the light stays ignored
    _, info = tr.constrain(_plan(), 2.0, 0.5)
    assert not info["constrained"] and tr.stats()["start_deferred"] == []


def _stop_and_release(tr, mid, fwd, back=3.0):
    """Ego stops `back` m before a (relabelled) stop sign until the latch releases it."""
    _set_ego(mid - 12.0 * fwd, fwd)                    # spawned 12 m before: not a start line
    tr.constrain(_plan(), 8.0, 0.5)
    _set_ego(mid - back * fwd, fwd)
    for _ in range(11):
        _, info = tr.constrain(_plan(), 0.0, 0.5)
    return info


def test_default_latch_radius_covers_the_pid_creep_stop(town01):
    """actor geometry: standing 3.6 m from the line (route 27529) releases the sign; 4.5 m does not."""
    import lanelet2_traffic as l2t
    maps, cmap, index = town01
    sid, line, ego, fwd, lid = _approach(index, cmap, back=12.0)
    _CDP.actors = _Actors([])
    mid = line.mean(axis=0)
    for back, released in ((3.6, True), (4.5, False)):
        tr = l2t.Lanelet2Traffic(maps, geom="actor", speed_limit=False)
        tr._ensure_town()
        _as_stop_sign(tr)
        assert tr.stop_near == pytest.approx(3.9)
        info = _stop_and_release(tr, mid, fwd, back)
        assert (not info["constrained"]) == released, back


def test_restart_plan_follows_the_lane_after_a_stop_sign(town01):
    import lanelet2_traffic as l2t
    maps, cmap, index = town01
    sid, line, ego, fwd, lid = _approach(index, cmap, back=12.0)
    _CDP.actors = _Actors([])
    mid = line.mean(axis=0)
    zero = np.zeros((6, 2))
    target = np.array([0.0, 30.0])                     # route target 30 m straight ahead (B2D frame)
    off = l2t.Lanelet2Traffic(maps, geom="lanelet2", speed_limit=False, stop_near=3.5)
    off._ensure_town()
    _as_stop_sign(off)
    _stop_and_release(off, mid, fwd)
    assert off.restart_plan(zero, target, 0.5) is None                 # off by default

    tr = l2t.Lanelet2Traffic(maps, geom="lanelet2", speed_limit=False, stop_near=3.5, restart=True)
    tr._ensure_town()
    _as_stop_sign(tr)
    _set_ego(mid - 12.0 * fwd, fwd)
    tr.constrain(_plan(), 8.0, 0.5)
    assert tr.restart_plan(zero, target, 0.5) is None                  # no stop sign released yet
    info = _stop_and_release(tr, mid, fwd)
    assert not info["constrained"] and tr.stats()["counts"]["restart_events"] == 1
    assert tr.restart_plan(_plan(), target, 0.5) is None               # the agent's plan moves: keep it
    rp = tr.restart_plan(zero, target, 0.5)
    assert rp.shape == (6, 2)
    # 2 m/s x 0.5 s steps along the (straight) lane: 1, 2, ... 6 m ahead, on the lane centre
    assert np.allclose(rp[:, 1], np.arange(1, 7) * 1.0, atol=0.2)
    assert np.abs(rp[:, 0]).max() < 0.5
    assert tr.stats()["counts"]["restart"] == 1
    # driven more than restart_dist (10 m) from where the sign was released: over
    _set_ego(mid + 8.0 * fwd, fwd)
    tr.constrain(zero, 2.0, 0.5)
    assert tr.restart_plan(zero, target, 0.5) is None


def test_tracker_uses_the_restart_plan(town01):
    import lanelet2_traffic as l2t
    from trajectory_tracker import TrajectoryTracker
    maps, cmap, index = town01
    sid, line, ego, fwd, lid = _approach(index, cmap, back=12.0)
    _CDP.actors = _Actors([])
    mid = line.mean(axis=0)
    tr = l2t.Lanelet2Traffic(maps, geom="lanelet2", speed_limit=False, stop_near=3.5, restart=True)
    tr._ensure_town()
    _as_stop_sign(tr)
    _stop_and_release(tr, mid, fwd)
    trk = TrajectoryTracker(controller="pid", traffic=tr)
    steer, thr, brk, meta = trk.control_pid(np.zeros((6, 2)), np.array(0.0), np.array([0.0, 30.0]))
    assert meta.get("restart") is True and thr > 0.0 and not brk
    trk2 = TrajectoryTracker(controller="pid",
                             traffic=l2t.Lanelet2Traffic(maps, geom="lanelet2", speed_limit=False))
    _, thr2, brk2, meta2 = trk2.control_pid(np.zeros((6, 2)), np.array(0.0), np.array([0.0, 30.0]))
    assert "restart" not in meta2 and brk2


def _drive_zero_plan(tr, mid, fwd, start=7.4, seconds=40.0):
    """Agent plans all zeros from `start` m before a stop sign; point mass driven by the tracker's
    throttle/brake. Returns (distances before the line of `mid`, distances the latch was given -
    the signal's nearest line, which another lanelet may have a little earlier -, metas), per tick."""
    from trajectory_tracker import TrajectoryTracker
    trk = TrajectoryTracker(controller="pid", traffic=tr)
    _set_ego(mid - 20.0 * fwd, fwd)                    # spawned 20 m before: not a start line
    tr.constrain(_plan(), 8.0, 0.5)
    d, v, dists, metas, seen = start, 0.0, [], [], []
    orig, last = tr.latch.active, [None]

    def active(sid, dist, speed, dt):
        last[0] = dist
        return orig(sid, dist, speed, dt)
    tr.latch.active = active
    for _ in range(int(seconds / 0.05)):
        _set_ego(mid - d * fwd, fwd)
        _, thr, brk, meta = trk.control_pid(np.zeros((6, 2)), np.array(v), np.array([0.0, 30.0]))
        v = max(0.0, v + (-6.0 if brk else 3.0 * thr - 0.3) * 0.05)
        d -= v * 0.05
        dists.append(d)
        seen.append(last[0])
        metas.append(meta)
    return np.array(dists), np.array(seen), metas


def test_approach_creeps_to_the_sign_stops_and_restarts(town01):
    """Route 27529 (2026-12-16): at rest 7.4 m before the line with an all-zero plan."""
    import lanelet2_traffic as l2t
    maps, cmap, index = town01
    sid, line, ego, fwd, lid = _approach(index, cmap, back=12.0)
    _CDP.actors = _Actors([])
    mid = line.mean(axis=0)
    for approach in (False, True):
        tr = l2t.Lanelet2Traffic(maps, geom="actor", speed_limit=False, restart=True, approach=approach)
        tr._ensure_town()
        _as_stop_sign(tr)
        dists, seen, metas = _drive_zero_plan(tr, mid, fwd)
        counts = tr.stats()["counts"]
        if not approach:
            assert dists[-1] == pytest.approx(7.4) and counts["restart_events"] == 0
            continue
        first = next(i for i, m in enumerate(metas) if m.get("approach"))
        assert first >= 19                             # only after standing still for 1 s
        go = next(i for i, m in enumerate(metas) if m.get("restart"))
        assert first < go and counts["approach_events"] == 1 and counts["restart_events"] == 1
        # released standing inside the latch radius, i.e. where RunningStopTest counts the stop
        assert 2.0 < seen[go - 1] <= 3.7
        assert np.ptp(seen[go - 9:go]) < 0.05          # at rest for the 0.5 s hold
        assert dists[-1] < 0.0                         # drove over the line afterwards


def test_approach_needs_a_resting_plan_and_gives_up(town01):
    import lanelet2_traffic as l2t
    maps, cmap, index = town01
    sid, line, ego, fwd, lid = _approach(index, cmap, back=12.0)
    _CDP.actors = _Actors([])
    mid = line.mean(axis=0)
    tr = l2t.Lanelet2Traffic(maps, geom="actor", speed_limit=False, approach=True)
    tr._ensure_town()
    _as_stop_sign(tr)
    zero, target = np.zeros((6, 2)), np.array([0.0, 30.0])
    _set_ego(mid - 20.0 * fwd, fwd)
    tr.constrain(_plan(), 8.0, 0.5)
    _set_ego(mid - 7.4 * fwd, fwd)
    for _ in range(20):
        assert tr.restart_plan(zero, target, 0.5) is None
        tr.constrain(zero, 0.0, 0.5)
    assert tr.restart_plan(_plan(), target, 0.5) is None       # the agent wants to move: its plan
    rp = tr.restart_plan(zero, target, 0.5)
    assert np.allclose(rp[:, 1], 0.5 * np.arange(1, 7), atol=0.1) and tr.assist == "approach"
    for _ in range(602):                                       # blocked for 30 s: give up
        tr.constrain(zero, 0.0, 0.5)
    assert tr.restart_plan(zero, target, 0.5) is None and tr.assist is None


def test_assist_takes_the_branch_of_the_route(town01):
    """Route 27529 (2026-12-16): the target point 3 m ahead said nothing about the turn."""
    import lanelet2_traffic as l2t
    maps, cmap, index = town01
    _CDP.actors = _Actors([])
    # 6 m/s: the plan reaches 15 m into the junction, where the branches have separated
    tr = l2t.Lanelet2Traffic(maps, geom="actor", speed_limit=False, restart=True, restart_v=6.0)
    tr._ensure_town()
    zero, target, checked = np.zeros((6, 2)), np.array([0.0, 3.0]), 0
    for lid in sorted(tr.length):
        nxt = tr._following(lid)
        c = tr._centreline(lid)
        if len(nxt) < 2 or tr.length[lid] < 10.0:
            continue
        fwd = (c[-1] - c[-2]) / np.linalg.norm(c[-1] - c[-2])
        picked = set()
        for n in nxt:
            pts = np.vstack([c, tr._centreline(n)])
            tr.set_route([(carla.Transform(carla.Location(x=float(x), y=float(-y))), None) for x, y in pts])
            _set_ego(c[-1] - 3.0 * fwd, fwd)
            path = tr._route_path(lid, c[-1], tr.length[lid] + 10.0)
            end = tr._centreline(n)[-1]
            assert np.linalg.norm(path - end, axis=1).min() < 0.1, (lid, n)
            tr._restart_from = [c[-1], 0.0]
            rp = tr.restart_plan(zero, target, 0.5)
            picked.add(tuple(np.round(rp[-1], 1)))
            # inside the junction (overlapping lanes) the plan still follows the route: drive it at 2 m/s
            tr.restart_v = 2.0
            pos, yaw = c[-1] - 3.0 * fwd, math.atan2(fwd[1], fwd[0])
            for _ in range(int((3.0 + 0.8 * tr.length[n]) / 1.0)):
                h = np.array([math.cos(yaw), math.sin(yaw)])
                _set_ego(pos, h)
                tr._restart_from = [pos, 0.0]
                x, y = tr.restart_plan(zero, target, 0.5)[0]       # B2D frame: right, forward
                step = y * h + x * np.array([h[1], -h[0]])
                pos, yaw = pos + step, math.atan2(step[1], step[0])
                assert np.linalg.norm(tr.route - pos, axis=1).min() < 1.0, (lid, n)
            assert np.linalg.norm(pos - end) < 0.2 * tr.length[n] + 2.0, (lid, n)
            tr.restart_v = 6.0
        checked += 1
        assert len(picked) == len(nxt), lid            # the plans themselves differ by branch
    assert checked >= 5 and tr.stats()["route_points"] > 0


def test_stop_sign_of_the_oncoming_lane_is_ignored(town01):
    """Route 3905 (acados, 2026-12-16): the ego cut a turn into the oncoming lane, whose stop sign
    then held it for the rest of the route. RunningStopTest ignores signs in that case."""
    import lanelet2_traffic as l2t
    maps, cmap, index = town01
    sid, line, ego, fwd, lid = _approach(index, cmap, back=12.0)
    _CDP.actors = _Actors([])
    own = ego - 6.0 * fwd                              # a stop line across the ego's lane, 6 m behind it
    half = 0.5 * (line[1] - line[0])
    synthetic = np.array([own - half, own + half])
    for heading, held in ((fwd, False), (-fwd, False)):
        tr = l2t.Lanelet2Traffic(maps, geom="lanelet2", speed_limit=False, start_ignore=0.0)
        tr._ensure_town()
        tr._stop_lines = lambda l: [("STOP_SIGN", "x", synthetic)]
        _set_ego(ego, heading)
        _, info = tr.constrain(_plan(), 3.0, 0.5)
        assert info["constrained"] == held, heading
    assert tr.stats()["counts"]["stop_sign_oncoming"] == 1
    # the same line ahead of an ego driving with its lane still applies
    tr = l2t.Lanelet2Traffic(maps, geom="lanelet2", speed_limit=False, start_ignore=0.0)
    tr._ensure_town()
    tr._stop_lines = lambda l: [("STOP_SIGN", "x", synthetic + 12.0 * fwd)]
    _set_ego(ego, fwd)
    _, info = tr.constrain(_plan(), 3.0, 0.5)
    assert info["stop_kind"] == "STOP_SIGN" and tr.stats()["counts"]["stop_sign_oncoming"] == 0
