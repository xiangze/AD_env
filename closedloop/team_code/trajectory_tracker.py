"""
trajectory_tracker.py — drop-in replacement for Bench2DriveZoo's PIDController
==============================================================================

The UniAD / VAD / Hydra-NeXt team_code agents all turn the planner output into CARLA
controls through the same call:

    steer, throttle, brake, metadata = self.pidcontroller.control_pid(waypoints, speed, target)

    waypoints : (M, 2) future ego positions at 0.5 s steps, ego frame [x: right, y: forward] [m]
    speed     : current speed [m/s]
    target    : (2,) next route target point (same frame)

`TrajectoryTracker` implements the same method, so swapping `agent.pidcontroller` is the only
change needed in an agent. The lateral control comes from one of these trackers:

    pid     : the original Bench2DriveZoo PIDController (baseline; identical behaviour)
    lqr     : time-varying LQR on the kinematic bicycle (AD_env lqr_tracker.py, numpy/scipy only)
    simple  : pure pursuit + P (e2e_mpc_bridge SimpleMpcController, no acados needed)
    acados  : constrained NMPC (e2e_mpc_bridge AcadosMpcController; image built with WITH_ACADOS=1)

Longitudinal control (B2D_LONGITUDINAL):
    pid     : keep the original PID throttle/brake (default; it holds the calibrated stop logic)
    model   : turn the tracker acceleration a into a target speed, then into throttle/brake (experimental)

Vehicle model defaults are the calibrated values for the B2D ego vehicle (vehicle.lincoln.mkz_2020)
that Hydra-NeXt's forecast_ego_vehicle uses (carla_garage model):
    wheel_angle = 0.36848336 * steer,  effective wheelbase = 1.4178275 + (-0.090769015) = 1.327 m
Below B2D_MIN_TRACK_SPEED (default 1.0 m/s), or when the plan is shorter than 1 m, lateral control
falls back to PID (at v≈0 the bicycle model has no lateral controllability and the LQR/DARE is
ill-posed). When the acados solve fails, the same tick is solved with the LQR instead
(tracker_mode "lqr_fallback"); any other solver exception falls back to PID, and the reason is
recorded in metadata.

Route-target gate (C3a, B2D_TRACK_TARGET_GATE=1, default 0 = off): Bench2Drive's PID does not
always steer at the plan. It aims at the route target point instead when that point needs a smaller
steering angle than the plan, or when the plan's end direction disagrees with it by more than
angle_thresh and it is close (pid_controller.py, use_target_to_aim). The trackers follow the plan
only, so a plan that has left the route is tracked faithfully. With the gate on, the ticks on which
the PID would aim at the target are steered by the PID (tracker_mode "pid_target").

Statistics (C3): every tracker counts its ticks by mode and times each primary solve
(time.perf_counter around the solver call, in ms). stats() returns them; the agent writes them
per route to <save>/tracker_stats.json and summarize_closedloop.py aggregates solve_ms p50/p99 and
the fallback rates, so an acados run that mostly ran on its fallback is visible as such.

Traffic constraints (C4, B2D_TRAFFIC=lanelet2, default off): before control, the plan is re-timed
by lanelet2_traffic.Lanelet2Traffic (stop before the first active stop line / red light on the
path, Lanelet2 speed limit). Steering is still computed from the original plan (re-timing shortens
the plan and the PID steers at its first points); throttle and brake come from a second PID
(`pid_long`) that sees the constrained plan, for every controller and both longitudinal modes.
stats()["traffic"] carries the provider's counters. With B2D_TRAFFIC_RESTART=1 an all-at-rest
plan right after a stop sign is replaced, before steering and speed, by the provider's lane-following
restart plan (meta["restart"]; see lanelet2_traffic.py). B2D_TRAFFIC_APPROACH=1 does the same when
the ego has come to rest too far before a stop sign (meta["approach"]).

Settings come from environment variables (see make_tracker_from_env), so the same agent file
evaluates every controller.
"""
from __future__ import annotations

import os
import sys
import time
from typing import Optional, Tuple

import numpy as np

# Original PID: in the leaderboard, team_code/ is on sys.path (Bench2DriveZoo / Hydra-NeXt both ship it)
from pid_controller import PID, PIDController

_AD_CONTROL_ROOT = os.environ.get("AD_CONTROL_ROOT", "/workspace/ad_control")
# In the repository (host tests) lqr_tracker.py is in src/control and adenv in src/adenv;
# in the b2dzoo container both are under AD_CONTROL_ROOT (missing directories are skipped).
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for _p in (_AD_CONTROL_ROOT, os.path.join(_AD_CONTROL_ROOT, "e2e_mpc_bridge", "mpc"),
           os.path.join(_REPO, "src", "control"), os.path.join(_REPO, "src")):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.append(_p)

from adenv.control import plan_reference  # noqa: E402  (AD_CONTROL_ROOT/adenv or src/adenv)

CONTROLLERS = ("pid", "lqr", "simple", "acados")
LONGITUDINAL = ("pid", "model")

# One acados solver per process (code generation and compilation take tens of seconds;
# the leaderboard calls setup() for every route).
_SOLVER_CACHE: dict = {}


def b2d_to_mpc(points_xy: np.ndarray) -> np.ndarray:
    """B2D ego frame [x right, y forward] -> MPC frame [X forward, Y left]."""
    p = np.asarray(points_xy, dtype=np.float64).reshape(-1, 2)
    return np.stack([p[:, 1], -p[:, 0]], axis=1)


def plan_to_reference(waypoints_xy: np.ndarray, n: int, wp_dt: float, v_now: float) -> Tuple[np.ndarray, float]:
    """Plan waypoints (B2D frame) -> reference (n+1, 4) [X, Y, psi, v] on a uniform time grid.

    Adds the current position (0, 0) at t=0, so M waypoints cover Tf = M * wp_dt (the horizon).
    The reference itself is adenv.control.plan_reference (shared by all trackers; behaviour in
    docs/reference_diff.md). Non-finite waypoints raise ValueError (the caller falls back to PID).
    """
    wp = b2d_to_mpc(waypoints_xy)
    pts = np.vstack([np.zeros((1, 2)), wp])
    tf = wp_dt * (len(pts) - 1)
    return plan_reference(pts, wp_dt, n, tf, v_now), tf


class TrajectoryTracker:
    """PIDController-compatible tracker (control_pid has the same signature and return values)."""

    def __init__(self, controller: str = "pid", longitudinal: str = "pid",
                 wp_dt: float = 0.5, horizon_n: int = 20,
                 wheelbase: float = 1.327, steer_gain: float = 0.36848336,
                 accel_bounds: Tuple[float, float] = (-6.0, 3.0),
                 min_track_speed: float = 1.0, min_plan_length: float = 1.0,
                 steer_rate_max: float = 1.0, model_lookahead_s: float = 0.5,
                 brake_accel: float = -1.0, max_throttle: float = 0.75,
                 control_dt: float = 0.05, traffic=None, target_gate: bool = False,
                 lqr_q=None, lqr_r=None, mpc_w=None):
        if controller not in CONTROLLERS:
            raise ValueError(f"B2D_CONTROLLER must be one of {CONTROLLERS}: {controller}")
        if longitudinal not in LONGITUDINAL:
            raise ValueError(f"B2D_LONGITUDINAL must be one of {LONGITUDINAL}: {longitudinal}")
        self.controller = controller
        self.longitudinal = longitudinal
        self.wp_dt = wp_dt
        self.N = horizon_n
        self.L = wheelbase
        self.steer_gain = steer_gain
        self.a_lo, self.a_hi = accel_bounds
        self.min_track_speed = min_track_speed
        self.min_plan_length = min_plan_length
        self.steer_rate_max = steer_rate_max          # [1/s] in normalized CARLA steer units
        self.model_lookahead_s = model_lookahead_s
        self.brake_accel = brake_accel
        self.max_throttle = max_throttle
        self.control_dt = control_dt                  # leaderboard runs at 20 Hz
        self.target_gate = target_gate                # C3a: steer with the PID when it aims at the route target
        # C3a tuning (None = the solvers' defaults): LQR Q diag [X, Y, psi, v], R diag [a, delta];
        # acados stage weights diag [X, Y, psi, v, a, delta]
        self.lqr_q = None if lqr_q is None else [float(x) for x in lqr_q]
        self.lqr_r = None if lqr_r is None else [float(x) for x in lqr_r]
        self.mpc_w = None if mpc_w is None else [float(x) for x in mpc_w]

        self.pid = PIDController()                    # baseline + fallback + default longitudinal
        self.traffic = traffic                        # Lanelet2Traffic or None (C4)
        self.pid_long = PIDController() if traffic is not None else None
        self.traffic_errors = 0
        self._speed_pid = PID(K_P=5.0, K_I=0.5, K_D=1.0, n=40)   # for longitudinal=model only
        self._prev_steer = 0.0
        self._backend = self._make_backend()
        self._lqr_fallback = None                     # built on the first acados failure
        self.counts = {"ticks": 0, "lowspeed": 0, "solved": 0, "fallback_lqr": 0, "fallback_pid": 0}
        if target_gate:
            self.counts["target_gate"] = 0            # only with the gate on: stats stay as before otherwise
        self.solve_ms = []                            # primary solver wall time per tracked tick

    def stats(self) -> dict:
        """Counts by mode and the primary solver's wall time (ms). Raw times included for exact
        percentiles over several routes."""
        t = np.asarray(self.solve_ms, dtype=np.float64)
        tracked = self.counts["ticks"] - self.counts["lowspeed"]
        pct = (lambda q: float(np.percentile(t, q))) if t.size else (lambda q: None)
        out = {
            "controller": self.controller,
            "counts": dict(self.counts),
            "fallback_rate": (self.counts["fallback_lqr"] + self.counts["fallback_pid"]) / tracked if tracked else None,
            "solve_ms_p50": pct(50), "solve_ms_p99": pct(99),
            "solve_ms_max": float(t.max()) if t.size else None,
            "solve_ms": [round(x, 4) for x in self.solve_ms],
        }
        if self.traffic is not None:
            out["traffic"] = dict(self.traffic.stats(), tracker_errors=self.traffic_errors)
        return out

    # ------------------------------------------------------------------ backends
    def _make_lqr(self):
        from lqr_tracker import LQRTracker
        # dt is reset per call from the plan length (see _solve_lqr)
        return LQRTracker(L=self.L, Tf=self.wp_dt * 6, N=self.N,
                          Q=None if self.lqr_q is None else np.diag(self.lqr_q),
                          R=None if self.lqr_r is None else np.diag(self.lqr_r),
                          a_bounds=(self.a_lo, self.a_hi),
                          delta_bounds=(-self.steer_gain, self.steer_gain))

    def _make_backend(self):
        if self.controller == "pid":
            return None
        if self.controller == "lqr":
            return self._make_lqr()
        if self.controller == "simple":
            from acados_mpc import SimpleMpcController
            return SimpleMpcController(wheelbase=self.L, dt=0.1, steer_max=self.steer_gain,
                                       plan_timeout_s=1e9)
        # acados
        key = ("acados", self.L, self.N, self.steer_gain, self.a_lo, self.a_hi)
        if key not in _SOLVER_CACHE:
            from acados_mpc import AcadosMpcController
            _SOLVER_CACHE[key] = AcadosMpcController(
                wheelbase=self.L, horizon_n=self.N, dt=0.1, steer_max=self.steer_gain,
                accel_bounds=(self.a_lo, self.a_hi), steer_rate_max=10.0, plan_timeout_s=1e9)
        # the cached solver is shared: always set this tracker's weights (defaults when None)
        _SOLVER_CACHE[key].set_weights(self.mpc_w if self.mpc_w is not None else MPC_W_DEFAULT)
        return _SOLVER_CACHE[key]

    def _solve_lqr(self, lqr, ref: np.ndarray, tf: float, v: float) -> Tuple[float, float, dict]:
        lqr.dt = tf / self.N                          # match the reference grid (M waypoints -> tf)
        x0 = np.array([0.0, 0.0, 0.0, v])
        u0, status = lqr.solve_first(x0, ref)
        return float(u0[0]), float(u0[1]), {"status": int(status)}

    def _solve(self, ref: np.ndarray, tf: float, v: float) -> Tuple[float, float, dict]:
        """Returns (accel [m/s^2], front-wheel angle delta [rad, +left], info)."""
        if self.controller == "lqr":
            return self._solve_lqr(self._backend, ref, tf, v)

        from contract import PlanningTarget, VehicleState
        t = np.linspace(0.0, tf, len(ref))
        traj = np.column_stack([t, ref[:, 0], ref[:, 1], ref[:, 2], ref[:, 3], np.zeros(len(ref))])
        stamp = time.monotonic_ns()
        self._backend.update_plan(PlanningTarget(stamp_ns=stamp, plan_id=0, dt_s=float(t[1] - t[0]),
                                                 trajectory=traj))
        state = VehicleState(stamp_ns=stamp, x=0.0, y=0.0, theta=0.0, v=v,
                             steer_angle=-self._prev_steer * self.steer_gain)
        cmd, st = self._backend.step(state)
        if not st.solve_ok:
            raise RuntimeError(f"{self.controller} fallback={st.fallback.value}")
        return float(cmd.accel), float(cmd.steer_angle), {"status": 0, "solve_ms": float(st.solve_time_ms)}

    # ------------------------------------------------------------------ main API
    def _traffic_longitudinal(self, waypoints, speed, target, meta):
        """(throttle, brake) from pid_long on the constrained plan, or None when traffic is off."""
        if self.traffic is None:
            return None
        wp = np.asarray(waypoints, dtype=np.float64).reshape(-1, 2)
        try:
            wp_c, tinfo = self.traffic.constrain(wp, float(np.asarray(speed, dtype=np.float64)), self.wp_dt)
        except Exception as e:  # noqa: BLE001  — the map side failed: drive unconstrained, count it
            self.traffic_errors += 1
            meta["traffic_error"] = f"{type(e).__name__}: {e}"[:200]
            wp_c, tinfo = wp, {"constrained": False}
        with np.errstate(divide="ignore", invalid="ignore"):   # a full stop makes desired_speed 0
            _, thr, brk, _ = self.pid_long.control_pid(wp_c, speed, target)
        meta["traffic"] = {k: tinfo.get(k) for k in ("constrained", "s_stop", "stop_kind", "v_max", "lanelet")}
        return float(thr), bool(brk)

    def _restart(self, waypoints, target):
        """Lanelet2Traffic.restart_plan (B2D_TRAFFIC_RESTART=1 / B2D_TRAFFIC_APPROACH=1) or None."""
        if self.traffic is None or not (getattr(self.traffic, "restart", False)
                                        or getattr(self.traffic, "approach", False)):
            return None
        try:
            return self.traffic.restart_plan(waypoints, target, self.wp_dt)
        except Exception as e:  # noqa: BLE001  — keep the agent's plan, count it
            self.traffic_errors += 1
            self._restart_error = f"{type(e).__name__}: {e}"[:200]
            return None

    def control_pid(self, waypoints, speed, target):
        self._restart_error = None
        rp = self._restart(waypoints, target)
        if rp is not None:                            # the agent's plan stayed at rest after a stop sign
            waypoints = np.asarray(rp, dtype=np.asarray(waypoints).dtype)
        steer_pid, thr_pid, brk_pid, meta = self.pid.control_pid(waypoints, speed, target)
        if rp is not None:
            meta[self.traffic.assist] = True          # "restart" or "approach"
        if self._restart_error:
            meta["traffic_error"] = self._restart_error
        meta["controller"] = self.controller
        meta["longitudinal"] = self.longitudinal
        tl = self._traffic_longitudinal(waypoints, speed, target, meta)
        if tl is not None:
            thr_pid, brk_pid = tl                     # the constrained plan drives the speed
        if self.controller == "pid":
            return steer_pid, thr_pid, brk_pid, meta

        v = float(np.asarray(speed, dtype=np.float64))
        wp = np.asarray(waypoints, dtype=np.float64).reshape(-1, 2)
        plan_len = float(np.linalg.norm(wp[-1]))
        meta["steer_pid"] = float(steer_pid)

        self.counts["ticks"] += 1
        if v < self.min_track_speed or plan_len < self.min_plan_length:
            self.counts["lowspeed"] += 1
            meta["tracker_mode"] = "pid_lowspeed"
            self._prev_steer = float(steer_pid)
            return steer_pid, thr_pid, brk_pid, meta
        if self.target_gate and pid_aims_at_target(meta):
            self.counts["target_gate"] += 1
            meta["tracker_mode"] = "pid_target"
            self._prev_steer = float(steer_pid)
            return steer_pid, thr_pid, brk_pid, meta

        mode = self.controller
        try:
            ref, tf = plan_to_reference(wp, self.N, self.wp_dt, v)
        except Exception as e:  # noqa: BLE001  — a reference we cannot build: baseline PID
            return self._pid_fallback(meta, e, steer_pid, thr_pid, brk_pid)
        t0 = time.perf_counter()
        try:
            accel, delta, info = self._solve(ref, tf, v)
            self.solve_ms.append((time.perf_counter() - t0) * 1e3)
            self.counts["solved"] += 1
        except Exception as e:  # noqa: BLE001
            self.solve_ms.append((time.perf_counter() - t0) * 1e3)
            if self.controller != "acados":
                return self._pid_fallback(meta, e, steer_pid, thr_pid, brk_pid)
            # acados failed on this tick: solve the same reference with the LQR instead
            meta["tracker_error"] = f"{type(e).__name__}: {e}"[:200]
            try:
                if self._lqr_fallback is None:
                    self._lqr_fallback = self._make_lqr()
                accel, delta, info = self._solve_lqr(self._lqr_fallback, ref, tf, v)
            except Exception as e2:  # noqa: BLE001
                return self._pid_fallback(meta, e2, steer_pid, thr_pid, brk_pid)
            self.counts["fallback_lqr"] += 1
            mode = "lqr_fallback"

        # front-wheel angle (+left) -> CARLA steer (+right, normalized)
        steer = float(np.clip(-delta / self.steer_gain, -1.0, 1.0))
        if self.steer_rate_max > 0:
            # control_pid is called once per simulation tick (synchronous mode), so use the
            # simulation step, not wall-clock time (inference can take longer than one tick)
            ds = self.steer_rate_max * self.control_dt
            steer = float(np.clip(steer, self._prev_steer - ds, self._prev_steer + ds))
        self._prev_steer = steer

        if self.longitudinal == "pid" or tl is not None:
            throttle, brake = thr_pid, brk_pid
        else:
            v_des = max(0.0, v + accel * self.model_lookahead_s)
            dv = float(np.clip(v_des - v, 0.0, 0.25))
            throttle = float(np.clip(self._speed_pid.step(dv), 0.0, self.max_throttle))
            brake = bool(brk_pid) or accel < self.brake_accel or v_des < 0.4
            throttle = 0.0 if brake else throttle

        meta.update({
            "tracker_mode": mode,
            "steer_tracker": steer,
            "accel_cmd": accel,
            "delta_cmd": delta,
            "ref_v_end": float(ref[-1, 3]),
            **{f"tracker_{k}": v_ for k, v_ in info.items()},
        })
        return steer, throttle, brake, meta


    def _pid_fallback(self, meta, err, steer_pid, thr_pid, brk_pid):
        self.counts["fallback_pid"] += 1
        meta["tracker_mode"] = "pid_fallback"
        meta["tracker_error"] = f"{type(err).__name__}: {err}"[:200]
        self._prev_steer = float(steer_pid)
        return steer_pid, thr_pid, brk_pid, meta


MPC_W_DEFAULT = (10.0, 10.0, 5.0, 2.0, 0.1, 0.5)   # = e2e_mpc_bridge AcadosMpcController's cost.W


def _floats(text: Optional[str]):
    """'1,2,3' -> [1.0, 2.0, 3.0]; empty / None -> None."""
    return [float(x) for x in text.split(",")] if text else None


def pid_aims_at_target(meta: dict) -> bool:
    """True when Bench2Drive's PID steered at the route target point on this tick (its
    use_target_to_aim branch: angle_final is angle_target, and that differs from the plan's angle)."""
    try:
        return (abs(meta["angle_final"] - meta["angle_target"]) < 1e-12
                and abs(meta["angle_target"] - meta["angle"]) > 1e-12)
    except (KeyError, TypeError):
        return False


def make_tracker_from_env() -> TrajectoryTracker:
    """Build a tracker from B2D_* environment variables (set by run_closedloop.sh / compose)."""
    env = os.environ.get
    traffic = None
    if env("B2D_TRAFFIC", "off") not in ("", "off", "0"):
        from lanelet2_traffic import make_traffic_from_env   # needs carla + lanelet2
        traffic = make_traffic_from_env()
    return TrajectoryTracker(
        traffic=traffic,
        controller=env("B2D_CONTROLLER", "pid"),
        longitudinal=env("B2D_LONGITUDINAL", "pid"),
        wheelbase=float(env("B2D_WHEELBASE", "1.327")),
        steer_gain=float(env("B2D_STEER_GAIN", "0.36848336")),
        min_track_speed=float(env("B2D_MIN_TRACK_SPEED", "1.0")),
        steer_rate_max=float(env("B2D_STEER_RATE_MAX", "1.0")),
        horizon_n=int(env("B2D_HORIZON_N", "20")),
        target_gate=env("B2D_TRACK_TARGET_GATE", "0") == "1",
        lqr_q=_floats(env("B2D_LQR_Q")), lqr_r=_floats(env("B2D_LQR_R")),
        mpc_w=_floats(env("B2D_MPC_W")),
    )
