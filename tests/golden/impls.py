"""Call the four reference-generation implementations on a common case (TODO.md B3).

The implementations differ in their inputs, so each adapter converts the common case
(control frame [X forward, Y left], origin included, spacing dt) into that format and
asks for the same grid: N+1 points over Tf = case['tf'] (default: the plan duration dt * M).
b2d has no Tf parameter and always uses dt * M.

    acados_mpc  uniad_vad_acados_mpc.plan_to_reference(pts, N, Tf, v_now)
    lqr         lqr_tracker.plan_to_reference(pts, N, Tf, v_now)
    b2d         closedloop/team_code/trajectory_tracker.plan_to_reference(
                    waypoints in the B2D frame [x right, y forward] without the origin, N, dt, v_now)
    rollout     src/tools_cosim/rollout_tracking.reference(PlanCurve(pts, dt), t0=0, N, Tf, psi_now=0)

All return (N+1, 4) [X, Y, psi, v]. Nothing in the implementations is modified.
uniad_vad_acados_mpc imports casadi / acados_template at module level; when they are not
installed (CPU-only CI) they are replaced by empty stand-ins, since plan_to_reference
is pure numpy.
"""
from __future__ import annotations

import importlib
import os
import sys
import types

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
IMPLS = ("acados_mpc", "lqr", "b2d", "rollout")


def _add_path(p):
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)


def _ensure_acados_importable():
    try:
        import casadi  # noqa: F401
        import acados_template  # noqa: F401
        return
    except Exception:  # noqa: BLE001
        pass
    sys.modules.setdefault("casadi", types.ModuleType("casadi"))
    at = types.ModuleType("acados_template")
    at.AcadosModel = at.AcadosOcp = at.AcadosOcpSolver = object
    sys.modules.setdefault("acados_template", at)


def _module(name):
    _add_path(os.path.join(REPO, "src"))              # adenv
    _add_path(os.path.join(REPO, "src", "control"))   # uniad_vad_acados_mpc, lqr_tracker
    if name == "acados_mpc":
        _ensure_acados_importable()
        return importlib.import_module("uniad_vad_acados_mpc")
    if name == "lqr":
        return importlib.import_module("lqr_tracker")
    if name == "b2d":
        _add_path(os.path.join(REPO, "closedloop", "team_code"))
        if not os.path.isfile(os.path.join(REPO, "Bench2DriveZoo", "team_code", "pid_controller.py")):
            p = os.path.join(REPO, "closedloop", "tests", "_upstream")
            if p not in sys.path:
                sys.path.append(p)
        return importlib.import_module("trajectory_tracker")
    if name == "rollout":
        _add_path(os.path.join(REPO, "src", "tools_cosim"))
        return importlib.import_module("rollout_tracking")
    raise ValueError(name)


def mpc_to_b2d(pts):
    """Inverse of trajectory_tracker.b2d_to_mpc: [X fwd, Y left] -> [x right, y fwd]."""
    p = np.asarray(pts, dtype=np.float64)
    return np.stack([-p[:, 1], p[:, 0]], axis=1)


def reference(name, case, n=20):
    pts, dt, v_now = case["pts"], case["dt"], case["v_now"]
    tf = case.get("tf", dt * (len(pts) - 1))
    mod = _module(name)
    with np.errstate(all="ignore"):
        if name in ("acados_mpc", "lqr"):
            return np.asarray(mod.plan_to_reference(pts, n, tf, v_now), dtype=np.float64)
        if name == "b2d":
            # no Tf parameter: the grid always spans dt * M (case["tf"] cannot be applied)
            ref, _tf_out = mod.plan_to_reference(mpc_to_b2d(pts[1:]), n, dt, v_now)
            return np.asarray(ref, dtype=np.float64)
        if name == "rollout":
            # rollout_one() passes the current speed x[3] (= v_now at t=0) since B4
            kw = {"v_now": v_now} if "v_now" in mod.reference.__code__.co_varnames else {}
            return np.asarray(mod.reference(mod.PlanCurve(pts, dt), 0.0, n, tf, 0.0, **kw), dtype=np.float64)
    raise ValueError(name)
