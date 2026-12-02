"""
UniAD / VAD の予測軌道 → acados 追従 NMPC への橋渡し(最小骨組み)

E2E プランナ(UniAD/VAD)が出す将来 ego 軌道(waypoints)を「参照」とし、
運動学自転車モデルの追従 NMPC を acados で解いて制御量 [a, delta] を得る。

前提:
  pip install acados_template casadi numpy  (+ acados 本体をビルドし
  ACADOS_SOURCE_DIR / LD_LIBRARY_PATH を通しておくこと)
"""
import numpy as np
import casadi as ca
from acados_template import AcadosModel, AcadosOcp, AcadosOcpSolver

import os as _os
import sys as _sys

# adenv は、リポジトリでは src/adenv(このファイルの親の親の下)、acados コンテナでは
# /workspace/mpc/adenv(このファイルと同じディレクトリの下)にある
for _d in (_os.path.dirname(_os.path.abspath(__file__)),
           _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))):
    if _os.path.isdir(_os.path.join(_d, "adenv")) and _d not in _sys.path:
        _sys.path.insert(0, _d)

from adenv.control import plan_reference  # noqa: E402


# ── 1. 車両モデル(運動学自転車モデル) ─────────────────────────────
def kinematic_bicycle_model(L: float = 2.9) -> AcadosModel:
    m = AcadosModel()
    m.name = "kin_bicycle"

    X   = ca.SX.sym("X")      # 位置 x [m]
    Y   = ca.SX.sym("Y")      # 位置 y [m]
    psi = ca.SX.sym("psi")    # 向き [rad]
    v   = ca.SX.sym("v")      # 速度 [m/s]
    a     = ca.SX.sym("a")    # 加速度 [m/s^2]   (制御)
    delta = ca.SX.sym("delta")# 操舵角 [rad]     (制御)

    x = ca.vertcat(X, Y, psi, v)
    u = ca.vertcat(a, delta)
    xdot = ca.SX.sym("xdot", 4)

    f_expl = ca.vertcat(
        v * ca.cos(psi),
        v * ca.sin(psi),
        v / L * ca.tan(delta),
        a,
    )
    m.x = x
    m.u = u
    m.xdot = xdot
    m.f_expl_expr = f_expl
    m.f_impl_expr = xdot - f_expl
    return m


# ── 2. OCP と solver の生成(C コード生成 + コンパイルはここで走る) ──
def build_solver(N: int = 20, Tf: float = 3.0) -> AcadosOcpSolver:
    ocp = AcadosOcp()
    ocp.model = kinematic_bicycle_model()

    nx, nu = 4, 2
    ny, ny_e = nx + nu, nx

    ocp.solver_options.N_horizon = N          # 旧 API では ocp.dims.N = N
    ocp.solver_options.tf = Tf

    # 非線形最小二乗コスト: y = [X, Y, psi, v, a, delta]
    ocp.cost.cost_type = "NONLINEAR_LS"
    ocp.cost.cost_type_e = "NONLINEAR_LS"
    ocp.model.cost_y_expr = ca.vertcat(ocp.model.x, ocp.model.u)
    ocp.model.cost_y_expr_e = ocp.model.x

    ocp.cost.W   = np.diag([10.0, 10.0, 1.0, 1.0, 0.1, 0.1])
    ocp.cost.W_e = np.diag([10.0, 10.0, 1.0, 1.0])
    ocp.cost.yref   = np.zeros(ny)
    ocp.cost.yref_e = np.zeros(ny_e)

    # 制御拘束: 加速度と操舵角
    ocp.constraints.idxbu = np.array([0, 1])
    ocp.constraints.lbu = np.array([-4.0, -0.6])   # [a_min, delta_min]
    ocp.constraints.ubu = np.array([ 2.0,  0.6])   # [a_max, delta_max]
    ocp.constraints.x0 = np.zeros(nx)

    ocp.solver_options.qp_solver = "PARTIAL_CONDENSING_HPIPM"
    ocp.solver_options.nlp_solver_type = "SQP_RTI"   # 実時間反復
    ocp.solver_options.integrator_type = "ERK"
    ocp.solver_options.hessian_approx = "GAUSS_NEWTON"

    return AcadosOcpSolver(ocp, json_file="kin_bicycle_ocp.json")


# ── 3. プランナ出力(waypoints)→ 参照状態列への変換 ────────────────
def plan_to_reference(waypoints_xy: np.ndarray, N: int, Tf: float,
                      v_current: float, dt_wp: float = 0.5) -> np.ndarray:
    """
    waypoints_xy: (M+1, 2) 現在 ego 座標系 [X 前, Y 左] の計画点 [m]。先頭は現在位置 (0, 0)、間隔 dt_wp [s]
                  (UniAD / VAD / Bench2Drive は 0.5 s)
    返り値: (N+1, 4) の参照状態 [X, Y, psi, v]。0〜Tf(予測ホライズン)を N 等分した時刻の値。
    実装は adenv.control.plan_reference(全追従器で共通。挙動は docs/reference_diff.md の「決定」)。
    """
    return plan_reference(waypoints_xy, dt_wp, N, Tf, v_current)


# ── 4. 1 制御周期の実行 ────────────────────────────────────────────
def step(solver: AcadosOcpSolver, x0: np.ndarray, ref: np.ndarray,
         N: int):
    """x0: 現在状態 [X,Y,psi,v]、ref: (N+1,4) 参照。返り: (u0=[a,delta], status)"""
    solver.set(0, "lbx", x0)
    solver.set(0, "ubx", x0)

    for k in range(N):
        yref = np.concatenate([ref[k], np.zeros(2)])
        solver.set(k, "yref", yref)
    solver.set(N, "yref", ref[N])

    status = solver.solve()
    u0 = solver.get(0, "u")   # [a, delta]
    return u0, status


# ── 5. 使い方の一例(擬似ループ) ───────────────────────────────────
if __name__ == "__main__":
    N, Tf = 20, 3.0
    solver = build_solver(N, Tf)
    waypoints_xy = np.array([[2, 0.0], [4, 0.1], [6, 0.3],
                             [8, 0.6], [10, 1.0], [12, 1.5]], dtype=float)
    x0 = np.array([0.0, 0.0, 0.0, 8.0])
    ref = plan_to_reference(waypoints_xy, N, Tf, v_current=x0[3])
    u0, status = step(solver, x0, ref, N)
    print(f"status={status}  a={u0[0]:.3f} m/s^2  delta={u0[1]:.4f} rad")
