#!/usr/bin/env python3
"""
c4_plot_stop_flow.py — route 27529: up to the stop sign, stop, release, over the line (C4 figure)
================================================================================================

Two rows of bird's-eye views on the Lanelet2 map, travel direction up:
1. a simulation of the approach assist (B2D_TRAFFIC_APPROACH=1): the real Lanelet2Traffic and
   TrajectoryTracker drive a kinematic bicycle from the recorded pose where uniad_tiny came to rest
   (run --rest-run), with an agent plan that stays all-zero. No CARLA, no other road users.
2. a recorded closed-loop run (--run): pose every tick (metric_info.json), plan and stop state every
   10 ticks (meta/). Its tracker_stats.json says whether the assist was used.

    simulate (b2dzoo image; carla + lanelet2):  python scripts/c4_plot_stop_flow.py --simulate sim.json
    draw (host, matplotlib):                    python3 scripts/c4_plot_stop_flow.py --sim sim.json
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
DT, NEAR = 0.05, 3.9
ROUTE, TOWN, SIGN = "27529", "Town04", "2042"
LINE_SHIFT = 0.45                                    # stats()["geom_offsets_m"]: trigger centre vs map line


def route_dir(ev, run):
    return sorted(glob.glob(os.path.join(ev, run, "save", "RouteScenario_%s_*" % ROUTE)))[-1]


def load_poses(d):
    """(n, 3): x, y (= -CARLA y), yaw [rad] per tick."""
    mi = json.load(open(os.path.join(d, "metric_info.json")))
    return np.array([(mi[str(i)]["location"][0], -mi[str(i)]["location"][1],
                      -math.radians(mi[str(i)]["rotation"][2])) for i in range(len(mi))])


def stop_line(maps):
    """Stop line moved to the trigger centre (as the controller does), its forward direction."""
    idx = json.load(open(os.path.join(maps, TOWN + ".json")))
    line = np.array([s["stop_line"] for s in idx["signals"] if s["signal_id"] == SIGN][0])
    d = line[1] - line[0]
    fwd = np.array([-d[1], d[0]]) / np.linalg.norm(d)
    return line + LINE_SHIFT * fwd, fwd


def simulate(a):
    for p in ("src", "closedloop/team_code"):
        sys.path.insert(0, os.path.join(REPO, p))
    import carla
    from lanelet2_traffic import Lanelet2Traffic
    from trajectory_tracker import TrajectoryTracker
    xodr = sorted(glob.glob(os.path.join(a.carla, "CarlaUE4/Content/Carla/Maps/**/%s.xodr" % TOWN), recursive=True))[0]
    cmap = carla.Map(TOWN, open(xodr).read())
    line, fwd = stop_line(a.maps)
    c = line.mean(axis=0)
    loc = carla.Location(x=float(c[0]), y=float(-c[1]), z=0.0)
    sign = types.SimpleNamespace(trigger_volume=types.SimpleNamespace(location=loc),
                                 get_transform=lambda: types.SimpleNamespace(transform=lambda q: q))

    class Actors(list):
        def filter(self, pat):
            return [sign] if pat == "traffic.stop" else []

    class CDP:
        tf = None
        get_map = staticmethod(lambda: cmap)
        get_world = staticmethod(lambda: types.SimpleNamespace(get_actors=lambda: Actors()))
        get_hero_actor = staticmethod(lambda: types.SimpleNamespace(get_transform=lambda: CDP.tf))
    for m in ("srunner", "srunner.scenariomanager", "srunner.scenariomanager.carla_data_provider"):
        sys.modules[m] = types.ModuleType(m)
    sys.modules["srunner.scenariomanager.carla_data_provider"].CarlaDataProvider = CDP

    def pose(x, y, yaw):
        CDP.tf = carla.Transform(carla.Location(x=float(x), y=float(-y), z=0.0),
                                 carla.Rotation(yaw=float(-math.degrees(yaw))))
    d = route_dir(a.eval, a.rest_run)
    P = load_poses(d)
    x, y, yaw = P[300]
    tr = Lanelet2Traffic(a.maps, restart=True, approach=True)
    # the dense route as the leaderboard builds it (route_manipulation.interpolate_trajectory)
    from agents.navigation.global_route_planner import GlobalRoutePlanner
    sys.path.insert(0, HERE)
    from c3a_plot_divergence import route_info
    key = route_info(os.path.join(a.eval, "routes", "stopline10.xml"), ROUTE)[1]
    key = [carla.Location(x=float(q[0]), y=float(-q[1]), z=0.0) for q in key]
    grp = GlobalRoutePlanner(cmap, 1.0)
    dense = [(w.transform, o) for p, q in zip(key[:-1], key[1:]) for w, o in grp.trace_route(p, q)]
    tr.set_route(dense)
    # the agent's target point: route points where the road option changes (downsample_route), the
    # next one once the ego is within 4 m (Bench2DriveZoo RoutePlanner(4.0, 50.0))
    goals = [np.array([w.location.x, -w.location.y]) for k, (w, o) in enumerate(dense)
             if k == len(dense) - 1 or (k and o != dense[k - 1][1])]
    trk = TrajectoryTracker(controller="pid", traffic=tr)
    pose(*P[0])                                      # spawn point: nothing near the start
    tr.constrain(np.zeros((6, 2)), 0.0, 0.5)
    v, rec = 0.0, []
    for _ in range(int(a.seconds / DT)):
        pose(x, y, yaw)
        while len(goals) > 1 and np.linalg.norm(goals[0] - [x, y]) < 4.0:
            goals.pop(0)
        g = goals[0] - [x, y]
        tgt = np.array([math.sin(yaw) * g[0] - math.cos(yaw) * g[1], math.cos(yaw) * g[0] + math.sin(yaw) * g[1]])
        steer, thr, brk, m = trk.control_pid(np.zeros((6, 2)), np.array(v), tgt)
        kind = "approach" if m.get("approach") else "restart" if m.get("restart") else None
        rec.append({"x": float(x), "y": float(y), "yaw": float(yaw), "v": float(v), "assist": kind,
                    "goal": goals[0].tolist(), "released": bool(tr.latch.cleared()),
                    "plan": [list(map(float, m["wp_%d" % k])) for k in (1, 2, 3, 4)] if kind else []})
        v = max(0.0, v + (-6.0 if brk else 3.0 * float(thr) - 0.3) * DT)
        yaw -= v * math.tan(float(steer) * trk.steer_gain) / trk.L * DT
        x, y = x + v * math.cos(yaw) * DT, y + v * math.sin(yaw) * DT
    json.dump({"rec": rec, "route": tr.route.tolist(), "stats": tr.stats()}, open(a.simulate, "w"))
    print(json.dumps(tr.stats()["counts"]), tr.geom_offsets)


def recorded(a):
    d = route_dir(a.eval, a.run)
    P, rec, released, seen = load_poses(d), [], False, False
    for f in sorted(glob.glob(os.path.join(d, "meta", "*.json"))):
        m, i = json.load(open(f)), 10 * int(os.path.basename(f)[:4])
        if i >= len(P):
            break
        rec.append({"x": P[i, 0], "y": P[i, 1], "yaw": P[i, 2], "v": m["speed"], "t": i * DT,
                    "assist": "approach" if m.get("approach") else "restart" if m.get("restart") else None,
                    "s": (m.get("traffic") or {}).get("s_stop"), "plan": m["plan"][:4]})
    return P, rec, json.load(open(os.path.join(d, "tracker_stats.json")))["traffic"]["counts"]


def draw(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Polygon, Rectangle
    sys.path.insert(0, HERE)
    from c3a_plot_divergence import load_lanes
    for fam in ("Noto Sans CJK JP", "Noto Sans CJK TC", "IPAexGothic"):
        if any(fam in f.name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = fam
            break
    INK, MUTED, LANE, OWN, AST = "#1f1f1f", "#6b6b6b", "#c4c4c4", "#257de0", "#f47230"
    line, fwd = stop_line(a.maps)
    c, right = line.mean(axis=0), np.array([fwd[1], -fwd[0]])

    def uv(p):                                       # map -> (right, ahead) of the stop line
        q = np.asarray(p, dtype=float).reshape(-1, 2) - c
        return np.column_stack([q @ right, q @ fwd])
    lanes = [(t, uv(p)) for t, p in load_lanes(os.path.join(a.maps, TOWN + ".osm"),
                                               (c[0] - 40, c[0] + 40, c[1] - 40, c[1] + 40))]
    lu = uv(line)
    sim = json.load(open(a.sim))
    route = uv(sim["route"])
    S = sim["rec"]
    for i, r in enumerate(S):
        r["t"] = i * DT
        r["d"] = -uv([r["x"], r["y"]])[0, 1]
    rel = next(i for i, r in enumerate(S) if r["released"])
    first = next(i for i, r in enumerate(S) if r["assist"] == "approach")
    mid = next(i for i, r in enumerate(S) if i > first and r["d"] < 5.6)
    over = next(i for i, r in enumerate(S) if r["d"] < -2.5)
    go = next(i for i in range(rel, len(S)) if S[i]["assist"] == "restart")
    sim_p = [S[mid], S[rel - 1], S[go], S[over]]
    P, R, counts = recorded(a)
    for r in R:
        r["d"] = -uv([r["x"], r["y"]])[0, 1]
    last = max(i for i, r in enumerate(R) if r["s"] is not None)
    stop = max(i for i in range(last + 1) if abs(R[i]["v"]) < 0.1)
    near = min(range(stop), key=lambda i: abs(R[i]["d"] - 6.5))
    over = next(i for i, r in enumerate(R) if r["d"] < -2.5)
    run_p = [R[near], R[stop], R[last + 1], R[over]]
    sim_trail = uv([[r["x"], r["y"]] for r in S])
    run_trail = uv(P[:, :2])
    used = counts.get("approach", 0) + counts.get("restart", 0)
    print("sim", [(round(r["t"], 2), round(r["d"], 2), round(r["v"], 2), r["assist"]) for r in sim_p], sim["stats"]["counts"])
    print("run", [(round(r["t"], 2), round(r["d"], 2), round(r["v"], 2), r["assist"]) for r in run_p], counts)

    steps = ["① 近づく", "② 止まる", "③ 制約が解ける", "④ 線を越える"]
    rows = [(sim_p, sim_trail, "シミュレーション：接近の補助あり、uniad_tiny の計画はずっと 0（CARLA なし、車の動きは簡易モデル）"),
            (run_p, run_trail, "CARLA の実際の run（%s）：%s" % (a.run.replace("uniad_tiny_pid_", ""),
             "補助は一度も働かず、uniad_tiny が自分の計画で進んだ" if used == 0 else "補助が %d ティック働いた" % used))]
    fig, axes = plt.subplots(2, 4, figsize=(12.4, 13.2))
    fig.subplots_adjust(left=0.045, right=0.99, top=0.885, bottom=0.085, hspace=0.24, wspace=0.08)
    for k, (panels, trail, title) in enumerate(rows):
        y0 = axes[k, 0].get_position().y1
        fig.text(0.045, y0 + 0.034, title, color=INK, fontsize=12, weight="bold")
        for j, r in enumerate(panels):
            ax = axes[k, j]
            active = j < 2
            ax.add_patch(Rectangle((lu[:, 0].min(), -NEAR), np.ptp(lu[:, 0]), NEAR, color="#ececec", zorder=0))
            for t, p in lanes:
                if t != "stop_line":
                    ax.plot(p[:, 0], p[:, 1], color=LANE, lw=1.0, zorder=1)
            ax.plot(lu[:, 0], lu[:, 1], color=INK if active else MUTED, lw=4 if active else 2,
                    ls="-" if active else (0, (2, 1.5)), solid_capstyle="butt", zorder=3)
            ax.plot(route[:, 0], route[:, 1], color="#00b894", lw=2.5, ls=(0, (3, 2)), zorder=2)
            n = int(round(r["t"] / DT)) + 1
            ax.plot(trail[:n, 0], trail[:n, 1], color=MUTED, lw=1.5, zorder=2)
            co, si = math.cos(r["yaw"]), math.sin(r["yaw"])
            ego = np.array([r["x"], r["y"]])

            def w(q):                                # ego frame (ahead, left) -> panel
                q = np.asarray(q, dtype=float).reshape(-1, 2)
                return uv(ego + np.column_stack([co * q[:, 0] - si * q[:, 1], si * q[:, 0] + co * q[:, 1]]))
            L, W = 4.9, 2.06                         # Lincoln MKZ
            ax.add_patch(Polygon(w([[L/2, W/2], [L/2, -W/2], [-L/2, -W/2], [-L/2, W/2]]), fc="#dfe3e8", ec=INK, lw=1.4, zorder=4))
            ax.add_patch(Polygon(w([[L/2 - .5, 0], [L/2 - 1.4, .6], [L/2 - 1.4, -.6]]), color=INK, zorder=5))
            ax.plot(*w([0, 0])[0], marker="+", ms=8, color=INK, zorder=6)
            col = AST if r["assist"] else OWN
            if r["plan"]:
                q = np.array([[b, -x] for x, b in r["plan"]])
                if np.linalg.norm(q[-1]) > 0.3:
                    pq = w(np.vstack([[0, 0], q]))
                    ax.plot(pq[:, 0], pq[:, 1], color=col, lw=2, zorder=7)
                    ax.plot(pq[1:, 0], pq[1:, 1], ls="", marker="o", ms=8, color=col, mec="white", mew=1.5, zorder=8, clip_on=True)
            ax.set(xlim=(-5.2, 5.2), ylim=(-12, 9), aspect="equal")
            ax.set_xticks([])
            ax.set_yticks([-10, -5, 0, 5] if j == 0 else [])
            ax.tick_params(colors=MUTED, labelsize=9)
            for sp in ax.spines.values():
                sp.set_color(LANE)
            ax.set_title(steps[j], loc="left", color=INK, fontsize=11)
            where = "線の %.1f m 手前" % r["d"] if r["d"] > 0 else "線の %.1f m 先" % -r["d"]
            ax.text(0.03, 0.02, "%.1f 秒  %s\n速度 %.1f m/s\n停止標識：%s" % (
                r["t"], where, abs(r["v"]), "止まる必要あり" if active else "解けた"),
                transform=ax.transAxes, fontsize=9.5, color=INK, va="bottom", zorder=9,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=LANE, alpha=0.92))
        axes[k, 0].set_ylabel("停止線からの距離 [m]（進行方向が上）", color=MUTED, fontsize=9)
    h = [Line2D([], [], color=AST, marker="o", mec="white", ms=8, lw=2, label="補助の計画（2 秒先まで）"),
         Line2D([], [], color=OWN, marker="o", mec="white", ms=8, lw=2, label="uniad_tiny の計画（2 秒先まで）"),
         Line2D([], [], color="#00b894", lw=2.5, ls=(0, (3, 2)), label="ルート"),
         Line2D([], [], color=INK, lw=4, label="停止線（制約あり）"),
         Line2D([], [], color=MUTED, lw=2, ls=(0, (2, 1.5)), label="停止線（解けた）"),
         Patch(color="#ececec", label="止まったとみなす範囲（線から 3.9 m）"),
         Line2D([], [], color=MUTED, lw=1.5, label="車の中心の軌跡"),
         Line2D([], [], color=INK, marker="+", ls="", ms=8, label="車の中心（距離の基準）")]
    fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, fontsize=9.5)
    fig.suptitle("ルート 27529（Town04）：停止標識で止まってから走り出すまで", x=0.045, y=0.975, ha="left", fontsize=15, color=INK)
    fig.text(0.045, 0.06, "停止線は制御が使う位置（標識の判定範囲の中心）。他の車と歩行者は記録にないので描いていない。", color=MUTED, fontsize=9)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    fig.savefig(a.out, dpi=130, facecolor="white")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--simulate", help="write the simulation here and stop")
    ap.add_argument("--sim", default="sim.json")
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--eval", default="/mnt/data/b2d_eval")
    ap.add_argument("--rest-run", default="uniad_tiny_pid_stopline10_l2n39_c4")
    ap.add_argument("--run", default="uniad_tiny_pid_c4stop2_ra_1")
    ap.add_argument("--maps", default=os.path.join(REPO, "external/lanelet2_maps"))
    ap.add_argument("--carla", default="/opt/carla")
    ap.add_argument("--out", default=os.path.join(REPO, "docs/figures/c4_stop_flow_27529.png"))
    a = ap.parse_args()
    simulate(a) if a.simulate else draw(a)


if __name__ == "__main__":
    main()
