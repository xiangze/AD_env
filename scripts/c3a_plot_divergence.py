#!/usr/bin/env python3
"""
c3a_plot_divergence.py — ego paths of pid / lqr / acados on the Lanelet2 map (C3a figure)
========================================================================================

For each route: lane boundaries from external/lanelet2_maps/<Town>.osm (Lanelet2, written with
the LocalCartesian projector at Origin(0, 0); map frame x = CARLA x, y = -CARLA y), the route's
waypoints, the ego path of each run (metric_info.json, every tick), where the tracker left the pid
path (first tick > --div-m from it) and the tracker runs' collisions / blocked points.
Drawn in the map frame (x east, y north). Host python3 + matplotlib; no CARLA, no lanelet2.

    python3 scripts/c3a_plot_divergence.py --routes 2416 3904 25975 3905 --out docs/figures/c3a_divergence.png
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import xml.etree.ElementTree as ET

import numpy as np

A_WGS84 = 6378137.0
E2_WGS84 = 6.69437999014e-3
_POS = re.compile(r"x=(-?[\d.]+), y=(-?[\d.]+)")
# validated default categorical palette (dataviz references/palette.md), slots 1-3 in order
COLORS = {"pid": "#257de0", "lqr": "#f47230", "acados": "#00b894"}
INK, MUTED, LANE = "#1f1f1f", "#6b6b6b", "#c9c9c9"


def latlon_to_xy(lat, lon):
    """LocalCartesian at Origin(0, 0) to first order (map extents < 15 km: error < 0.1 m)."""
    m = A_WGS84 * (1 - E2_WGS84)                     # meridian radius at the equator
    return A_WGS84 * math.radians(lon), m * math.radians(lat)


def load_lanes(osm: str, box):
    """Ways with at least one node inside box (xmin, xmax, ymin, ymax): [(type, (n, 2))]."""
    xmin, xmax, ymin, ymax = box
    nodes, ways = {}, []
    cur, nds, typ = None, [], ""
    for ev, el in ET.iterparse(osm, events=("start", "end")):
        if ev == "start":
            if el.tag == "way":
                cur, nds, typ = el.get("id"), [], ""
            continue
        if el.tag == "node":
            nodes[el.get("id")] = latlon_to_xy(float(el.get("lat")), float(el.get("lon")))
            el.clear()
        elif el.tag == "nd" and cur is not None:
            nds.append(el.get("ref"))
        elif el.tag == "tag" and cur is not None and el.get("k") == "type":
            typ = el.get("v")
        elif el.tag == "way":
            pts = np.array([nodes[n] for n in nds if n in nodes])
            if len(pts) and np.any((pts[:, 0] > xmin) & (pts[:, 0] < xmax) & (pts[:, 1] > ymin) & (pts[:, 1] < ymax)):
                ways.append((typ, pts))
            cur = None
            el.clear()
        elif el.tag == "relation":
            el.clear()
    return ways


def route_info(routes_xml: str, rid: str):
    for rt in ET.parse(routes_xml).getroot().iter("route"):
        if rt.get("id") == rid:
            pts = np.array([(float(p.get("x")), -float(p.get("y"))) for p in rt.iter("position")])
            scen = sorted({s.get("type") for s in rt.iter("scenario") if s.get("type")})
            return rt.get("town"), pts, scen
    raise KeyError(rid)


def run_route(run: str, rid: str):
    dirs = sorted(glob.glob(os.path.join(run, "save", "RouteScenario_%s_*" % rid)))
    dirs = [d for d in dirs if os.path.exists(os.path.join(d, "metric_info.json"))]
    if not dirs:
        return None, None, []
    mi = json.load(open(os.path.join(dirs[-1], "metric_info.json")))
    path = np.array([(mi[str(i)]["location"][0], -mi[str(i)]["location"][1]) for i in range(len(mi))])
    rec = [r for r in json.load(open(os.path.join(run, "merged_with_metric.json")))["_checkpoint"]["records"]
           if r["route_id"].split("_")[1] == rid][0]
    evs = []
    for key in ("collisions_layout", "collisions_vehicle", "collisions_pedestrian", "vehicle_blocked"):
        for t in rec["infractions"].get(key) or []:
            mt = _POS.search(t)
            if mt:
                evs.append((key, float(mt.group(1)), -float(mt.group(2))))
    return path, rec["scores"], evs


def divergence(path, ref, div_m):
    for i in range(0, len(path), 2):
        if np.min(np.linalg.norm(ref - path[i], axis=1)) > div_m:
            return i
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--routes", nargs="+", default=["2416", "3904", "25975", "3905"])
    ap.add_argument("--eval", default="/mnt/data/b2d_eval")
    ap.add_argument("--runs", nargs=3, default=["uniad_tiny_pid_stopline10_off_c4",
                                                "uniad_tiny_lqr_stopline10_off_c4",
                                                "uniad_tiny_acados_stopline10_off_c4"])
    ap.add_argument("--maps", default="external/lanelet2_maps")
    ap.add_argument("--div-m", type=float, default=1.5)
    ap.add_argument("--out", default="docs/figures/c3a_divergence.png")
    a = ap.parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for fam in ("Noto Sans CJK JP", "Noto Sans CJK TC", "IPAexGothic"):
        if any(fam in f.name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = fam
            break
    plt.rcParams.update({"axes.edgecolor": LANE, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                         "ytick.color": MUTED, "font.size": 9})

    names = ["pid", "lqr", "acados"]
    n = len(a.routes)
    cols = 2 if n > 1 else 1
    rows = int(math.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 5.0 * rows), squeeze=False)
    summary = {}
    for ax, rid in zip(axes.flat, a.routes):
        town, rpts, scen = route_info(os.path.join(a.eval, "routes", "stopline10.xml"), rid)
        data = {nm: run_route(os.path.join(a.eval, r), rid) for nm, r in zip(names, a.runs)}
        allp = np.vstack([rpts] + [d[0] for d in data.values() if d[0] is not None])
        cx, cy = (allp.max(0) + allp.min(0)) / 2
        half = max(np.ptp(allp[:, 0]), np.ptp(allp[:, 1])) / 2 + 8.0
        box = (cx - half, cx + half, cy - half, cy + half)
        for typ, pts in load_lanes(os.path.join(a.maps, town + ".osm"), box):
            if typ == "stop_line":
                ax.plot(pts[:, 0], pts[:, 1], color=INK, lw=2.0, solid_capstyle="butt", zorder=2)
            else:
                ax.plot(pts[:, 0], pts[:, 1], color=LANE, lw=0.8, zorder=1)
        ax.plot(rpts[:, 0], rpts[:, 1], ls=(0, (4, 3)), color=MUTED, lw=1.2, zorder=3)
        ax.plot(*rpts[0], marker="o", ms=8, mfc="white", mec=INK, mew=1.5, zorder=6)
        ref = data["pid"][0]
        info = {}
        for nm in names:
            path, scores, evs = data[nm]
            if path is None:
                continue
            ax.plot(path[:, 0], path[:, 1], color=COLORS[nm], lw=2.0, zorder=4,
                    path_effects=None)
            ax.plot(*path[-1], marker="s", ms=8, color=COLORS[nm], mec="white", mew=1.5, zorder=6)
            for key, x, y in (evs if nm != "pid" else []):
                ax.plot(x, y, marker="X", ms=10, color=COLORS[nm], mec="white", mew=1.5, zorder=7)
            d = divergence(path, ref, a.div_m) if nm != "pid" and ref is not None else None
            if d is not None:
                ax.plot(*path[d], marker="o", ms=9, mfc=COLORS[nm], mec="white", mew=2, zorder=7)
                off = (-34, 8) if nm == "lqr" else (8, -14)
                ax.annotate("%.1f s" % (d * 0.05), path[d], xytext=off, textcoords="offset points",
                            color=INK, fontsize=8, zorder=8,
                            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
            info[nm] = {"DS": round(scores["score_composed"], 1), "RC": round(scores["score_route"], 1),
                        "diverge_s": None if d is None else round(d * 0.05, 2), "events": len(evs)}
        summary[rid] = {"town": town, "scenario": scen, **info}
        ax.set_xlim(box[0], box[1])
        ax.set_ylim(box[2], box[3])
        ax.set_aspect("equal")
        ax.grid(False)
        ds = "  ".join("%s DS %.0f" % (nm, info[nm]["DS"]) for nm in names if nm in info)
        ax.set_title("ルート %s（%s）\n%s" % (rid, town, ds), color=INK, fontsize=10, loc="left")
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=COLORS[nm], lw=2.5, label=nm) for nm in names] + [
        Line2D([], [], color=MUTED, ls=(0, (4, 3)), lw=1.2, label="ルートの経由点"),
        Line2D([], [], color=INK, lw=2.0, label="停止線"),
        Line2D([], [], ls="", marker="o", ms=8, mfc="white", mec=INK, label="出発点"),
        Line2D([], [], ls="", marker="o", ms=8, mfc=MUTED, mec="white", label="pid の経路から %.1f m 外れた点" % a.div_m),
        Line2D([], [], ls="", marker="X", ms=9, color=MUTED, mec="white", label="衝突・動けず打ち切り"),
        Line2D([], [], ls="", marker="s", ms=8, color=MUTED, mec="white", label="終了位置")]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=8.5)
    fig.suptitle("uniad_tiny の閉ループ走行の軌跡（stopline10、TRAFFIC=off）：pid・lqr・acados を Lanelet2 の地図に重ねたもの",
                 color=INK, fontsize=11, x=0.01, ha="left")
    fig.text(0.01, 0.945, "地図の座標（x 東・y 北、y = −CARLA の y）。灰色の線は車線の境界、点線は経由点を直線で結んだもの。追従器は C3/C4 の既定の重み。数字は出発からの秒数。", color=MUTED, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.06, 1, 0.94))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    fig.savefig(a.out, dpi=150, facecolor="white")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
