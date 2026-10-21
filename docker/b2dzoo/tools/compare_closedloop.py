#!/usr/bin/env python
"""Table of every closed-loop run under $B2D_EVAL_ROOT (or the given dir): <tag>/summary.json -> Markdown.

    python compare_closedloop.py [/workspace/eval] [--filter dev10]
"""
import glob
import json
import os
import sys

root = os.environ.get("B2D_EVAL_ROOT", "/workspace/eval")
flt = ""
args = sys.argv[1:]
if "--filter" in args:
    i = args.index("--filter"); flt = args[i + 1]; del args[i:i + 2]
if args:
    root = args[0]

rows = []
for p in sorted(glob.glob(os.path.join(root, "*", "summary.json"))):
    s = json.load(open(p))
    if flt and flt not in s.get("tag", ""):
        continue
    inf = s.get("infractions", {})
    rows.append([
        s.get("tag", os.path.basename(os.path.dirname(p))),
        f'{s["n_recorded"]}/{s["n_routes"]}',
        f'{s["driving_score"]:.2f}', f'{s["success_rate"]:.1f}',
        str(s.get("driving_efficiency", "-")), str(s.get("driving_smoothness", "-")),
        str(inf.get("collisions_vehicle", 0) + inf.get("collisions_pedestrian", 0) + inf.get("collisions_layout", 0)),
        str(inf.get("red_light", 0)), str(inf.get("outside_route_lanes", 0)),
    ])
hdr = ["tag", "routes", "DS", "SR[%]", "efficiency", "smoothness", "collisions", "red_light", "off_lane"]
print("| " + " | ".join(hdr) + " |")
print("|" + "---|" * len(hdr))
for r in rows:
    print("| " + " | ".join(r) + " |")
if not rows:
    print(f"(no summary.json under {root})")
