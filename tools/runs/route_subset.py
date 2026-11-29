#!/usr/bin/env python3
"""route_subset — cut a Bench2Drive/leaderboard routes XML down to N routes (for GPU smoke runs).

    python3 -m tools.runs.route_subset Bench2Drive/leaderboard/data/drivetransformer_bench2drive_dev10.xml \
        runs/_routes/smoke1.xml --n 1
    python3 -m tools.runs.route_subset IN.xml OUT.xml --ids 1711 2273
"""
from __future__ import annotations

import argparse
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import List, Optional


def subset(src: Path, dst: Path, n: Optional[int] = None, ids: Optional[List[str]] = None) -> List[str]:
    tree = ET.parse(src)
    root = tree.getroot()
    routes = root.findall("route")
    keep = [r for r in routes if r.get("id") in ids] if ids else routes[: (n or 1)]
    if not keep:
        raise SystemExit(f"no routes selected from {src}")
    for r in routes:
        if r not in keep:
            root.remove(r)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tree.write(dst, encoding="utf-8", xml_declaration=True)
    return [r.get("id") for r in keep]


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--n", type=int, default=1)
    g.add_argument("--ids", nargs="+")
    a = ap.parse_args(argv)
    ids = subset(a.src, a.dst, a.n, a.ids)
    print(f"{a.dst}: routes {' '.join(ids)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
