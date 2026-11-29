#!/usr/bin/env python3
"""report — write RUN/report.html (one page, relative links, no external assets).

    python3 -m tools.runs.report RUN [--top 50]

Shows: manifest essentials, metrics (+ baseline diff when compare.json exists), failures sorted by
severity with links to clips, and every image/video under RUN/artifacts/.
"""
from __future__ import annotations

import argparse
import html
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    from tools.runs.runlib import Run
except ImportError:  # pragma: no cover
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from tools.runs.runlib import Run

IMG = {".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp"}
VID = {".mp4", ".webm"}
CSS = """
body{font:14px/1.45 system-ui,sans-serif;margin:24px;max-width:1200px;color:#1d1d1f}
h1{font-size:20px;margin:0 0 4px} h2{font-size:16px;margin:28px 0 8px;border-bottom:1px solid #ddd}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{border-bottom:1px solid #eee;padding:4px 8px;text-align:left;vertical-align:top}
th{background:#fafafa} .num{text-align:right} .muted{color:#777}
.badge{display:inline-block;padding:1px 8px;border-radius:10px;font-size:12px;background:#eee}
.ok,.pass,.improved{background:#e3f6e8} .partial,.info{background:#fff4d6}
.failed,.regression,.missing,.invalid{background:#fde4e4}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(280px,1fr));gap:12px}
.grid figure{margin:0} .grid img,.grid video{width:100%;border:1px solid #ddd}
code{background:#f4f4f4;padding:0 4px;border-radius:3px}
"""


def _e(x: Any) -> str:
    return html.escape("-" if x is None else str(x))


def _num(x: Any) -> str:
    if x is None:
        return "-"
    return f"{x:.4g}" if isinstance(x, float) else str(x)


def build(run: Run, top: int = 50) -> str:
    man, met, fails = run.manifest, run.metrics, run.failures()
    cmp_path = run.path / "compare.json"
    cmp: Optional[Dict[str, Any]] = json.loads(cmp_path.read_text()) if cmp_path.is_file() else None
    g = man.get("git", {})
    out: List[str] = [f"<!doctype html><html><head><meta charset='utf-8'><title>{_e(man['run_id'])}</title>"
                      f"<style>{CSS}</style></head><body>"]
    out.append(f"<h1>{_e(man['run_id'])}</h1>")
    out.append(f"<div class='muted'>{_e(met['mode'])} · {_e(met['benchmark'])} · planner <b>{_e(met['planner'])}</b>"
               f" · controller <b>{_e(met['controller'])}</b> · <span class='badge {_e(met['status'])}'>"
               f"{_e(met['status'])}</span>"
               + (f" · compare <span class='badge {_e(cmp['verdict'])}'>{_e(cmp['verdict'])}</span>" if cmp else "")
               + "</div>")

    out.append("<h2>Provenance</h2><table>")
    subs = g.get("submodules", {})
    rows = [("git", f"{g.get('branch')} @ {str(g.get('sha'))[:10]}" + (" (dirty)" if g.get("dirty") else "")),
            ("created / finished", f"{man.get('created_at')} / {man.get('finished_at')}"),
            ("exit code", man.get("exit_code")), ("seed", man.get("seed")),
            ("image", (man.get("image") or {}).get("image")),
            ("checkpoints", ", ".join(f"{Path(c['path']).name}:{str(c.get('digest', '?'))[:12]}"
                                      for c in man.get("checkpoints", [])) or None),
            ("gpus", "; ".join(man.get("host", {}).get("gpus", [])) or None),
            ("submodules", ", ".join(f"{k}@{v['sha'][:7]}" + ("" if v["state"] == "clean" else f"({v['state']})")
                                     for k, v in subs.items()) or None),
            ("command", " ".join(man.get("command") or []))]
    out += [f"<tr><th>{_e(k)}</th><td><code>{_e(v)}</code></td></tr>" for k, v in rows]
    out.append("</table>")

    out.append("<h2>Metrics</h2>")
    if cmp and cmp.get("rows"):
        out.append(f"<p class='muted'>baseline: <code>{_e(cmp.get('baseline'))}</code></p>")
        out.append("<table><tr><th>metric</th><th class=num>current</th><th class=num>baseline</th>"
                   "<th class=num>Δ</th><th>better</th><th>verdict</th><th>detail</th></tr>")
        for r in cmp["rows"]:
            out.append(f"<tr><td>{_e(r['metric'])}</td><td class=num>{_num(r['current'])}</td>"
                       f"<td class=num>{_num(r['baseline'])}</td><td class=num>{_num(r['delta'])}</td>"
                       f"<td>{_e(r['direction'])}</td><td><span class='badge {_e(r['verdict'])}'>"
                       f"{_e(r['verdict'])}</span></td><td class=muted>{_e(r['detail'])}</td></tr>")
    else:
        out.append("<table><tr><th>metric</th><th class=num>value</th></tr>")
        for k, v in sorted(met.get("metrics", {}).items()):
            out.append(f"<tr><td>{_e(k)}</td><td class=num>{_num(v)}</td></tr>")
    out.append("</table>")
    if met.get("counts"):
        out.append("<p class='muted'>" + " · ".join(f"{_e(k)}={_e(v)}" for k, v in met["counts"].items()) + "</p>")

    out.append(f"<h2>Failures ({len(fails)})</h2>")
    if fails:
        kinds = Counter(f["kind"] for f in fails)
        out.append("<p>" + " ".join(f"<span class='badge'>{_e(k)} × {n}</span>" for k, n in kinds.most_common())
                   + "</p>")
        out.append("<table><tr><th>#</th><th>kind</th><th class=num>severity</th><th>where</th><th>clip</th>"
                   "<th>note</th></tr>")
        for f in sorted(fails, key=lambda r: -r.get("severity", 0))[:top]:
            ref = f.get("ref") or {}
            where = " ".join(x for x in (
                f"t={f['t']:.1f}s" if f.get("t") is not None else "",
                f"frame={f['frame']}" if f.get("frame") is not None else "",
                " ".join(f"{k}={v}" for k, v in ref.items() if v is not None and k in ("route_id", "scene", "segment")),
            ) if x)
            clip = f"<a href='{_e(f['clip'])}'>{_e(Path(f['clip']).name)}</a>" if f.get("clip") else "-"
            out.append(f"<tr><td>{f['id']}</td><td>{_e(f['kind'])}</td><td class=num>{_num(f.get('severity'))}</td>"
                       f"<td>{_e(where) or '-'}</td><td>{clip}</td><td class=muted>{_e(f.get('note'))[:200]}</td></tr>")
        out.append("</table>")
        if len(fails) > top:
            out.append(f"<p class=muted>showing top {top} by severity; all in failures.jsonl</p>")

    media = sorted(p for p in (run.path / "artifacts").rglob("*") if p.suffix.lower() in IMG | VID)
    if media:
        out.append(f"<h2>Artifacts ({len(media)})</h2><div class='grid'>")
        for p in media[:200]:
            rel = _e(p.relative_to(run.path))
            tag = (f"<img src='{rel}' loading='lazy'>" if p.suffix.lower() in IMG
                   else f"<video src='{rel}' controls preload='metadata'></video>")
            out.append(f"<figure>{tag}<figcaption class=muted>{rel}</figcaption></figure>")
        out.append("</div>")
    out.append("<p class=muted>files: manifest.json · metrics.json · failures.jsonl"
               + (" · compare.md" if cmp else "") + "</p></body></html>")
    return "\n".join(out)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--top", type=int, default=50)
    a = ap.parse_args(argv)
    run = Run.open(a.run)
    dst = run.path / "report.html"
    dst.write_text(build(run, a.top), encoding="utf-8")
    print(dst)
    return 0


if __name__ == "__main__":
    sys.exit(main())
