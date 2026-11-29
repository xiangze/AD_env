"""Per-frame rule scores -> merged, ranked time windows (candidates) for human review."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np

from .contracts import Candidate, FrameEval


@dataclass
class CandidateConfig:
    weights: Dict[str, float] = None      # rule -> weight; combined score = max_i(w_i * s_i)
    on: float = 0.5                        # hysteresis: open a window above this
    off: float = 0.25                      # ... close it below this
    merge_gap: float = 2.0                 # seconds: merge windows closer than this
    min_len: float = 0.0                   # seconds: drop shorter windows (0 = keep single-frame spikes)
    pad: float = 3.0                       # seconds of context added on both sides for the clip
    top_k: int = 50
    conf_min: float = 0.4

    def __post_init__(self):
        if self.weights is None:
            self.weights = {"deviation": 1.0, "stop_mismatch": 0.8, "kinematics": 0.7, "jitter": 0.6}


def combined(e: FrameEval, cfg: CandidateConfig) -> float:
    return max((cfg.weights.get(k, 0.5) * v for k, v in e.flags.items()), default=0.0)


def extract(evals: List[FrameEval], cfg: CandidateConfig = CandidateConfig()) -> List[Candidate]:
    if not evals:
        return []
    t = np.array([e.t for e in evals])
    s = np.array([combined(e, cfg) for e in evals])
    windows, start = [], None
    for i, v in enumerate(s):                          # hysteresis segmentation
        if start is None and v >= cfg.on:
            start = i
        elif start is not None and v < cfg.off:
            windows.append((start, i - 1))
            start = None
    if start is not None:
        windows.append((start, len(s) - 1))
    merged: List[List[int]] = []
    for a, b in windows:                               # merge close windows
        if merged and t[a] - t[merged[-1][1]] <= cfg.merge_gap:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    cands = []
    for a, b in merged:
        if t[b] - t[a] < cfg.min_len:
            continue
        seg = evals[a:b + 1]
        k = a + int(np.argmax(s[a:b + 1]))
        kind_max: Dict[str, float] = {}
        for e in seg:
            for name, v in e.flags.items():
                if v >= cfg.off:
                    kind_max[name] = max(kind_max.get(name, 0.0), v)
        kinds = sorted(kind_max, key=lambda n: -kind_max[n])
        conf = float(np.median([e.conf for e in seg]))
        cands.append(Candidate(float(t[a] - cfg.pad), float(t[b] + cfg.pad), float(t[k]), evals[k].frame,
                               float(s[k]), kinds, conf >= cfg.conf_min,
                               note=f"z_max={evals[k].z.max():.1f} ade={evals[k].ade:.2f}m conf={conf:.2f}"))
    cands.sort(key=lambda c: (not c.reliable, -c.score))   # reliable first, then by score
    return cands[: cfg.top_k]
