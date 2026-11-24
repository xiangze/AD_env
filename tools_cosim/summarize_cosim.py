#!/usr/bin/env python3
"""summarize_cosim.py — control/ の協調シミュレーション結果を 1 つの表にまとめる(標準ライブラリのみ)

  *_control_trace*.csv   run_cosim.py の replay(フレームごとの最初の [a, δ] とソルバ状態)
  *_tracked_*.csv        rollout_tracking.py(計画を追従器で走らせたときの誤差・飽和)
  sv2_score_*.json       navsim_cosim.py score(計画と追従後軌跡の PDMS)

  python tools_cosim/summarize_cosim.py /out
"""
import csv
import glob
import json
import os
import statistics as st
import sys


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q / 100 * (len(xs) - 1))))] if xs else float("nan")


def main(root):
    print("## replay(run_cosim.py)")
    print("| file | frames | solved | |a| p95 [m/s²] | |δ| p95 [rad] |")
    print("|---|---|---|---|---|")
    for f in sorted(glob.glob(os.path.join(root, "*_control_trace*.csv"))):
        r = list(csv.DictReader(open(f)))
        if not r:
            continue
        ok = sum(x["solver_status"] == "0" for x in r)
        a = [abs(float(x["a_mps2"])) for x in r]
        d = [abs(float(x["delta_rad"])) for x in r]
        print(f"| {os.path.basename(f)} | {len(r)} | {ok / len(r):.1%} | {pct(a, 95):.2f} | {pct(d, 95):.3f} |")

    tracked = sorted(glob.glob(os.path.join(root, "*_tracked_*.csv")))
    if tracked:
        print("\n## rollout(rollout_tracking.py)")
        print("| file | frames | err_max 平均 [m] | err_max p95 [m] | 失敗率 | δ 飽和 |")
        print("|---|---|---|---|---|---|")
        for f in tracked:
            r = list(csv.DictReader(open(f)))
            em = [float(x["err_max_m"]) for x in r]
            print(f"| {os.path.basename(f)} | {len(r)} | {st.mean(em):.3f} | {pct(em, 95):.3f} | "
                  f"{st.mean(float(x['fail_rate']) for x in r):.2%} | {st.mean(float(x['sat_delta']) for x in r):.2%} |")

    scores = sorted(glob.glob(os.path.join(root, "sv2_score_*.json")))
    if scores:
        print("\n## NAVSIM PDMS(navsim_cosim.py score)")
        print("| file | tokens | PDMS 計画 | PDMS 追従後 | 差 | 悪化 / 改善 |")
        print("|---|---|---|---|---|---|")
        for f in scores:
            s = json.load(open(f))
            print(f"| {os.path.basename(f)} | {s['n_tokens']} | {s['plan_score']:.4f} | {s['tracked_score']:.4f} | "
                  f"{s['delta_score']:+.4f} | {s['n_worse']} / {s['n_better']} |")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/out")
