#!/usr/bin/env python3
"""Q3: per-GPU exchange / lookup ratio for table-wise sharding, large B=2048, K=2 and 4, Zipf alpha 0.5-2.0.

    python3 tools/plot_q3_comm_comp.py [--modal results/modal] [--out results/modal/q3_figs_b2048]

The scaling CSVs only keep the slowest rank per stage, so the per-rank medians are read from each run's run.log
("rank r: ... lookup X ms, exchange Y ms"). For each (alpha, K) and repeat, lookup and exchange are averaged over the
ranks; the bar is the median over the repeats of (mean exchange / mean lookup).

Reads <modal>/mgpu/q3_b2048_40gb/run.log (alpha 0.5, 0.8, 1.2, 1.5, 2.0) and <modal>/mgpu/q3_b2048_a1.0_fast/run.log (alpha 1.0).
Writes <out>/q3_comm_comp.png.
"""
import argparse
import os
import re
import statistics as st
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LOGS = ["q3_b2048_40gb/run.log", "q3_b2048_a1.0_fast/run.log"]
ALPHAS = [0.5, 0.8, 1.0, 1.2, 1.5, 2.0]
CMD = re.compile(r"\$ \./bin/mgpu_table_nccl configs/(\S+)\.cfg \S+ --gpus (\d)(.*)")
RANK = re.compile(r"\s+rank \d+: .*lookup ([\d.]+) ms, exchange ([\d.]+) ms")


def parse(path, reps):
    cur = None
    for line in open(path):
        m = CMD.match(line)
        if m:
            cfg, k, rest = m.groups()
            cur = None
            if cfg.startswith("large") and "--rowwise" not in rest and "--serial" not in rest:
                a = re.search(r"_a([\d.]+)", cfg)
                cur = []
                reps[(float(a.group(1)) if a else 1.0, int(k))].append(cur)
            continue
        m = RANK.match(line)
        if m and cur is not None:
            cur.append((float(m.group(1)), float(m.group(2))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modal", default="results/modal")
    ap.add_argument("--out", default="results/modal/q3_figs_b2048")
    args = ap.parse_args()

    reps = defaultdict(list)  # (alpha, K) -> one list of (lookup, exchange) per rank, per repeat
    for log in LOGS:
        parse(os.path.join(args.modal, "mgpu", log), reps)
    res = {}
    for key, runs in reps.items():
        lk = st.median(np.mean([r[0] for r in run]) for run in runs)
        ex = st.median(np.mean([r[1] for r in run]) for run in runs)
        res[key] = (lk, ex)
        print(f"alpha={key[0]} K={key[1]} repeats={len(runs)} lookup={lk:.3f} exchange={ex:.3f} ratio={ex / lk:.2f}")

    fig, ax = plt.subplots(figsize=(6.5, 4))
    x = np.arange(len(ALPHAS))
    w = 0.38
    for i, (k, c) in enumerate([(2, "#1f77b4"), (4, "#2ca02c")]):
        r = [res[(a, k)][1] / res[(a, k)][0] for a in ALPHAS]
        ax.bar(x + (i - 0.5) * w, r, w, color=c, label=f"K={k}")
        for xi, ri in zip(x + (i - 0.5) * w, r):
            if 0.85 < ri < 1.0:  # keep the label off the dashed line
                ax.text(xi, ri - 0.06, f"{ri:.2f}", ha="center", va="top", fontsize=8, color="white")
            else:
                ax.text(xi, ri + 0.05, f"{ri:.2f}", ha="center", fontsize=8)
    ax.axhline(1, ls="--", c="k", lw=1)
    ax.set_ylim(0, 3.5)
    ax.set_xticks(x)
    ax.set_xticklabels(ALPHAS)
    ax.set_xlabel("alpha")
    ax.set_ylabel("exchange / lookup (per GPU)")
    ax.legend(loc="upper left")
    ax.set_title("large (49.9 GB), B=2048, table-wise, A100-40GB on Modal:\nper-GPU communication-to-computation ratio", fontsize=8)
    fig.text(0.01, 0.01, "Per-GPU exchange time / lookup time, each averaged over ranks; median of 3 repeats. Dashed line: exchange equals lookup.", fontsize=6.5)
    plt.tight_layout(rect=(0, 0.03, 1, 1))
    out = os.path.join(args.out, "q3_comm_comp.png")
    plt.savefig(out, dpi=170)
    print("wrote", out)


if __name__ == "__main__":
    main()
