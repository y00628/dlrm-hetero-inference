#!/usr/bin/env python3
"""Scaling plots for the multi-GPU engine.
    python3 tools/plot_scaling.py <results_dir> [out_dir]
Reads <results_dir>/scaling_r*.csv from scripts/psc/mgpu_scaling.sbatch and writes to <out_dir> (default results_dir):
  scaling_throughput.png  samples/s vs GPUs (x marks gpu_e2e on 1 GPU)
  scaling_speedup.png     speedup over mgpu_table_nccl at K=1, with the ideal line
  scaling_stages.png      per-stage median ms for each config and K
  scaling_summary.txt     the numbers behind the plots
Each point is the median over repeats; error bars go from the lowest to the highest repeat.
Stage times are the max over ranks and the two streams overlap, so a stack can be taller than total.
Needs matplotlib.
"""
import csv
import glob
import os
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

NCCL = "mgpu_table_nccl"
STAGES = ["h2d", "lookup", "exchange", "dense_bot", "interact_top"]


def load(res):
    # data[(impl, config, gpus, stage)] = median_ms of each repeat; batch[config] = global B
    data = defaultdict(list)
    batch = {}
    for path in sorted(glob.glob(os.path.join(res, "scaling_r*.csv"))):
        with open(path) as f:
            for row in csv.DictReader(f):
                if row.get("variant"):  # skip --serial rows; these plots are the default overlapped runs
                    continue
                data[(row["impl"], row["config"], int(row["gpus"]), row["stage"])].append(float(row["median_ms"]))
                batch[row["config"]] = int(row["B"])
    return data, batch


def med(v):
    s = sorted(v)
    return s[len(s) // 2]


def save(fig, out, name):
    p = os.path.join(out, name)
    fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", p)


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    res = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else res
    os.makedirs(out, exist_ok=True)
    data, batch = load(res)
    configs = sorted({k[1] for k in data if k[0] == NCCL})
    gpus = sorted({k[2] for k in data if k[0] == NCCL})
    if not configs:
        print("no", NCCL, "rows in", res)
        sys.exit(1)

    def ks_of(c):
        return [k for k in gpus if (NCCL, c, k, "total") in data]

    lines = ["config  K  total_ms  samples/s  speedup"]

    # throughput
    fig, ax = plt.subplots(figsize=(6, 4))
    for c in configs:
        ks = ks_of(c)
        ts = [data[(NCCL, c, k, "total")] for k in ks]
        y = [batch[c] / med(t) * 1e3 for t in ts]
        lo = [y[i] - batch[c] / max(t) * 1e3 for i, t in enumerate(ts)]
        hi = [batch[c] / min(t) * 1e3 - y[i] for i, t in enumerate(ts)]
        bars = ax.errorbar(ks, y, yerr=[lo, hi], marker="o", capsize=3, label=c)
        e2e = data.get(("gpu_e2e", c, 1, "total"))
        if e2e:
            ax.plot([1], [batch[c] / med(e2e) * 1e3], "x", color=bars[0].get_color(), markersize=9)
            lines.append(f"{c:7s} gpu_e2e  {med(e2e):8.3f}  {batch[c] / med(e2e) * 1e3:9.0f}")
    ax.set_xscale("log", base=2)
    ax.set_xticks(gpus)
    ax.set_xticklabels(gpus)
    ax.set_xlabel("GPUs")
    ax.set_ylabel("samples/s")
    ax.set_title("Throughput, table-wise NCCL (x = gpu_e2e)")
    ax.legend()
    save(fig, out, "scaling_throughput.png")

    # speedup over K=1
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(gpus, gpus, "k--", label="ideal")
    for c in configs:
        if (NCCL, c, 1, "total") not in data:
            continue
        base = med(data[(NCCL, c, 1, "total")])
        ks = ks_of(c)
        sp = [base / med(data[(NCCL, c, k, "total")]) for k in ks]
        ax.plot(ks, sp, marker="o", label=c)
        for k, s in zip(ks, sp):
            t = med(data[(NCCL, c, k, "total")])
            lines.append(f"{c:7s} {k:2d}  {t:8.3f}  {batch[c] / t * 1e3:9.0f}  {s:5.2f}")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)
    ax.set_xticks(gpus)
    ax.set_xticklabels(gpus)
    ax.set_xlabel("GPUs")
    ax.set_ylabel("speedup over 1 GPU")
    ax.set_title("Strong scaling (global batch fixed)")
    ax.legend()
    save(fig, out, "scaling_speedup.png")

    # per-stage breakdown, one panel per config
    fig, axes = plt.subplots(1, len(configs), figsize=(3.2 * len(configs), 3.8), squeeze=False)
    for ax, c in zip(axes[0], configs):
        ks = ks_of(c)
        x = list(range(len(ks)))
        bottom = [0.0] * len(ks)
        for s in STAGES:
            h = [med(data.get((NCCL, c, k, s), [0.0])) for k in ks]
            ax.bar(x, h, bottom=bottom, label=s)
            bottom = [a + b for a, b in zip(bottom, h)]
        ax.plot(x, [med(data[(NCCL, c, k, "total")]) for k in ks], "k_", markersize=18, mew=2, label="total")
        ax.set_xticks(x)
        ax.set_xticklabels(ks)
        ax.set_xlabel("GPUs")
        ax.set_title(c)
    axes[0][0].set_ylabel("ms per batch (median)")
    axes[0][-1].legend(fontsize=7)
    fig.suptitle("Per-stage time (max over ranks; stages overlap)")
    save(fig, out, "scaling_stages.png")

    p = os.path.join(out, "scaling_summary.txt")
    with open(p, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("wrote", p)


if __name__ == "__main__":
    main()
