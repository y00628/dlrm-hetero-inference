#!/usr/bin/env python3
"""Where pool and zero-copy cross over across the parameter sweeps.

    python3 tools/plot_params.py [params_dir] [out_dir]

Reads <params_dir>/sweep_<variant>.csv and hot_profile_<variant>.txt (default results/gpu_e2e/params, written by
scripts/ghc/param_sweep.sh) and writes <out_dir>/crossover_vs_hit_rate.png (default results/plots).

Every point is one (variant, cache size). x is the hold-out hit rate of the GPU cache, y is zero-copy time divided by
pool time on a log axis, so a point above 1 is a point where pool is faster. Left panel compares serial pool,
right panel compares pool with batches pipelined (--overlap). Colour is the knob that was varied.

Needs matplotlib.
"""

import csv
import glob
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import NullFormatter  # noqa: E402

# (name prefix, legend label, colour, marker); Okabe-Ito, colour-blind safe
AXES = (("skew_a", "skew (zipf alpha)", "#D55E00", "o"),
        ("pool_L", "pooling factor", "#0072B2", "s"),
        ("batch_B", "batch size", "#009E73", "^"),
        ("mlp_W", "MLP width", "#CC79A7", "D"))


def totals(path):
    """(impl, cache fraction) -> total median ms"""
    out = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            if r["stage"] == "total" and r["variant"].startswith("cache="):
                out[(r["impl"], float(r["variant"].split("=")[1]))] = float(r["median_ms"])
    return out


def hold_out_hits(path):
    """cache fraction -> hold-out hit rate, from the hot_profile table"""
    hits = {}
    with open(path) as f:
        for line in f:
            m = re.match(r"\s*([0-9.]+)%\s+\d+\s+[0-9.]+\s+[0-9.]+\s+([0-9.]+)\s*$", line)
            if m:
                hits[float(m.group(1)) / 100.0] = float(m.group(2))
    return hits


def main():
    res = sys.argv[1] if len(sys.argv) > 1 else "results/gpu_e2e/params"
    out = sys.argv[2] if len(sys.argv) > 2 else "results/plots"
    os.makedirs(out, exist_ok=True)

    points = {prefix: [] for prefix, *_ in AXES}  # prefix -> [(hit, serial ratio, overlap ratio)]
    for path in sorted(glob.glob(os.path.join(res, "sweep_*.csv"))):
        name = os.path.basename(path)[len("sweep_"):-len(".csv")]
        prefix = next((p for p, *_ in AXES if name.startswith(p)), None)
        hp = os.path.join(res, f"hot_profile_{name}.txt")
        if prefix is None or not os.path.exists(hp):
            continue
        tot = totals(path)
        hits = hold_out_hits(hp)
        for (impl, f), pool in tot.items():
            if impl != "gpu_tier_pool" or f not in hits:
                continue
            zc = tot.get(("gpu_tier_zerocopy", f))
            ov = tot.get(("gpu_tier_pool_overlap", f))
            if zc is None:
                continue
            points[prefix].append((hits[f], zc / pool, zc / ov if ov else None))
    if not any(points.values()):
        raise SystemExit(f"no sweep_*.csv with a hot_profile_*.txt in {res}")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, col, title in ((axes[0], 1, "serial pool vs zero-copy"),
                           (axes[1], 2, "pool with batches pipelined (--overlap) vs zero-copy")):
        for prefix, label, color, marker in AXES:
            pts = [(p[0], p[col]) for p in points[prefix] if p[col] is not None]
            if pts:
                ax.scatter([x for x, _ in pts], [y for _, y in pts], color=color, marker=marker, s=34, alpha=0.85,
                           label=label, edgecolor="white", linewidth=0.5)
        ax.axhline(1.0, color="#555555", linewidth=1)
        ax.set_yscale("log")
        ax.set_yticks([0.5, 0.7, 1, 1.5, 2, 3])
        ax.set_yticklabels(["0.5", "0.7", "1", "1.5", "2", "3"])
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("GPU cache hit rate (hold-out batches)")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.text(0.02, 0.97, "pool faster", transform=ax.transAxes, va="top", fontsize=8, color="#555555")
        ax.text(0.02, 0.03, "zero-copy faster", transform=ax.transAxes, va="bottom", fontsize=8, color="#555555")
    axes[0].set_ylabel("zero-copy time / pool time (per batch)")
    axes[0].legend(frameon=False, fontsize=8, loc="upper right")
    fig.suptitle("Parameter sweeps: zero-copy overtakes pool at a hit rate of roughly 0.75 to 0.9 (one run per point)", y=1.0)
    fig.tight_layout()
    p = os.path.join(out, "crossover_vs_hit_rate.png")
    fig.savefig(p, dpi=200, bbox_inches="tight")
    print("wrote", p, "-", sum(len(v) for v in points.values()), "points")


if __name__ == "__main__":
    main()
