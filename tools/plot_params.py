#!/usr/bin/env python3
"""Where pool and zero-copy cross over across the parameter sweeps.

    python3 tools/plot_params.py [params_dir] [out_dir]

Reads <params_dir>/sweep_<variant>.csv and hot_profile_<variant>.txt (default results/gpu_e2e/params, written by
scripts/ghc/param_sweep.sh) and writes <out_dir>/crossover_vs_hit_rate.png (default results/plots).

Every point is one (variant, cache size). x is the hold-out hit rate of the GPU cache, y is zero-copy time divided by
pool time on a log axis, so a point above 1 is a point where pool is faster. Left panel compares serial pool,
right panel compares pool with batches pipelined (--overlap). Colour is the knob that was varied.

Repeat runs: if <params_dir> contains r<N>/ subdirectories (the REPO_OUT of each run, e.g. results/gpu_e2e/params_wide/r1),
each point is the median over the runs. If the sweeps have impl gpu_tier_zerocopy_wide rows, the ratio uses the wide
kernel; otherwise it uses the scalar kernel.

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

    from statistics import median

    rdirs = sorted(d for d in glob.glob(os.path.join(res, "r*")) if os.path.isdir(d)) or [res]
    names = sorted({os.path.basename(p)[len("sweep_"):-len(".csv")] for d in rdirs
                    for p in glob.glob(os.path.join(d, "sweep_*.csv"))})
    zc_name = "zero-copy"
    points = {prefix: [] for prefix, *_ in AXES}  # prefix -> [(hit, serial ratio, overlap ratio)]
    for name in names:
        prefix = next((p for p, *_ in AXES if name.startswith(p)), None)
        hps = [os.path.join(d, f"hot_profile_{name}.txt") for d in rdirs if os.path.exists(os.path.join(d, f"hot_profile_{name}.txt"))]
        tots = [totals(os.path.join(d, f"sweep_{name}.csv")) for d in rdirs if os.path.exists(os.path.join(d, f"sweep_{name}.csv"))]
        if prefix is None or not hps or not tots:
            continue
        hits = hold_out_hits(hps[0])

        def med(impl, f):
            v = [t[(impl, f)] for t in tots if (impl, f) in t]
            return median(v) if v else None

        for f in sorted({f for t in tots for (impl, f) in t if impl == "gpu_tier_pool"}):
            if f not in hits:
                continue
            pool, ov = med("gpu_tier_pool", f), med("gpu_tier_pool_overlap", f)
            zc = med("gpu_tier_zerocopy_wide", f)
            if zc is not None:
                zc_name = "wide zero-copy"
            else:
                zc = med("gpu_tier_zerocopy", f)
            if zc is None:
                continue
            points[prefix].append((hits[f], zc / pool, zc / ov if ov else None))
    if not any(points.values()):
        raise SystemExit(f"no sweep_*.csv with a hot_profile_*.txt in {res}")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, col, title in ((axes[0], 1, f"serial pool vs {zc_name}"),
                           (axes[1], 2, f"pool with batches pipelined (--overlap) vs {zc_name}")):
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
        ax.text(0.02, 0.03, f"{zc_name} faster", transform=ax.transAxes, va="bottom", fontsize=8, color="#555555")
    axes[0].set_ylabel(f"{zc_name} time / pool time (per batch)")
    axes[0].legend(frameon=False, fontsize=8, loc="upper right")
    runs_note = f"median of {len(rdirs)} runs" if len(rdirs) > 1 else "one run per point"
    fig.suptitle(f"Parameter sweeps: where {zc_name} overtakes pool ({runs_note})", y=1.0)
    fig.tight_layout()
    p = os.path.join(out, "crossover_vs_hit_rate.png")
    fig.savefig(p, dpi=200, bbox_inches="tight")
    print("wrote", p, "-", sum(len(v) for v in points.values()), "points")


if __name__ == "__main__":
    main()
