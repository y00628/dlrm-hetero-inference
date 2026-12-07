#!/usr/bin/env python3
"""Plots for the end-to-end tiering sweep.

    python3 tools/plot_results.py [results_dir] [out_dir]

Reads <results_dir>/sweep_<config>.csv and hot_profile_<config>.txt (default results/gpu_e2e) and writes PNGs to
<out_dir> (default results/plots):
  latency_vs_cache.png   total ms per batch, pool vs zero-copy, p10-p90 band, all-resident gpu_e2e as a reference
  stage_breakdown.png    per-stage median ms, pool and zero-copy, with the measured total as a marker
  hit_rate.png           hold-out and in-sample hit rate against cache size

Repeat runs: extra copies of a sweep named <results_dir>/runs/sweep_<config>_r<N>.csv are pooled with sweep_<config>.csv.
Each point is then the median of the per-run medians, and the error bar spans the lowest to highest run median (a point
that only some runs cover uses the runs it has; a single run draws no error bar). The shaded band stays the within-run
p10 to p90 spread. The gpu_tier_pool --overlap rows (impl gpu_tier_pool_overlap), when present, are drawn as a dashed line.

Wide runs: when <results_dir>/wide/runs/sweep_<config>_r<N>.csv exist (full sweeps made with the wide zero-copy kernel, see
scripts/ghc/phase1_eval.sh), they replace the files above for that config, so pool, overlap, scalar zero-copy and wide
zero-copy (impl gpu_tier_zerocopy_wide) all come from the same sessions. The wide kernel is drawn as its own line and is
the zero-copy series in stage_breakdown.png and in the crossover marker.

Needs matplotlib. Configs are the sweep_*.csv files found in <results_dir>.
"""

import csv
import glob
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# One colour per series, used the same way in every figure (Okabe-Ito, colour-blind safe)
C_POOL = "#0072B2"
C_ZC = "#D55E00"
C_WIDE = "#009E73"
C_REF = "#555555"
STAGE_COLORS = {
    "cpu_gather": "#0072B2",
    "h2d": "#56B4E9",
    "lookup": "#009E73",
    "dense": "#CC79A7",
}


def read_runs(path):
    """(impl, variant) -> {stage: {median, p10, p90, mean}} for one CSV"""
    out = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            out.setdefault((r["impl"], r["variant"]), {})[r["stage"]] = {
                "median": float(r["median_ms"]),
                "p10": float(r["p10_ms"]),
                "p90": float(r["p90_ms"]),
                "mean": float(r.get("mean_ms") or r["median_ms"]),
            }
    return out


def load_sweep(paths):
    """Pool one or more runs of the same sweep.

    (impl, variant) -> {stage: {median, p10, p90, mean, lo, hi, n}}: median is the median of the run medians, lo/hi the
    lowest and highest run median, n the number of runs that have the point.
    """
    runs = [read_runs(p) for p in paths]
    out = {}
    for key in {k for r in runs for k in r}:
        for stage in {st for r in runs for st in r.get(key, {})}:
            pts = [r[key][stage] for r in runs if stage in r.get(key, {})]
            med = sorted(p["median"] for p in pts)
            m = len(med)
            mid = med[m // 2] if m % 2 else 0.5 * (med[m // 2 - 1] + med[m // 2])
            out.setdefault(key, {})[stage] = {
                "median": mid,
                "p10": sum(p["p10"] for p in pts) / m,
                "p90": sum(p["p90"] for p in pts) / m,
                "mean": sum(p["mean"] for p in pts) / m,
                "lo": med[0],
                "hi": med[-1],
                "n": m,
            }
    return out


def sweep_files(res, cfg):
    """Wide-kernel runs under <res>/wide/runs/ if there are any, else the committed sweep plus repeats under <res>/runs/."""
    wide = sorted(glob.glob(os.path.join(res, "wide", "runs", f"sweep_{cfg}_r*.csv")))
    if wide:
        return wide
    paths = [os.path.join(res, f"sweep_{cfg}.csv")]
    paths += sorted(glob.glob(os.path.join(res, "runs", f"sweep_{cfg}_r*.csv")))
    return paths


def fractions(data):
    """Sorted cache fractions that have a pool run. data keys use the CSV's own text (cache=0, cache=1.0, ...)."""
    return sorted({float(v.split("=")[1]) for (impl, v) in data if impl == "gpu_tier_pool" and v.startswith("cache=")})


def run(data, impl, f):
    """Stages of one run; the CSV spells the same fraction differently (0 vs 0.0), so match by value."""
    for (i, v), stages in data.items():
        if i == impl and v.startswith("cache=") and float(v.split("=")[1]) == f:
            return stages
    raise KeyError((impl, f))


def has_run(data, impl, f):
    try:
        run(data, impl, f)
        return True
    except KeyError:
        return False


def err(points):
    """yerr for plt.errorbar from pooled points: distance from the median to the lowest and highest run median."""
    return [[p["median"] - p["lo"] for p in points], [p["hi"] - p["median"] for p in points]]


def load_hot(path):
    """fraction -> (in_sample, hold_out)"""
    rows = {}
    with open(path) as f:
        for line in f:
            m = re.match(r"\s*([0-9.]+)%\s+\d+\s+[0-9.]+\s+([0-9.]+)\s+([0-9.n/a]+)\s*$", line)
            if m:
                hold = float(m.group(3)) if m.group(3) != "n/a" else None
                rows[float(m.group(1)) / 100.0] = (float(m.group(2)), hold)
    return rows


def label(f):
    return f"{f * 100:g}%"


def dense_ms(stages):
    return stages["dense_bot"]["median"] + stages["interact_top"]["median"]


def fig_latency(configs, data, out_dir):
    fig, axes = plt.subplots(1, len(configs), figsize=(5.6 * len(configs), 4.2), sharey=False)
    if len(configs) == 1:
        axes = [axes]
    for ax, cfg in zip(axes, configs):
        d = data[cfg]
        fr = fractions(d)
        xs = list(range(len(fr)))
        series = (("gpu_tier_pool", C_POOL, "-", "pool (CPU pools cold rows)"),
                  ("gpu_tier_pool_overlap", C_POOL, "--", "pool, batches pipelined (--overlap)"),
                  ("gpu_tier_zerocopy", C_ZC, "-", "zero-copy, scalar loads"),
                  ("gpu_tier_zerocopy_wide", C_WIDE, "-", "zero-copy, wide loads (float4, 8 rows in flight)"))
        for impl, color, ls, name in series:
            keep = [(x, f) for x, f in zip(xs, fr) if has_run(d, impl, f)]
            if not keep:
                continue
            kx = [x for x, _ in keep]
            tot = [run(d, impl, f)["total"] for _, f in keep]
            if ls == "-":
                ax.fill_between(kx, [t["p10"] for t in tot], [t["p90"] for t in tot], color=color, alpha=0.18,
                                linewidth=0)
            ax.errorbar(kx, [t["median"] for t in tot], yerr=err(tot), marker="o" if ls == "-" else "s", color=color,
                        linestyle=ls, label=name, linewidth=2 if ls == "-" else 1.4, capsize=3, elinewidth=1,
                        markersize=5 if ls == "-" else 4)
        ref = d.get(("gpu_e2e", ""), {}).get("total")
        if ref:
            ax.axhline(ref["median"], color=C_REF, linestyle="--", linewidth=1)
            ax.text(xs[0], ref["median"], f"  all tables on GPU: {ref['median']:.2f} ms", color=C_REF, va="bottom",
                    fontsize=8)
        # crossover: first cache size where zero-copy (the wide kernel if this sweep has it) is at least as fast as pool
        zc_impl = "gpu_tier_zerocopy_wide" if any(has_run(d, "gpu_tier_zerocopy_wide", f) for f in fr) else "gpu_tier_zerocopy"
        cross = None
        for i, f in enumerate(fr):
            zc_med = run(d, zc_impl, f)["total"]["median"] if has_run(d, zc_impl, f) else None
            if zc_med is not None and zc_med <= run(d, "gpu_tier_pool", f)["total"]["median"]:
                cross = i
                break
        if cross is not None:
            ax.axvline(cross, color="#999999", linestyle=":", linewidth=1)
            ax.text(cross, 0.98, " wide zero-copy wins from here" if zc_impl.endswith("wide") else " zero-copy wins from here", fontsize=8, color="#555555", va="top",
                    transform=ax.get_xaxis_transform())
        ax.set_xticks(xs)
        ax.set_xticklabels([label(f) for f in fr])
        ax.set_xlabel("GPU cache size (share of all rows)")
        ax.set_ylabel("end-to-end ms per batch (B=2048)")
        ax.set_title(cfg)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=9, loc="upper center", ncol=min(len(labels), 3),
               bbox_to_anchor=(0.5, 0.99))
    fig.suptitle("Tiered embedding lookup, full model (median; band = p10 to p90 within a run; bars = min to max over runs)", y=1.12)
    fig.tight_layout()
    p = os.path.join(out_dir, "latency_vs_cache.png")
    fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return p


def fig_breakdown(configs, data, out_dir):
    fig, axes = plt.subplots(2, len(configs), figsize=(5.6 * len(configs), 7.2), sharex="col")
    if len(configs) == 1:
        axes = [[axes[0]], [axes[1]]]
    for ci, cfg in enumerate(configs):
        d = data[cfg]
        fr = fractions(d)
        xs = list(range(len(fr)))
        zc_impl, zc_name = (("gpu_tier_zerocopy_wide", "zero-copy (wide)")
                            if all(has_run(d, "gpu_tier_zerocopy_wide", f) for f in fr)
                            else ("gpu_tier_zerocopy", "zero-copy"))
        for ri, (impl, name) in enumerate((("gpu_tier_pool", "pool"), (zc_impl, zc_name))):
            ax = axes[ri][ci]
            stages = [run(d, impl, f) for f in fr]
            parts = []
            if impl == "gpu_tier_pool":
                parts.append(("cpu_gather", [s["cpu_gather"]["median"] for s in stages]))
            parts += [("h2d", [s["h2d"]["median"] for s in stages]),
                      ("lookup", [s["lookup"]["median"] for s in stages]),
                      ("dense", [dense_ms(s) for s in stages])]
            bottom = [0.0] * len(fr)
            for stage, vals in parts:
                ax.bar(xs, vals, bottom=bottom, color=STAGE_COLORS[stage], label=stage, width=0.7)
                bottom = [b + v for b, v in zip(bottom, vals)]
            ax.plot(xs, [s["total"]["median"] for s in stages], linestyle="none", marker="_", markersize=18,
                    markeredgewidth=2, color="black", label="measured total")
            ax.set_xticks(xs)
            ax.set_xticklabels([label(f) for f in fr])
            ax.set_title(f"{cfg}: {name}")
            ax.set_ylabel("median ms per batch")
            ax.grid(axis="y", alpha=0.25)
            ax.spines[["top", "right"]].set_visible(False)
            if ri == 1:
                ax.set_xlabel("GPU cache size (share of all rows)")
    axes[0][0].legend(frameon=False, fontsize=8, loc="upper right")
    fig.suptitle("Per-stage time. In pool the bottom MLP overlaps the CPU gather,\n"
                 "so the stack can exceed the measured total (black marker)", y=1.0)
    fig.tight_layout()
    p = os.path.join(out_dir, "stage_breakdown.png")
    fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return p


def fig_hit(configs, hot, out_dir):
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]
    for color, cfg in zip(colors, configs):
        rows = hot.get(cfg)
        if not rows:
            continue
        fs = sorted(rows)
        ax.plot([f * 100 for f in fs], [rows[f][1] for f in fs], marker="o", color=color, linewidth=2,
                label=f"{cfg} hold-out")
        ax.plot([f * 100 for f in fs], [rows[f][0] for f in fs], linestyle="--", color=color, linewidth=1,
                label=f"{cfg} in-sample")
    ax.set_xlabel("GPU cache size (share of all rows, %)")
    ax.set_ylabel("share of lookups served from the GPU cache")
    ax.set_ylim(0, 1.02)
    ax.set_title("Hot-row cache hit rate")
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    p = os.path.join(out_dir, "hit_rate.png")
    fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return p


def main():
    res = sys.argv[1] if len(sys.argv) > 1 else "results/gpu_e2e"
    out = sys.argv[2] if len(sys.argv) > 2 else "results/plots"
    os.makedirs(out, exist_ok=True)
    paths = sorted(glob.glob(os.path.join(res, "sweep_*.csv")))
    if not paths:
        raise SystemExit(f"no sweep_*.csv in {res}")
    configs = [os.path.basename(p)[len("sweep_"):-len(".csv")] for p in paths]
    data = {c: load_sweep(sweep_files(res, c)) for c in configs}
    for c in configs:
        print(f"{c}: {len(sweep_files(res, c))} run file(s)")
    hot = {}
    for c in configs:
        hp = os.path.join(res, f"hot_profile_{c}.txt")
        if os.path.exists(hp):
            hot[c] = load_hot(hp)
    written = [fig_latency(configs, data, out), fig_breakdown(configs, data, out)]
    if hot:
        written.append(fig_hit(configs, hot, out))
    for p in written:
        print("wrote", p)


if __name__ == "__main__":
    main()
