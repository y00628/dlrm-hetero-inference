#!/usr/bin/env python3
"""Q3 on Modal: spill to CPU memory (K=1 tiered) or to more GPUs (K>=2 sharded)? One model (`large`, 49.9 GB), B=16384,
Zipf alpha 0.5 / 0.8 / 1.0 / 1.2 / 1.5 / 2.0. Also Q2 (medium_fit) scaling from <modal>/mgpu/q2_pinned_rerun (same-host rerun with pinned gpu_e2e).

    python3 tools/plot_q3_modal.py [--modal results/modal] [--multi40 DIR] [--multi80 DIR] [--out results/modal/q3_figs]

Reads (written by scripts/modal/large.py and scripts/modal/mgpu.py):
    <modal>/<cfg>/sweep_<cfg>_r<n>.csv       K=1 tiered sweeps, cfg = large_a0.5_b16384, large_a0.8_b16384, large_b16384, large_a1.2_b16384
    <modal>/<cfg>/hot_profile_<cfg>.txt      hold-out hit rate per cache fraction
    --multi40 (default <modal>/mgpu/q3_40gb plus q3_40gb_hi_alpha for alpha 1.5/2.0) K=2,4 on A100-40GB: the same GPU model as the K=1 sweeps
    --multi80 (default <modal>/mgpu/q3_80gb, else <modal>/mgpu/q3) K=2,4,8 on A100-80GB: a different GPU model, drawn apart

Writes to --out:
    q3_summary.csv       every plotted number (median, min, max over the repeats, samples/s)
    q3_headline.png      best K=1 tiered vs K=2 and K=4 sharded (40GB only), per alpha, log y
    q3_tiered.png        the four K=1 tiered paths at a 35% cache vs alpha, with the hold-out hit rate
    q2_scaling.png, q2_summary.csv   medium_fit B=16384 table/row-wise vs K
    q3_scaling.png       table-wise and row-wise vs GPUs; 40GB (solid) and 80GB (dashed, includes K=8)
Points are medians over the repeats (min and max are in the summary CSVs; no error bars are drawn). Host speed differs about 2x between
Modal hosts (the h2d stage), so gaps below that are not meaningful; keep bench_pcie.txt with the runs.
"""
import argparse
import csv
import glob
import os
import re
import statistics as st
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

B = 16384
ALPHA_CFG = {"0.5": "large_a0.5_b16384", "0.8": "large_a0.8_b16384", "1.0": "large_b16384", "1.2": "large_a1.2_b16384",
             "1.5": "large_a1.5_b16384", "2.0": "large_a2.0_b16384"}
ALPHA_NUM = {"0.5": "0.5", "0.8": "0.8", "1": "1.0", "1.0": "1.0", "1.2": "1.2", "1.5": "1.5", "2": "2.0", "2.0": "2.0"}  # alpha column of the multi-GPU CSVs
TIER = {
    "gpu_tier_pool": "pool",
    "gpu_tier_pool_overlap": "pool + overlap",
    "gpu_tier_zerocopy": "zero-copy (scalar)",
    "gpu_tier_zerocopy_wide": "zero-copy (wide)",
}
COLORS = {"K=1 tiered (best)": "#c0392b", "K=2": "#2471a3", "K=4": "#1e8449", "K=8": "#7d3c98"}


def agg(vals):
    return st.median(vals), min(vals), max(vals), len(vals)


def load_tier(modal):
    """{(alpha, impl, variant): [total ms per repeat]}"""
    out = defaultdict(list)
    for a, cfg in ALPHA_CFG.items():
        for f in sorted(glob.glob(f"{modal}/{cfg}/sweep_{cfg}_r*.csv")):
            for r in csv.DictReader(open(f)):
                if r["stage"] == "total" and r["impl"] in TIER:
                    out[(a, r["impl"], r["variant"])].append(float(r["median_ms"]))
    return out


def load_hits(modal):
    """{(alpha, cache fraction string): hold-out hit rate}"""
    hits = {}
    for a, cfg in ALPHA_CFG.items():
        try:
            text = open(f"{modal}/{cfg}/hot_profile_{cfg}.txt").read()
        except OSError:
            continue
        for m in re.finditer(r"^\s*(\d+)%\s+\d+\s+[\d.]+\s+([\d.]+)\s+([\d.]+)\s*$", text, re.M):
            hits[(a, f"{int(m.group(1)) / 100:g}")] = float(m.group(3))
    return hits


def load_multi(dirs, prefix="large", batch=None):
    """{(alpha, mode, K): [total ms per repeat]}, mode is table or row; dirs is one dir or a list (merged)"""
    out = defaultdict(list)
    for d in [dirs] if isinstance(dirs, str) else dirs:
        for f in sorted(glob.glob(f"{d}/scaling_r*.csv")):
            for r in csv.DictReader(open(f)):
                if r["stage"] == "total" and r["config"].startswith(prefix) and r["impl"].startswith("mgpu") \
                        and (batch is None or int(r["B"]) == batch):
                    mode = "row" if "row" in r["impl"] else "table"
                    out[(ALPHA_NUM[r["alpha"]], mode, int(r["gpus"]))].append(float(r["median_ms"]))
    return out


def best_tiered(tier, a):
    """the (impl, variant) with the lowest median total at this alpha"""
    cands = [(st.median(v), k) for k, v in tier.items() if k[0] == a]
    return min(cands)[1] if cands else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modal", default="results/modal")
    ap.add_argument("--multi40")
    ap.add_argument("--multi80")
    ap.add_argument("--out")
    ap.add_argument("--batch", type=int, default=16384, choices=(2048, 16384),
                    help="2048: the report's batch size (configs large, large_a<alpha>; K=2,4 from mgpu/q3_b2048_40gb, no 80GB, no Q2 panel)")
    args = ap.parse_args()
    global B, ALPHA_CFG
    B = args.batch
    if B == 2048:
        ALPHA_CFG = {a: ("large" if a == "1.0" else f"large_a{a}") for a in ALPHA_CFG}
    if B == 2048:
        m40 = [args.multi40] if args.multi40 else [f"{args.modal}/mgpu/q3_b2048_40gb", f"{args.modal}/mgpu/q3_b2048_a1.0"]
        m80 = args.multi80 or f"{args.modal}/mgpu/none_b2048"  # no 80GB run at B=2048
    else:
        m40 = [args.multi40] if args.multi40 else [f"{args.modal}/mgpu/q3_40gb", f"{args.modal}/mgpu/q3_40gb_hi_alpha", f"{args.modal}/mgpu/q3_40gb_a0.8"]
        m80 = args.multi80 or (f"{args.modal}/mgpu/q3_80gb" if os.path.isdir(f"{args.modal}/mgpu/q3_80gb") else f"{args.modal}/mgpu/q3")
    out = args.out or f"{args.modal}/q3_figs" + ("_b2048" if B == 2048 else "")
    os.makedirs(out, exist_ok=True)

    tier, hits = load_tier(args.modal), load_hits(args.modal)
    multi = {"A100-40GB": load_multi(m40), "A100-80GB": load_multi(m80)}
    alphas = [a for a in ALPHA_CFG if any(k[0] == a for k in tier)]

    # ---- summary CSV
    rows = []
    for (a, impl, var), v in sorted(tier.items()):
        med, lo, hi, n = agg(v)
        rows.append(["A100-40GB", a, "tiered", TIER[impl], 1, var.replace("cache=", ""), med, lo, hi, n, B / med * 1000])
    for plat, mm in multi.items():
        for (a, mode, k), v in sorted(mm.items()):
            med, lo, hi, n = agg(v)
            rows.append([plat, a, "sharded", f"{mode}-wise", k, "", med, lo, hi, n, B / med * 1000])
    with open(f"{out}/q3_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["gpu", "alpha", "kind", "path", "K", "cache", "median_ms", "min_ms", "max_ms", "reps", "samples_per_s"])
        w.writerows(rows)

    def bar_err(v):
        med, lo, hi, _ = agg(v)
        return med, [[med - lo], [hi - med]]

    # ---- headline: best K=1 tiered vs K=2/K=4 (40GB)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    series = ["K=1 tiered (best)", "K=2", "K=4"]
    width = 0.26
    for si, s in enumerate(series):
        xs, ys, errs = [], [], [[], []]
        for ai, a in enumerate(alphas):
            if s == "K=1 tiered (best)":
                key = best_tiered(tier, a)
                v = tier.get(key) if key else None
            else:
                v = multi["A100-40GB"].get((a, "table", int(s[2])))
            if not v:
                continue
            med, e = bar_err(v)
            xs.append(ai + (si - 1) * width)
            ys.append(med)
            errs[0] += e[0]
            errs[1] += e[1]
        ax.bar(xs, ys, width, color=COLORS[s], label=s + (" (table-wise)" if s != "K=1 tiered (best)" else ""))
        for x, y in zip(xs, ys):
            ax.text(x + 0.02, y * 1.18, f"{y:.3g}", ha="center", va="bottom", fontsize=8)
    ax.set_yscale("log")
    ax.set_xticks(range(len(alphas)))
    ax.set_xticklabels([f"alpha={a}" for a in alphas])
    ax.set_ylabel("ms per batch (log scale, lower is better)")
    ax.set_title(f"large (49.9 GB), B={B}, A100-40GB on Modal: spill to CPU memory or to more GPUs?", fontsize=10)
    ax.legend()
    ax.grid(axis="y", alpha=0.3, which="both")
    fig.text(0.01, 0.01, "median of 3 repeats; K=1 best = lowest median over pool / overlap / zero-copy at cache 0.1 and 0.35", fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(f"{out}/q3_headline.png", dpi=150)
    plt.close(fig)

    # ---- K=1 tiered paths at a 35% cache vs alpha
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for impl, name in TIER.items():
        xs, ys, lo, hi = [], [], [], []
        for ai, a in enumerate(alphas):
            v = tier.get((a, impl, "cache=0.35"))
            if v:
                med, mn, mx, _ = agg(v)
                xs.append(ai)
                ys.append(med)
                lo.append(med - mn)
                hi.append(mx - med)
        ax.plot(xs, ys, marker="o", label=name)
    ax.set_yscale("log")
    ax.set_xticks(range(len(alphas)))
    ax.set_xticklabels([f"alpha={a}\nhit {hits[(a, '0.35')]:.2f}" if (a, "0.35") in hits else f"alpha={a}" for a in alphas])
    ax.set_ylabel("ms per batch (log scale)")
    ax.set_title("K=1 tiered, 35% GPU cache: which miss path wins (hold-out hit rate under each alpha)", fontsize=10)
    ax.legend()
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(f"{out}/q3_tiered.png", dpi=150)
    plt.close(fig)

    # ---- scaling vs GPUs, table-wise and row-wise
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    styles = {"A100-40GB": ("-", "o"), "A100-80GB": ("--", "s")}
    acol = dict(zip(ALPHA_CFG, ["#2471a3", "#d68910", "#1e8449", "#7d3c98", "#c0392b", "#566573"]))
    for ax, mode in zip(axs, ("table", "row")):
        for plat, (ls, mk) in styles.items():
            for a in alphas:
                ks = sorted(k for (aa, mo, k) in multi[plat] if aa == a and mo == mode)
                if not ks:
                    continue
                meds, lo, hi = [], [], []
                for k in ks:
                    med, mn, mx, _ = agg(multi[plat][(a, mode, k)])
                    meds.append(med)
                    lo.append(med - mn)
                    hi.append(mx - med)
                ax.plot(ks, meds, ls=ls, marker=mk, color=acol[a], label=f"{plat}, alpha={a}")
        ax.set_xscale("log", base=2)
        ax.set_xticks([2, 4, 8])
        ax.set_xticklabels(["2", "4", "8"])
        ax.set_ylim(0, None)
        ax.set_xlabel("GPUs (K)")
        ax.set_title(f"{mode}-wise sharding", fontsize=10)
        ax.grid(alpha=0.3, which="both")
    axs[0].set_ylabel("ms per batch")
    axs[1].legend(fontsize=6, ncol=1)
    fig.suptitle(f"large, B={B}: sharded scaling. Solid = A100-40GB (K=2,4), dashed = A100-80GB (K=2,4,8): different GPU, do not compare", fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{out}/q3_scaling.png", dpi=150)
    plt.close(fig)

    # ---- Q2: medium_fit (fits one GPU), B=16384, sharded scaling K=1,2,4 on A100-40GB
    q2 = load_multi(f"{args.modal}/mgpu/q2_pinned_rerun", prefix="medium_fit", batch=B) if B == 16384 else {}
    if q2:
        q2_alphas = sorted({k[0] for k in q2}, key=float)
        with open(f"{out}/q2_summary.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["alpha", "mode", "K", "median_ms", "min_ms", "max_ms", "reps", "samples_per_s"])
            for (a, mode, k), v in sorted(q2.items(), key=lambda kv: (float(kv[0][0]), kv[0][1], kv[0][2])):
                med, lo, hi, n = agg(v)
                w.writerow([a, mode, k, med, lo, hi, n, B / med * 1000])
        fig, axs = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
        qcol = dict(zip(["0.5", "1.0", "1.2"], ["#2471a3", "#1e8449", "#c0392b"]))
        for ax, mode in zip(axs, ("table", "row")):
            for a in q2_alphas:
                ks = sorted(k for (aa, mo, k) in q2 if aa == a and mo == mode)
                if not ks:
                    continue
                st_ = [agg(q2[(a, mode, k)]) for k in ks]
                ax.plot(ks, [x[0] for x in st_],
                            marker="o", color=qcol.get(a), label=f"alpha={a}")
            ax.set_xscale("log", base=2)
            ax.set_xticks([1, 2, 4])
            ax.set_xticklabels(["1", "2", "4"])
            ax.set_ylim(0, None)
            ax.set_xlabel("GPUs (K)")
            ax.set_title(f"{mode}-wise sharding", fontsize=10)
            ax.grid(alpha=0.3, which="both")
        axs[0].set_ylabel("ms per batch")
        axs[0].legend(fontsize=8)
        fig.suptitle("medium_fit, B=16384, A100-40GB on Modal: sharded scaling (K=1 is the single-GPU NCCL path, not gpu_e2e)", fontsize=9)
        fig.tight_layout()
        fig.savefig(f"{out}/q2_scaling.png", dpi=150)
        plt.close(fig)
        print(f"wrote {out}/q2_summary.csv and q2_scaling.png")

    # ---- print the headline numbers
    print(f"wrote {out}/q3_summary.csv ({len(rows)} rows) and 3 figures")
    for a in alphas:
        key = best_tiered(tier, a)
        k1 = st.median(tier[key])
        line = f"alpha={a}: best K=1 tiered {k1:.1f} ms ({TIER[key[1]]}, {key[2]})"
        for k in (2, 4):
            v = multi["A100-40GB"].get((a, "table", k))
            if v:
                line += f" | K={k} table-wise {st.median(v):.2f} ms ({k1 / st.median(v):.1f}x faster)"
        print(line)


if __name__ == "__main__":
    main()
