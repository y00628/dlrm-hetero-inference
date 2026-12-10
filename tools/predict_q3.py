#!/usr/bin/env python3
"""Q3 prediction model: when would K=1 tiering (zero-copy wide) beat sharding `large` over K GPUs?

    python3 tools/predict_q3.py [--modal results/modal] [--gather-bw 5.77]

Model, per Zipf alpha (hit = hold-out hit rate of the 35% GPU cache, from hot_profile):
    lookup_ms  = miss_bytes / BW_gather  +  hit_bytes / BW_vram_gather          (BW in GB/s; bytes / 1e6 = ms at GB/s)
    T_tier     = h2d + dense_bot + interact_top  +  lookup_ms                   (the first three are measured at that alpha)
    T_floor    = h2d + dense_bot + interact_top only (lookups free): a lower bound on any K=1 tiered path at that alpha
    crossover  = hit rate at which T_tier == measured K-GPU table-wise time (None if even a 100% hit rate stays above it)
Inputs: B*M*L lookups of 256 B rows (D=64 fp32); BW_gather = random wide zero-copy gather over the 49 GB host table (bench_gather,
5.77 GB/s fast host, 5.67 slow host); BW_vram_gather = random wide VRAM gather (bench_gather, ~800 GB/s).
Writes <modal>/q3_figs/q3_prediction.csv and q3_prediction.png. Hit rates under different alphas come from the same trace generator,
so this checks the model against the measured K=1 wide zero-copy runs before using it to extrapolate.
"""
import argparse
import csv
import glob
import os
import statistics as st
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(__file__))
import plot_q3_modal as P  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

LOOKUPS = 16384 * 26 * 32  # B * tables * pooling factor
ROW_BYTES = 64 * 4
BW_VRAM = 800.0


def stage_medians(modal, a, impl="gpu_tier_zerocopy_wide", var="cache=0.35"):
    cfg = P.ALPHA_CFG[a]
    d = defaultdict(list)
    for f in glob.glob(f"{modal}/{cfg}/sweep_{cfg}_r*.csv"):
        for r in csv.DictReader(open(f)):
            if r["impl"] == impl and r["variant"] == var:
                d[r["stage"]].append(float(r["median_ms"]))
    return {k: st.median(v) for k, v in d.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modal", default="results/modal")
    ap.add_argument("--gather-bw", type=float, default=5.77)
    args = ap.parse_args()
    hits = P.load_hits(args.modal)
    shard = P.load_multi([f"{args.modal}/mgpu/q3_40gb", f"{args.modal}/mgpu/q3_40gb_hi_alpha", f"{args.modal}/mgpu/q3_40gb_a0.8"])
    total_gb = LOOKUPS * ROW_BYTES / 1e9

    rows = []
    print(f"{LOOKUPS / 1e6:.1f}M lookups/batch = {total_gb:.2f} GB of rows; BW_gather {args.gather_bw} GB/s, VRAM {BW_VRAM:.0f} GB/s")
    print(f"{'alpha':>5} {'hit':>6} {'pred':>8} {'meas':>8} {'err':>6} {'floor':>7} {'K=2':>6} {'K=4':>6} {'x-over hit K2':>14}")
    for a in P.ALPHA_CFG:
        s = stage_medians(args.modal, a)
        if (a, "0.35") not in hits or "total" not in s:
            continue
        h = hits[(a, "0.35")]
        over = s["h2d"] + s["dense_bot"] + s["interact_top"]

        def tier(hh):
            return over + total_gb * 1e3 * ((1 - hh) / args.gather_bw + hh / BW_VRAM)

        pred, meas, floor = tier(h), s["total"], over
        k2, k4 = (st.median(shard[(a, "table", k)]) if (a, "table", k) in shard else None for k in (2, 4))
        xo = None
        if k2 and tier(1.0) < k2:
            xo = 1 - (k2 - over - total_gb * 1e3 / BW_VRAM) / (total_gb * 1e3 * (1 / args.gather_bw - 1 / BW_VRAM))
        rows.append([a, h, over, pred, meas, floor, k2, k4, xo])
        print(f"{a:>5} {h:6.3f} {pred:8.1f} {meas:8.1f} {100 * (pred - meas) / meas:+5.0f}% {floor:7.1f} "
              f"{k2 or float('nan'):6.2f} {k4 or float('nan'):6.2f} {('%.4f' % xo) if xo is not None else 'none':>14}")

    out = f"{args.modal}/q3_figs"
    os.makedirs(out, exist_ok=True)
    with open(f"{out}/q3_prediction.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["alpha", "holdout_hit_35pct", "overhead_ms", "pred_tier_ms", "meas_tier_ms", "floor_hit1_ms", "k2_table_ms", "k4_table_ms", "crossover_hit"])
        w.writerows(rows)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    xs = range(len(rows))
    ax.plot(xs, [r[3] for r in rows], "o--", color="#c0392b", label="K=1 wide zero-copy, model")
    ax.plot(xs, [r[4] for r in rows], "o-", color="#c0392b", label="K=1 wide zero-copy, measured")
    ax.plot(xs, [r[5] for r in rows], ":", color="#7f8c8d", label="K=1 floor (h2d + dense only, lookups free)")
    ax.plot(xs, [r[6] for r in rows if r[6]], "s-", color="#2471a3", label="K=2 table-wise, measured") if all(r[6] for r in rows) else None
    ax.plot(xs, [r[7] for r in rows if r[7]], "s-", color="#1e8449", label="K=4 table-wise, measured") if all(r[7] for r in rows) else None
    ax.set_yscale("log")
    ax.set_xticks(list(xs))
    ax.set_xticklabels([f"alpha={r[0]}\nhit {r[1]:.2f}" for r in rows])
    ax.set_ylabel("ms per batch (log)")
    ax.set_title("Q3 model: tiering cost = fixed stages + misses / gather bandwidth; fixed stages alone sit near K=2", fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(f"{out}/q3_prediction.png", dpi=150)
    print(f"wrote {out}/q3_prediction.csv and q3_prediction.png")


if __name__ == "__main__":
    main()
