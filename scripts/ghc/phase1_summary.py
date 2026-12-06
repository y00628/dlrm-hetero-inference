#!/usr/bin/env python3
"""Build the pool vs zero-copy comparison table from the runs of scripts/ghc/phase1_eval.sh.

    python3 scripts/ghc/phase1_summary.py <OUT dir> "<fractions>"

Reads <OUT>/sweep/<config>/results.csv and the per-run logs (pool_<f>.log, zc_<f>.log). Prints markdown.
Standard library only.
"""

import csv
import os
import re
import sys


def medians(csv_path):
    """(impl, variant) -> {stage: median_ms}"""
    out = {}
    if not os.path.exists(csv_path):
        return out
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            out.setdefault((row["impl"], row.get("variant", "")), {})[row["stage"]] = float(row["median_ms"])
    return out


def grep(path, pattern):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        m = re.search(pattern, f.read())
    return m.groups() if m else None


def dense_ms(stages):
    """dense_bot + interact_top, or None if the run has no dense stage."""
    if "dense_bot" not in stages or "interact_top" not in stages:
        return None
    return stages["dense_bot"] + stages["interact_top"]


def fmt(x, nd=2):
    return "-" if x is None else f"{x:.{nd}f}"


def main():
    out_dir = sys.argv[1]
    fracs = sys.argv[2].split() if len(sys.argv) > 2 else []
    sweep = os.path.join(out_dir, "sweep")
    if not os.path.isdir(sweep):
        print("no sweep results found")
        return 1

    print("# Phase 1 results: pool vs zero-copy\n")
    link = os.path.join(out_dir, "pcie_link.txt")
    if os.path.exists(link):
        print("PCIe link: " + " | ".join(l.strip() for l in open(link).read().strip().splitlines()[1:]) + "\n")

    for tag in sorted(os.listdir(sweep)):
        d = os.path.join(sweep, tag)
        res = medians(os.path.join(d, "results.csv"))
        single = res.get(("gpu_single", ""), {})
        e2e = res.get(("gpu_e2e", ""), {})
        print(f"## {tag}\n")
        if single:
            print(f"All-resident `gpu_single`: lookup {fmt(single.get('lookup'))} ms, total {fmt(single.get('total'))} ms "
                  f"per batch (embedding stage only; total includes the id copy).\n")
        if e2e:
            print(f"All-resident `gpu_e2e` (full model): total {fmt(e2e.get('total'))} ms = h2d {fmt(e2e.get('h2d'))} + "
                  f"lookup {fmt(e2e.get('lookup'))} + dense_bot {fmt(e2e.get('dense_bot'))} + "
                  f"interact_top {fmt(e2e.get('interact_top'))}.\n")
        print("Totals below are end-to-end (embedding + dense stage).\n")
        print("| cache | hit rate | pool total ms | pool cpu_gather | pool h2d | pool lookup | pool dense ms | "
              "pool overlap ms | pool H2D payload MB | cold rows as raw MB | zc total ms | zc lookup ms | zc dense ms | "
              "zc PCIe MB | zc GB/s | zc wide ms | faster |")
        print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:--|")
        for f in fracs:
            pool = res.get(("gpu_tier_pool", f"cache={f}"), {})
            zc = res.get(("gpu_tier_zerocopy", f"cache={f}"), {})
            ov = res.get(("gpu_tier_pool_overlap", f"cache={f}"), {})
            zw = res.get(("gpu_tier_zerocopy_wide", f"cache={f}"), {})
            hit = grep(os.path.join(d, f"pool_{f}.log"), r"hit rate ([0-9.]+)")
            pcie = grep(os.path.join(d, f"pool_{f}.log"), r"PCIe per batch: ([0-9.]+) MB sent \(cold rows unpooled would be ([0-9.]+) MB\)")
            if not pcie:  # New explicit payload labels; retain compatibility with old logs.
                total = grep(os.path.join(d, f"pool_{f}.log"), r"H2D payload per batch: ([0-9.]+) MB total")
                cold = grep(os.path.join(d, f"pool_{f}.log"), r"Unpooled cold-vector payload per batch: ([0-9.]+) MB")
                pcie = (total[0], cold[0]) if total and cold else None
            zrate = grep(os.path.join(d, f"zc_{f}.log"), r"zero-copy reads per batch: ([0-9.]+) MB; effective rate ([0-9.]+) GB/s")
            pt, zt = pool.get("total"), zc.get("total")
            faster = "-"
            if pt and zt:
                faster = f"pool {zt / pt:.2f}x" if pt < zt else f"zero-copy {pt / zt:.2f}x"
            print(f"| {float(f) * 100:g}% | {hit[0] if hit else '-'} | {fmt(pt)} | {fmt(pool.get('cpu_gather'))} | "
                  f"{fmt(pool.get('h2d'))} | {fmt(pool.get('lookup'))} | {fmt(dense_ms(pool))} | "
                  f"{fmt(ov.get('total'))} | {pcie[0] if pcie else '-'} | {pcie[1] if pcie else '-'} | {fmt(zt)} | {fmt(zc.get('lookup'))} | "
                  f"{fmt(dense_ms(zc))} | "
                  f"{zrate[0] if zrate else '-'} | {zrate[1] if zrate else '-'} | {fmt(zw.get('total'))} | {faster} |")
        print()
        print("Notes: `zc wide ms` is gpu_tier_zerocopy --wide (float4 loads, 8 lookups in flight); the `zc` columns are the scalar kernel. `pool overlap ms` is the steady-state time per batch with batches pipelined (gpu_tier_pool --overlap); the other totals are per-batch latency with no pipelining. The pool dense column includes the bottom MLP, which overlaps with the CPU gather, so it is not additive with cpu_gather. Times are medians per batch over 50 batches after 5 warm-up batches. `pool H2D payload MB` is what "
              "is calculated from copy sizes (hot slots, offsets and one partial sum per bag); `cold rows as raw MB` is the "
              "logical cold-vector payload, excluding metadata and cache effects, not measured bus traffic. The hot list is ranked on the first half of the trace; "
              "sweeps run with HOLDOUT_FRAC=0.5 time only the second half, so hit rates are hold-out rates (older runs "
              "cycled through all batches and were slightly optimistic).\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
