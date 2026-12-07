#!/usr/bin/env python3
"""Build the pool vs zero-copy comparison table from the runs of scripts/ghc/phase1_eval.sh.

    python3 scripts/ghc/phase1_summary.py <OUT dir> "<fractions>"

Reads <OUT>/sweep/<config>/results.csv and the per-run logs (pool_<f>.log, zc_<f>.log). Prints markdown.

Repeat runs (results/gpu_e2e/wide/runs/sweep_<config>_r<N>.csv):
    python3 scripts/ghc/phase1_summary.py --runs results/gpu_e2e/wide/runs
prints one table per config with the total ms per batch of pool, pool --overlap, scalar zero-copy and wide zero-copy as
median over the runs [lowest-highest run median], and which side is faster (pool vs wide, overlap vs wide). Optional
second argument: "<fractions>" to restrict the rows (default: every cache size in the files).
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


def runs_main(run_dir, fracs):
    import glob
    from statistics import median

    files = {}
    for p in sorted(glob.glob(os.path.join(run_dir, "sweep_*_r*.csv"))):
        m = re.match(r"sweep_(.+)_r(\d+)\.csv$", os.path.basename(p))
        if m:
            files.setdefault(m.group(1), []).append(p)
    if not files:
        print(f"no sweep_<config>_r<N>.csv in {run_dir}")
        return 1
    print("# Repeat runs: pool vs zero-copy (scalar and wide)\n")
    for cfg, paths in sorted(files.items()):
        res = [medians(p) for p in paths]
        found = sorted({float(v.split("=")[1]) for r in res for (i, v) in r if i == "gpu_tier_pool" and v.startswith("cache=")})
        want = [float(f) for f in fracs] if fracs else found
        e2e = [r.get(("gpu_e2e", ""), {}).get("total") for r in res]
        e2e = [x for x in e2e if x is not None]
        print(f"## {cfg} ({len(paths)} runs)\n")
        if e2e:
            print(f"All-resident `gpu_e2e` total: {median(e2e):.2f} ms.\n")
        print("End-to-end ms per batch, median over runs [lowest-highest run median].\n")
        print("| cache | pool | pool overlap | zc scalar | zc wide | faster (pool vs wide) | faster (overlap vs wide) |")
        print("|---:|---:|---:|---:|---:|:--|:--|")

        def point(impl, f):
            vals = []
            for r in res:
                for (i, v), st in r.items():
                    if i == impl and v.startswith("cache=") and float(v.split("=")[1]) == f and "total" in st:
                        vals.append(st["total"])
            return vals

        def cell(vals):
            if not vals:
                return "-"
            if len(vals) == 1:
                return f"{vals[0]:.2f}"
            return f"{median(vals):.2f} [{min(vals):.2f}-{max(vals):.2f}]"

        def versus(a, b, name="pool"):
            if not a or not b:
                return "-"
            ma, mb = median(a), median(b)
            return f"{name} {mb / ma:.2f}x" if ma < mb else f"zero-copy {ma / mb:.2f}x"

        for f in want:
            pool, ov = point("gpu_tier_pool", f), point("gpu_tier_pool_overlap", f)
            zc, zw = point("gpu_tier_zerocopy", f), point("gpu_tier_zerocopy_wide", f)
            print(f"| {f * 100:g}% | {cell(pool)} | {cell(ov)} | {cell(zc)} | {cell(zw)} | {versus(pool, zw or zc)} | "
                  f"{versus(ov, zw or zc, 'overlap')} |")
        print()
    print("Notes: the bracket is the lowest and highest of the per-run medians (each run is the median of 50 batches after 5 warm-up "
          "batches). `faster` names the winner and by how much; the ratio uses the medians over runs. The hot list is ranked on the "
          "first half of the trace and timing uses the second half.")
    return 0


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--runs":
        return runs_main(sys.argv[2], sys.argv[3].split() if len(sys.argv) > 3 else [])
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
              "zc PCIe MB | zc GB/s | zc wide ms | faster | faster vs overlap |")
        print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:--|:--|")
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
            pt, zt, wt, ot = pool.get("total"), zc.get("total"), zw.get("total"), ov.get("total")

            def versus(pool_ms, zero_ms):
                if not pool_ms or not zero_ms:
                    return "-"
                return f"pool {zero_ms / pool_ms:.2f}x" if pool_ms < zero_ms else f"zero-copy {pool_ms / zero_ms:.2f}x"

            # The wide kernel is the better zero-copy path; fall back to the scalar one for runs that have no wide rows
            zbest = wt or zt
            faster = versus(pt, zbest)
            faster_ov = versus(ot, zbest)
            print(f"| {float(f) * 100:g}% | {hit[0] if hit else '-'} | {fmt(pt)} | {fmt(pool.get('cpu_gather'))} | "
                  f"{fmt(pool.get('h2d'))} | {fmt(pool.get('lookup'))} | {fmt(dense_ms(pool))} | "
                  f"{fmt(ov.get('total'))} | {pcie[0] if pcie else '-'} | {pcie[1] if pcie else '-'} | {fmt(zt)} | {fmt(zc.get('lookup'))} | "
                  f"{fmt(dense_ms(zc))} | "
                  f"{zrate[0] if zrate else '-'} | {zrate[1] if zrate else '-'} | {fmt(zw.get('total'))} | {faster} | {faster_ov} |")
        print()
        print("Notes: `zc wide ms` is gpu_tier_zerocopy --wide (float4 loads, 8 lookups in flight); the other `zc` columns are the scalar kernel. `faster` compares serial pool with the wide kernel (the scalar kernel when a run has no wide row); `faster vs overlap` compares pool --overlap with it. `pool overlap ms` is the steady-state time per batch with batches pipelined (gpu_tier_pool --overlap); the other totals are per-batch latency with no pipelining. The pool dense column includes the bottom MLP, which overlaps with the CPU gather, so it is not additive with cpu_gather. Times are medians per batch over 50 batches after 5 warm-up batches. `pool H2D payload MB` is what "
              "is calculated from copy sizes (hot slots, offsets and one partial sum per bag); `cold rows as raw MB` is the "
              "logical cold-vector payload, excluding metadata and cache effects, not measured bus traffic. The hot list is ranked on the first half of the trace; "
              "sweeps run with HOLDOUT_FRAC=0.5 time only the second half, so hit rates are hold-out rates (older runs "
              "cycled through all batches and were slightly optimistic).\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
