#!/usr/bin/env python3
"""Summarise scripts/ghc/param_sweep.sh: one table per axis, one row per variant and cache fraction.

    python3 scripts/ghc/param_summary.py <out_dir> "<fractions>"
    python3 scripts/ghc/param_summary.py --runs <dir with r1/ r2/ ...> "<fractions>"

Reads <out_dir>/<variant>/results.csv and pool_<f>.log (for the hit rate). Totals are the median end-to-end ms per
batch; "pool overlap" is the steady-state time per batch with batches pipelined; "all-GPU" is gpu_e2e. "zero-copy wide" is
gpu_tier_zerocopy --wide; "faster" compares pool with it (with the scalar kernel for runs that have no wide row).

--runs: <dir>/r<N>/sweep_<variant>.csv and hot_profile_<variant>.txt (the REPO_OUT of each run of param_sweep.sh) are
pooled; every time is the median over runs with [lowest-highest run median], the hit rate is from the hold-out column of
the hot profile of the first run.
"""

import csv
import os
import re
import sys

AXES = (("skew", "skew_a", "zipf_alpha"), ("pooling", "pool_L", "pooling factor L"),
        ("batch", "batch_B", "batch size B"), ("mlp", "mlp_W", "MLP width W"))
IMPLS = ("gpu_tier_pool", "gpu_tier_pool_overlap", "gpu_tier_zerocopy", "gpu_tier_zerocopy_wide")


def load(path):
    out = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            if r["stage"] == "total":
                out[(r["impl"], r["variant"])] = float(r["median_ms"])
    return out


def get(tot, impl, frac):
    for (i, v), ms in tot.items():
        if i == impl and v.startswith("cache=") and abs(float(v.split("=")[1]) - frac) < 1e-9:
            return ms
    return None


def fmt(x):
    return "-" if x is None else f"{x:.2f}"


def hit(d, f):
    try:
        m = re.search(r"hit rate ([0-9.]+)", open(os.path.join(d, f"pool_{f}.log")).read())
        return m.group(1) if m else "-"
    except OSError:
        return "-"


def runs_main(base, fracs):
    import glob
    from statistics import median

    rdirs = sorted(d for d in glob.glob(os.path.join(base, "r*")) if os.path.isdir(d))
    if not rdirs:
        print(f"no r<N> directories in {base}")
        return 1
    print(f"Pooled {len(rdirs)} runs: {', '.join(os.path.basename(d) for d in rdirs)}\n")

    def cell(vals):
        if not vals:
            return "-"
        return f"{vals[0]:.2f}" if len(vals) == 1 else f"{median(vals):.2f} [{min(vals):.2f}-{max(vals):.2f}]"

    for axis, prefix, label in AXES:
        names = sorted({os.path.basename(p)[len("sweep_"):-len(".csv")] for d in rdirs
                        for p in glob.glob(os.path.join(d, f"sweep_{prefix}*.csv"))},
                       key=lambda n: float(n[len(prefix):]))
        if not names:
            continue
        print(f"## {axis}: {label}\n")
        print(f"| {label} | cache | hit rate | pool ms | pool overlap ms | zero-copy ms | zero-copy wide ms | "
              "faster (pool vs wide) | faster (overlap vs wide) | all-GPU ms |")
        print("|---:|---:|---:|---:|---:|---:|---:|:--|:--|---:|")
        for n in names:
            tots = [load(p) for p in (os.path.join(d, f"sweep_{n}.csv") for d in rdirs) if os.path.exists(p)]
            hit_rate = {}
            for d in rdirs:
                hp = os.path.join(d, f"hot_profile_{n}.txt")
                if os.path.exists(hp):
                    for line in open(hp):
                        m = re.match(r"\s*([0-9.]+)%\s+\d+\s+[0-9.]+\s+[0-9.]+\s+([0-9.]+)\s*$", line)
                        if m:
                            hit_rate.setdefault(float(m.group(1)) / 100.0, m.group(2))
                    break
            e2e = [t[("gpu_e2e", "")] for t in tots if ("gpu_e2e", "") in t]
            for f in fracs:
                v = {i: [x for x in (get(t, i, float(f)) for t in tots) if x is not None] for i in IMPLS}
                z = v["gpu_tier_zerocopy_wide"] or v["gpu_tier_zerocopy"]

                def vs(a, name):
                    if not a or not z:
                        return "-"
                    ma, mz = median(a), median(z)
                    return f"{name} {mz / ma:.2f}x" if ma <= mz else f"zero-copy {ma / mz:.2f}x"

                print(f"| {n[len(prefix):]} | {float(f) * 100:g}% | {hit_rate.get(float(f), '-')} | "
                      f"{cell(v['gpu_tier_pool'])} | {cell(v['gpu_tier_pool_overlap'])} | {cell(v['gpu_tier_zerocopy'])} | "
                      f"{cell(v['gpu_tier_zerocopy_wide'])} | {vs(v['gpu_tier_pool'], 'pool')} | "
                      f"{vs(v['gpu_tier_pool_overlap'], 'overlap')} | {cell(e2e)} |")
        print()
    print("Medians per batch over the hold-out batches (HOLDOUT_FRAC=0.5); brackets are the lowest and highest run median.")
    return 0


def main():
    if sys.argv[1] == "--runs":
        return runs_main(sys.argv[2], sys.argv[3].split())
    out, fracs = sys.argv[1], sys.argv[2].split()
    for axis, prefix, label in AXES:
        names = [n for n in os.listdir(out) if n.startswith(prefix) and os.path.exists(os.path.join(out, n, "results.csv"))]
        if not names:
            continue
        names.sort(key=lambda n: float(n[len(prefix):]))
        print(f"## {axis}: {label}\n")
        print(f"| {label} | cache | hit rate | pool ms | pool overlap ms | zero-copy ms | zero-copy wide ms | faster (serial) | all-GPU ms |")
        print("|---:|---:|---:|---:|---:|---:|---:|:--|---:|")
        for n in names:
            d = os.path.join(out, n)
            tot = load(os.path.join(d, "results.csv"))
            e2e = tot.get(("gpu_e2e", ""))
            for f in fracs:
                p, o, zs, zw = (get(tot, i, float(f)) for i in IMPLS)
                z = zw if zw is not None else zs
                if p is not None and z is not None:
                    win = f"pool {z / p:.2f}x" if p <= z else f"zero-copy {p / z:.2f}x"
                else:
                    win = "-"
                print(f"| {n[len(prefix):]} | {float(f) * 100:g}% | {hit(d, f)} | {fmt(p)} | {fmt(o)} | {fmt(zs)} | {fmt(zw)} | {win} | {fmt(e2e)} |")
        print()
    print("Medians per batch over the hold-out batches (HOLDOUT_FRAC=0.5), one run per point. 'faster' compares serial pool with wide zero-copy (scalar when there is no wide row).")


if __name__ == "__main__":
    sys.exit(main() or 0)
