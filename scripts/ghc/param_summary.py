#!/usr/bin/env python3
"""Summarise scripts/ghc/param_sweep.sh: one table per axis, one row per variant and cache fraction.

    python3 scripts/ghc/param_summary.py <out_dir> "<fractions>"

Reads <out_dir>/<variant>/results.csv and pool_<f>.log (for the hit rate). Totals are the median end-to-end ms per
batch; "pool overlap" is the steady-state time per batch with batches pipelined; "all-GPU" is gpu_e2e.
"""

import csv
import os
import re
import sys

AXES = (("skew", "skew_a", "zipf_alpha"), ("pooling", "pool_L", "pooling factor L"),
        ("batch", "batch_B", "batch size B"), ("mlp", "mlp_W", "MLP width W"))
IMPLS = ("gpu_tier_pool", "gpu_tier_pool_overlap", "gpu_tier_zerocopy")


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


def main():
    out, fracs = sys.argv[1], sys.argv[2].split()
    for axis, prefix, label in AXES:
        names = [n for n in os.listdir(out) if n.startswith(prefix) and os.path.exists(os.path.join(out, n, "results.csv"))]
        if not names:
            continue
        names.sort(key=lambda n: float(n[len(prefix):]))
        print(f"## {axis}: {label}\n")
        print(f"| {label} | cache | hit rate | pool ms | pool overlap ms | zero-copy ms | faster (serial) | all-GPU ms |")
        print("|---:|---:|---:|---:|---:|---:|:--|---:|")
        for n in names:
            d = os.path.join(out, n)
            tot = load(os.path.join(d, "results.csv"))
            e2e = tot.get(("gpu_e2e", ""))
            for f in fracs:
                p, o, z = (get(tot, i, float(f)) for i in IMPLS)
                if p is not None and z is not None:
                    win = f"pool {z / p:.2f}x" if p <= z else f"zero-copy {p / z:.2f}x"
                else:
                    win = "-"
                print(f"| {n[len(prefix):]} | {float(f) * 100:g}% | {hit(d, f)} | {fmt(p)} | {fmt(o)} | {fmt(z)} | {win} | {fmt(e2e)} |")
        print()
    print("Medians per batch over the hold-out batches (HOLDOUT_FRAC=0.5), one run per point. 'faster' compares serial pool with zero-copy.")


if __name__ == "__main__":
    main()
