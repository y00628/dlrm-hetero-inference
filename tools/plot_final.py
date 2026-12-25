#!/usr/bin/env python3
"""Final-report figures that tools/plot_scaling.py and tools/plot_results.py do not draw.

  python3 tools/plot_final.py scaling <dir> [out_dir] [--r 2=10.6,4=7.7,8=6.4]
  python3 tools/plot_final.py q3 --tier <dir> --scaling <dir> [--baseline csv] [--config large] [--cache 0.35] [out_dir]

scaling   <dir> is a scripts/ncsa/mgpu_final.sbatch output directory (scaling_r*.csv, lsweep_r*.csv, run.log, and
          bench_alltoall.txt if present). Writes to out_dir (default <dir>):
            q2_scaling.png      embedding-stage and total speedup vs GPUs, table-wise (overlapped), with the ideal line
            q2_sharding.png     table-wise vs row-wise: total and embedding-stage time per config and K
            q2_balance.png      table-wise vs row-wise: max/mean per-rank lookup time and exchange MB per batch (from run.log)
            q2_overlap.png      --serial time / overlapped time vs GPUs (how much the two-stream overlap hides)
            q2_lsweep.png       speedup vs pooling factor L at K = 4, 8 with two models: the latency model
                                (alpha + S/beta all-to-all, see latency_model) and the peak-bandwidth K / (1 + (K-1)/K * r/L)
            q2_summary.txt      the numbers behind the figures
          The embedding stage needs the "embedding" rows that mgpu_table_nccl writes since commit 14afed1; older CSVs
          do not have them and those panels are skipped. Both models read bench_alltoall.txt (or --a2a); the
          peak-bandwidth one needs r = gather GB/s / all-to-all busbw GB/s per K;
          it is read from bench_alltoall.txt (scripts/ncsa/bench_alltoall.sbatch) or given with --r.
q3        One large dataset, x = number of GPUs. K=1: the tiered paths from scripts/ncsa/large_tier.sbatch at one cache
          fraction, plus the PyTorch baseline with its tables in host memory; K>=2: all-resident sharding (table-wise
          and row-wise) from mgpu_final.sbatch. Left panel total samples/s, right panel samples/s per GPU. Writes
          q3_throughput.png and q3_summary.txt. This is an analysis of two existing sets of runs, not a new experiment.
Each point is the median over repeat files; error bars span the lowest to the highest repeat. Needs matplotlib.
"""
import argparse
import csv
import glob
import math
import os
import re
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TABLE, ROW = "mgpu_table_nccl", "mgpu_row_nccl"
TIER = [  # impl, label, colour
    ("gpu_tier_pool", "pool", "#0072B2"),
    ("gpu_tier_pool_overlap", "pool overlap", "#56B4E9"),
    ("gpu_tier_zerocopy_wide", "zero-copy wide", "#009E73"),
    ("gpu_tier_zerocopy", "zero-copy scalar", "#D55E00"),
]
C_TABLE, C_ROW, C_BASE = "#E69F00", "#CC79A7", "#555555"


# ------------------------------------------------------------------ reading
def load(paths):
    """data[(impl, variant, config, gpus, stage)] = [median_ms of each file]; batch[config] = global B"""
    data = defaultdict(list)
    batch = {}
    for path in paths:
        with open(path) as f:
            for r in csv.DictReader(f):
                data[(r["impl"], r["variant"], r["config"], int(r["gpus"]), r["stage"])].append(float(r["median_ms"]))
                batch[r["config"]] = int(r["B"])
    return data, batch


def med(v):
    s = sorted(v)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def err(v):
    m = med(v)
    return [[m - min(v)], [max(v) - m]]


def files(d, pattern):
    return sorted(glob.glob(os.path.join(d, pattern)))


def save(fig, out, name):
    p = os.path.join(out, name)
    fig.tight_layout()
    fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", p)


def pow2_axis(ax, ks):
    ax.set_xscale("log", base=2)
    ax.set_xticks(ks)
    ax.set_xticklabels(ks)


def parse_r(a2a_path, override):
    """r per K = (A100 gather GB/s) / (all-to-all peak busbw GB/s at K)"""
    r = {}
    if a2a_path and os.path.exists(a2a_path):
        text = open(a2a_path).read()
        g = re.search(r"^gather bandwidth: ([\d.]+) GB/s", text, re.M)
        if g:
            for k, bw in re.findall(r"K=(\d+) peak busbw ([\d.]+) GB/s", text):
                r[int(k)] = float(g.group(1)) / float(bw)
    for kv in (override or "").split(","):
        if "=" in kv:
            k, v = kv.split("=")
            r[int(k)] = float(v)
    return r


def fit_alltoall(a2a_path, max_bytes=16 << 20):
    """{K: (alpha_ms, beta_bytes_per_ms)} from t(S) = alpha + S / beta, S = bytes per peer, fit to bench_alltoall.txt.
    Least squares on relative error; sizes above max_bytes are left out (the engine never sends them)."""
    fits = {}
    if not (a2a_path and os.path.exists(a2a_path)):
        return fits
    for block in re.split(r"(?=bench_alltoall: K=)", open(a2a_path).read()):
        m = re.match(r"bench_alltoall: K=(\d+)", block)
        rows = [(int(b), float(t)) for b, t in re.findall(r"^\s+(\d+)\s+([\d.]+)\s+[\d.]+\s+[\d.]+$", block, re.M)]
        rows = [(b, t) for b, t in rows if b <= max_bytes]
        if not m or len(rows) < 2:
            continue
        # solve alpha * (1/t) + (1/beta) * (S/t) = 1
        x, y = [1 / t for _, t in rows], [b / t for b, t in rows]
        xx, xy, yy = sum(v * v for v in x), sum(u * v for u, v in zip(x, y)), sum(v * v for v in y)
        det = xx * yy - xy * xy
        alpha = (sum(x) * yy - sum(y) * xy) / det
        inv_beta = (sum(y) * xx - sum(x) * xy) / det
        fits[int(m.group(1))] = (alpha, 1 / inv_beta)
    return fits


def linear_fit(xs, ys):
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return my - slope * mx, slope


def latency_model(ldata, ls, fits, num_tables):
    """predicted embedding-stage speedup(K, L) for the pooling-factor sweep. Calibrated only on the 1-GPU rows of the
    sweep and on bench_alltoall, never on the multi-GPU runs it predicts:
        T1(L) = lookup(L)   + unpack
        TK(L) = lookup(L/K) + alpha_K + S / beta_K + unpack
    lookup(L) is a line through the 1-GPU lookup times, unpack the 1-GPU "exchange" stage (self copy + unpack),
    S = (B/K) * (M/K) * D * 4 bytes per peer."""
    pts, unpack, shape = [], [], None
    for L in ls:
        c = f"small_L{L}"
        lk, ex = ldata.get((TABLE, "", c, 1, "lookup")), ldata.get((TABLE, "", c, 1, "exchange"))
        if lk and ex:
            pts.append((L, med(lk)))
            unpack.append(med(ex))
    if len(pts) < 2 or not fits:
        return None, None
    c0, c1 = linear_fit([p[0] for p in pts], [p[1] for p in pts])
    u = med(unpack)

    def speedup(K, L, B=2048, D=64):
        alpha, beta = fits[K]
        S = (B / K) * (num_tables / K) * D * 4
        return (c0 + c1 * L + u) / (c0 + c1 * L / K + alpha + S / beta + u)

    return speedup, (c0, c1, u)


HEAD = re.compile(r"^(mgpu_(?:table|row)_nccl) (\S+) K=(\d+)( serial)?( split)?: median")
EXCH = re.compile(r"^\s+exchange: ([\d.]+) MB/batch")
RANK = re.compile(r"^\s+rank (\d+): (\d+) tables, (\d+) samples, lookup ([\d.]+) ms, exchange ([\d.]+) ms")


def parse_run_log(path):
    """blocks[(impl, config, K)] = [(exchange_MB, [per-rank lookup ms])] for the non-serial runs"""
    blocks = defaultdict(list)
    cur = None
    if not os.path.exists(path):
        return blocks
    for line in open(path, errors="replace"):
        m = HEAD.match(line)
        if m:
            cur = None if m.group(4) or m.group(5) else [m.group(1), m.group(2), int(m.group(3)), 0.0, []]
            if cur:
                blocks[(cur[0], cur[1], cur[2])].append(cur)
            continue
        if cur is None:
            continue
        m = EXCH.match(line)
        if m:
            cur[3] = float(m.group(1))
            continue
        m = RANK.match(line)
        if m:
            cur[4].append(float(m.group(4)))
    return {k: [(b[3], b[4]) for b in v] for k, v in blocks.items()}


# ------------------------------------------------------------------ scaling
def cmd_scaling(a):
    out = a.out or a.dir
    os.makedirs(out, exist_ok=True)
    data, batch = load(files(a.dir, "scaling_r*.csv"))
    lines = []
    if not data:
        print("no scaling_r*.csv in", a.dir)
        return 1
    cfgs = sorted({k[2] for k in data if k[0] == TABLE and k[1] == ""})
    ks_all = sorted({k[3] for k in data if k[0] in (TABLE, ROW)})

    def val(impl, var, c, k, stage):
        return data.get((impl, var, c, k, stage))

    # --- speedup, table-wise overlapped
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    have_emb = any(k[4] == "embedding" for k in data)
    for ax, stage, title in ((axes[0], "embedding", "Embedding stage (lookup start to exchange end)"),
                             (axes[1], "total", "Total time per batch")):
        ax.plot(ks_all, ks_all, "k--", label="ideal")
        if stage == "embedding" and not have_emb:
            ax.text(0.5, 0.5, "no 'embedding' rows in the CSVs\n(run with the build from commit 14afed1 or later)",
                    ha="center", va="center", transform=ax.transAxes)
        for c in cfgs:
            base = val(TABLE, "", c, 1, stage)
            if not base:
                continue  # configs that do not fit one GPU (large) have no K=1 point
            ks = [k for k in ks_all if val(TABLE, "", c, k, stage)]
            sp = [med(base) / med(val(TABLE, "", c, k, stage)) for k in ks]
            ax.plot(ks, sp, marker="o", label=c)
            for k, s in zip(ks, sp):
                lines.append(f"scaling {stage:9s} {c:8s} K={k}  speedup {s:5.2f}  ({med(val(TABLE, '', c, k, stage)):.3f} ms)")
        pow2_axis(ax, ks_all)
        ax.set_yscale("log", base=2)
        ax.set_xlabel("GPUs")
        ax.set_ylabel("speedup over 1 GPU")
        ax.set_title(title, fontsize=9)
        ax.legend(fontsize=7)
    save(fig, out, "q2_scaling.png")

    # --- table-wise vs row-wise
    row_cfgs = [c for c in cfgs if any(val(ROW, "", c, k, "total") for k in ks_all)]
    if row_cfgs:
        fig, axes = plt.subplots(2, len(row_cfgs), figsize=(3.4 * len(row_cfgs), 6), squeeze=False)
        for j, c in enumerate(row_cfgs):
            ks = [k for k in ks_all if val(ROW, "", c, k, "total") or val(TABLE, "", c, k, "total")]
            for i, stage in enumerate(("total", "embedding")):
                ax = axes[i][j]
                for off, impl, col, lab in ((-0.2, TABLE, C_TABLE, "table-wise"), (0.2, ROW, C_ROW, "row-wise")):
                    xs, ys, es = [], [], [[], []]
                    for x, k in enumerate(ks):
                        v = val(impl, "", c, k, stage)
                        if v:
                            xs.append(x + off)
                            ys.append(med(v))
                            e = err(v)
                            es[0] += e[0]
                            es[1] += e[1]
                            lines.append(f"sharding {stage:9s} {c:8s} K={k} {lab:10s} {med(v):.3f} ms")
                    ax.bar(xs, ys, width=0.38, color=col, label=lab)  # no error bars
                ax.set_xticks(range(len(ks)))
                ax.set_xticklabels(ks)
                ax.set_xlabel("GPUs")
                ax.set_title(f"{c}: {stage}", fontsize=9)
                if j == 0:
                    ax.set_ylabel("ms per batch (median)")
        axes[0][-1].legend(fontsize=7)
        save(fig, out, "q2_sharding.png")
    else:
        print("skip q2_sharding.png: no row-wise rows (mgpu_final.sbatch part 3 has not run)")

    # --- load balance and exchange volume, from run.log
    blocks = parse_run_log(os.path.join(a.dir, "run.log"))
    bal_cfgs = sorted({k[1] for k in blocks if k[0] == ROW} & {k[1] for k in blocks if k[0] == TABLE})
    if bal_cfgs:
        fig, axes = plt.subplots(2, len(bal_cfgs), figsize=(3.4 * len(bal_cfgs), 6), squeeze=False)
        for j, c in enumerate(bal_cfgs):
            ks = sorted({k[2] for k in blocks if k[1] == c})
            for off, impl, col, lab in ((-0.2, TABLE, C_TABLE, "table-wise"), (0.2, ROW, C_ROW, "row-wise")):
                imb, mb, xs = [], [], []
                for x, k in enumerate(ks):
                    bl = blocks.get((impl, c, k))
                    if not bl:
                        continue
                    xs.append(x + off)
                    imb.append(med([max(ls) / (sum(ls) / len(ls)) for _, ls in bl if ls and sum(ls) > 0] or [1.0]))
                    mb.append(med([e for e, _ in bl]))
                    lines.append(f"balance {c:8s} K={k} {lab:10s} max/mean lookup {imb[-1]:.2f}  exchange {mb[-1]:.2f} MB/batch")
                axes[0][j].bar(xs, imb, width=0.38, color=col, label=lab)
                axes[1][j].bar(xs, mb, width=0.38, color=col, label=lab)
            for i, yl in enumerate(("max / mean rank lookup time", "exchange MB per batch")):
                axes[i][j].set_xticks(range(len(ks)))
                axes[i][j].set_xticklabels(ks)
                axes[i][j].set_xlabel("GPUs")
                axes[i][j].set_title(c, fontsize=9)
                if j == 0:
                    axes[i][j].set_ylabel(yl)
            axes[0][j].axhline(1.0, color="k", lw=0.8, ls="--")
        axes[0][-1].legend(fontsize=7)
        save(fig, out, "q2_balance.png")
    else:
        print("skip q2_balance.png: run.log has no row-wise blocks")

    # --- serial vs overlapped
    ser_cfgs = [c for c in cfgs if any(val(TABLE, "serial", c, k, "total") for k in ks_all)]
    if ser_cfgs:
        fig, ax = plt.subplots(figsize=(5.5, 4))
        for c in ser_cfgs:
            ks = [k for k in ks_all if val(TABLE, "serial", c, k, "total") and val(TABLE, "", c, k, "total")]
            ratio = [med(val(TABLE, "serial", c, k, "total")) / med(val(TABLE, "", c, k, "total")) for k in ks]
            ax.plot(ks, ratio, marker="o", label=c)
            for k, rr in zip(ks, ratio):
                s, o = med(val(TABLE, "serial", c, k, "total")), med(val(TABLE, "", c, k, "total"))
                lines.append(f"overlap {c:8s} K={k}  serial {s:.3f} ms  overlap {o:.3f} ms  hidden {s - o:.3f} ms ({rr:.2f}x)")
        ax.axhline(1.0, color="k", lw=0.8, ls="--")
        pow2_axis(ax, ks_all)
        ax.set_xlabel("GPUs")
        ax.set_ylabel("serial time / overlapped time")
        ax.set_title("Two-stream overlap (above 1: overlap helps)", fontsize=9)
        ax.legend(fontsize=7)
        save(fig, out, "q2_overlap.png")
    else:
        print("skip q2_overlap.png: no --serial rows")

    # --- pooling-factor sweep with the model
    ldata, _ = load(files(a.dir, "lsweep_r*.csv"))
    ls = sorted({int(m.group(1)) for k in ldata if (m := re.search(r"_L(\d+)$", k[2]))})
    if ls:
        a2a = a.a2a or os.path.join(a.dir, "bench_alltoall.txt")
        r = parse_r(a2a, a.r)
        fits = fit_alltoall(a2a)
        lk = sorted({k[3] for k in ldata if k[3] > 1})
        cfg = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "configs", "small.cfg")
        num_tables = int(re.search(r"^num_tables\s*=\s*(\d+)", open(cfg).read(), re.M).group(1))
        model, coef = latency_model(ldata, ls, fits, num_tables)
        if model:
            for K in sorted(fits):
                lines.append(f"alltoall fit K={K}  alpha {fits[K][0] * 1e3:.1f} us  beta {fits[K][1] / 1e6:.1f} GB/s per peer")
            lines.append(f"lookup fit  {coef[0] * 1e3:.1f} us + {coef[1] * 1e3:.2f} us * L   unpack {coef[2] * 1e3:.1f} us")
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for ax, stage, title in ((axes[0], "embedding", "Embedding stage"), (axes[1], "total", "Total time per batch")):
            for K in lk:
                xs, ys = [], []
                for L in ls:
                    c = f"small_L{L}"
                    b, v = ldata.get((TABLE, "", c, 1, stage)), ldata.get((TABLE, "", c, K, stage))
                    if b and v:
                        xs.append(L)
                        ys.append(med(b) / med(v))
                        lines.append(f"lsweep {stage:9s} K={K} L={L:3d}  speedup {ys[-1]:.2f}")
                if not xs:
                    continue
                p = ax.plot(xs, ys, marker="o", label=f"K={K} measured")
                if stage == "embedding" and K in r:
                    grid = [2 ** (i / 4) for i in range(0, int(4 * math.log2(max(ls))) + 1)]
                    ax.plot(grid, [K / (1 + (K - 1) / K * r[K] / L) for L in grid], ":", color=p[0].get_color(),
                            label=f"K={K} peak-bandwidth model, r={r[K]:.1f}")
                if stage == "embedding" and model and K in fits:
                    grid = [2 ** (i / 4) for i in range(0, int(4 * math.log2(max(ls))) + 1)]
                    ax.plot(grid, [model(K, L) for L in grid], "--", color=p[0].get_color(), label=f"K={K} latency model")
                    for L, got in zip(xs, ys):
                        old = f"  peak-bw model {K / (1 + (K - 1) / K * r[K] / L):.2f}" if K in r else ""
                        lines.append(f"model embedding K={K} L={L:3d}  measured {got:.2f}  latency model {model(K, L):.2f}{old}")
            ax.set_xscale("log", base=2)
            ax.set_xlabel("pooling factor L")
            ax.set_ylabel("speedup over 1 GPU")
            ax.set_title(title, fontsize=9)
            ax.legend(fontsize=7)
        save(fig, out, "q2_lsweep.png")
    else:
        print("skip q2_lsweep.png: no lsweep_r*.csv")

    with open(os.path.join(out, "q2_summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote", os.path.join(out, "q2_summary.txt"))
    return 0


# ------------------------------------------------------------------ q3
def parse_hit(path):
    """cache fraction -> hold-out hit rate, from the hot_profile text"""
    hit = {}
    if path and os.path.exists(path):
        for line in open(path):
            m = re.match(r"^\s*([\d.]+)%\s+\d+\s+[\d.]+\s+([\d.]+)\s+([\d.]+)", line)
            if m:
                hit[float(m.group(1)) / 100] = float(m.group(3))
    return hit


def cmd_q3(a):
    out = a.out or a.scaling
    os.makedirs(out, exist_ok=True)
    tier, batch_t = load(files(os.path.join(a.tier, "wide", "runs"), f"sweep_{a.config}_r*.csv")
                         or files(a.tier, f"sweep_{a.config}.csv"))
    scal, batch_s = load(files(a.scaling, "scaling_r*.csv"))
    caches = sorted({float(k[1].split("=")[1]) for k in tier if k[1].startswith("cache=")})
    if not caches:
        print("no tiered rows for", a.config, "in", a.tier)
        return 1
    cache = a.cache if a.cache is not None else max(caches)
    cache = min(caches, key=lambda c: abs(c - cache))
    B = batch_t.get(a.config) or batch_s.get(a.config)
    hit = parse_hit(os.path.join(a.tier, f"hot_profile_{a.config}.txt")).get(cache)
    hit_txt = f", hit {hit:.2f}" if hit is not None else ""
    pts = []  # (label, colour, marker, K, [ms per run])

    def tier_ms(impl):
        for var in (f"cache={cache:g}", f"cache={cache}", f"cache={cache:.2f}"):
            v = tier.get((impl, var, a.config, 1, "total"))
            if v:
                return v
        return None

    for impl, lab, col in TIER:
        v = tier_ms(impl)
        if v:
            pts.append((f"{lab} ({cache:.0%} cache{hit_txt})", col, "s", 1, v))
    base_path = a.baseline
    oom = ""
    if base_path and os.path.exists(base_path):
        bd, bb = load([base_path])
        v = bd.get(("pytorch_dlrm", "tables=cpu", a.config, 1, "total"))
        if v:
            pts.append(("PyTorch, tables in host memory", C_BASE, "D", 1, v))
            B = B or bb.get(a.config)
        om = base_path[:-4] + "_oom.txt"
        if os.path.exists(om) and f"{a.config} tables=gpu OOM" in open(om).read():
            oom = "PyTorch with tables on the GPU: out of memory"
    for impl, lab, col in ((TABLE, "all-resident, table-wise", C_TABLE), (ROW, "all-resident, row-wise", C_ROW)):
        for K in sorted({k[3] for k in scal if k[0] == impl and k[1] == "" and k[2] == a.config and k[4] == "total"}):
            pts.append((lab, col, "o", K, scal[(impl, "", a.config, K, "total")]))
    if not pts:
        print("nothing to plot")
        return 1
    Ks = sorted({p[3] for p in pts})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    seen = set()
    lines = [f"config {a.config}, B={B}, tier cache fraction {cache:g}{hit_txt}", "method                                    K   ms/batch  samples/s  samples/s/GPU"]
    for lab, col, mk, K, v in pts:
        thr = [B / x * 1e3 for x in v]
        t, lo, hi = med(thr), min(thr), max(thr)
        for ax, scale in ((axes[0], 1), (axes[1], K)):
            ax.plot([K], [t / scale], marker=mk, color=col, linestyle="none", label=None if lab in seen else lab)  # no error bars (q3 figure)
        seen.add(lab)
        lines.append(f"{lab[:40]:40s} {K:2d}  {med(v):8.3f}  {t:9.0f}  {t / K:9.0f}")
    for impl, lab, col in ((TABLE, "all-resident, table-wise", C_TABLE), (ROW, "all-resident, row-wise", C_ROW)):
        for ax, per in ((axes[0], False), (axes[1], True)):
            xs = sorted(p[3] for p in pts if p[0] == lab)
            ys = [med([B / x * 1e3 for x in p[4]]) / (p[3] if per else 1) for x in xs for p in pts if p[0] == lab and p[3] == x]  # same value as the dot: median of per-repeat throughput
            if len(xs) > 1:
                ax.plot(xs, ys, color=col, lw=1)
    for ax, yl in ((axes[0], "samples/s"), (axes[1], "samples/s per GPU")):
        pow2_axis(ax, Ks)
        ax.set_xlabel("GPUs")
        ax.set_ylabel(yl)
        ax.set_yscale("log")
    axes[0].set_title(f"{a.config}: total throughput", fontsize=9)
    axes[1].set_title("throughput per GPU", fontsize=9)
    axes[0].legend(fontsize=6.5)
    if oom:
        fig.text(0.5, -0.02, oom, ha="center", fontsize=8)
    save(fig, out, "q3_throughput.png")
    # how far is the best tiered path from the all-resident runs, in GPUs
    tier_best = [(B / med(p[4]) * 1e3, p[0]) for p in pts if p[3] == 1 and p[2] == "s"]
    if tier_best:
        tb, tl = max(tier_best)
        lines.append("")
        lines.append(f"best tiered path at K=1: {tl}, {tb:.0f} samples/s")
        for lab, col, mk, K, v in pts:
            if mk == "o" and lab.endswith("table-wise"):
                x = B / med(v) * 1e3
                lines.append(f"  all-resident K={K}: {x:.0f} samples/s = {x / tb:.2f}x the tiered path on {K}x the GPUs "
                             f"({'tiering is more efficient per GPU' if x / tb < K else 'sharding is at least as efficient per GPU'})")
    with open(os.path.join(out, "q3_summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scaling")
    s.add_argument("dir")
    s.add_argument("out", nargs="?")
    s.add_argument("--r", help="r per K, e.g. 2=10.6,4=7.7,8=6.4 (overrides bench_alltoall.txt)")
    s.add_argument("--a2a", help="path to bench_alltoall.txt (default <dir>/bench_alltoall.txt)")
    q = sub.add_parser("q3")
    q.add_argument("--tier", required=True, help="large_tier.sbatch output directory")
    q.add_argument("--scaling", required=True, help="mgpu_final.sbatch output directory")
    q.add_argument("--baseline", help="PyTorch baseline CSV")
    q.add_argument("--config", default="large")
    q.add_argument("--cache", type=float, help="tier cache fraction to plot (default: the largest swept)")
    q.add_argument("out", nargs="?")
    a = ap.parse_args()
    sys.exit(cmd_scaling(a) if a.cmd == "scaling" else cmd_q3(a))


if __name__ == "__main__":
    main()
