#!/usr/bin/env python3
"""PyTorch DLRM inference baseline ("pytorch_dlrm" in the results CSV).

Same model and workload as our C++/CUDA paths, built from stock PyTorch operators the way the reference DLRM
(facebookresearch/dlrm, and the PyTorch model in NVIDIA DeepLearningExamples) does it:
    bottom MLP (ReLU) -> one EmbeddingBag(sum) per table -> dot interaction (strictly lower triangle, concatenated
    with the bottom output) -> top MLP (ReLU, sigmoid on the last layer), no biases.
It reads the same config and trace files and writes the same CSV schema as src/common/timing.cpp.

    python3 tools/pytorch_dlrm.py configs/small.cfg --tables gpu  [--csv data/results.csv]
    python3 tools/pytorch_dlrm.py configs/large.cfg --tables cpu

--tables gpu   all tables in GPU memory (what the stock model does). Exits with code 3 on out-of-memory, which is the
               expected result for configs larger than the GPU (large on a 40 GB A100).
--tables cpu   tables in host memory, EmbeddingBag runs on the CPU and the pooled [B][M][D] tensor is copied to the
               GPU (the usual stock-PyTorch way to run a model whose tables do not fit). Same idea as our gpu_tier_pool
               with an empty cache, without the AVX2 kernel and the overlap.

Timing: 5 warmup batches, then 50 timed batches (same as include/timing.h). "total" covers everything from the host
batch (dense + indices + offsets, copied to the GPU) to the CTR on the GPU, synchronized. With --stages a second timed
pass records lookup / h2d / cpu_gather / dense_bot / interact_top (each stage synchronized, so their sum is a bit above
"total"). Parameters are random (torch seed from the config), not our hash-based init, so the CTR values are not
comparable with cpu_ref; only the timing is. Row counts, D, B, L, alpha and MLP shapes come from the config.
"""

import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_trace import load_config, per_table  # noqa: E402

WARMUP, TIMED = 5, 50


def read_trace(path, count):
    """Yield the first `count` batches as (dense[B,nd] float32, [(offsets[B+1], indices)] per table)."""
    with open(path, "rb") as f:
        M, B, nb, nd = np.fromfile(f, dtype=np.int32, count=4)
        for _ in range(min(count, nb)):
            dense = np.fromfile(f, dtype=np.float32, count=B * nd).reshape(B, nd)
            tabs = []
            for _ in range(M):
                off = np.fromfile(f, dtype=np.int32, count=B + 1)
                idx = np.fromfile(f, dtype=np.int32, count=int(off[-1]))
                tabs.append((off, idx))
            yield dense, tabs


def mlp_layers(dims, device, seed):
    g = torch.Generator().manual_seed(seed)
    ws = []
    for i in range(len(dims) - 1):
        w = (torch.rand(dims[i + 1], dims[i], generator=g) - 0.5) / dims[i] ** 0.5
        ws.append(w.to(device))
    return ws


def run_mlp(x, ws, last_sigmoid):
    for i, w in enumerate(ws):
        x = F.linear(x, w)
        x = torch.sigmoid(x) if (last_sigmoid and i == len(ws) - 1) else torch.relu(x)
    return x


def interact(bot, pooled):
    """bot [B,D], pooled [B,M,D] -> [B, D + n(n-1)/2], n = M + 1 (lower triangle without the diagonal)."""
    z = torch.cat([bot.unsqueeze(1), pooled], dim=1)  # [B, n, D]
    dots = torch.bmm(z, z.transpose(1, 2))  # [B, n, n]
    n = z.shape[1]
    li, lj = torch.tril_indices(n, n, offset=-1, device=z.device)
    return torch.cat([bot, dots[:, li, lj]], dim=1)


class Dlrm:
    def __init__(self, cfg, tables_mode, device):
        self.M = int(cfg["num_tables"])
        self.D = int(cfg["emb_dim"])
        self.mode = tables_mode
        self.device = device
        seed = int(cfg["seed"])
        rows = per_table(cfg["rows"], self.M)
        torch.manual_seed(seed)
        tdev = device if tables_mode == "gpu" else torch.device("cpu")
        self.tables = []
        for t in range(self.M):
            w = torch.empty(rows[t], self.D, device=tdev)
            w.uniform_(-0.5, 0.5)
            self.tables.append(w)
        self.bot = mlp_layers([int(x) for x in cfg["mlp_bot"].split("-")], device, seed + 1)
        self.top = mlp_layers([int(x) for x in cfg["mlp_top"].split("-")], device, seed + 2)
        self.nbytes = sum(w.numel() * 4 for w in self.tables)

    def lookup(self, tabs_host):
        """Returns pooled [B, M, D] on the GPU. In cpu mode the pooling runs on the CPU."""
        outs = []
        for t, (off, idx) in enumerate(tabs_host):
            o, i = torch.from_numpy(off), torch.from_numpy(idx)
            if self.mode == "gpu":
                o, i = o[:-1].to(self.device, non_blocking=True), i.to(self.device, non_blocking=True)
            else:
                o = o[:-1]
            outs.append(F.embedding_bag(i, self.tables[t], o, mode="sum"))
        return torch.stack(outs, dim=1)

    def forward(self, dense_host, tabs_host, stages=None, sync=None):
        dev = self.device

        def tick(name, t0):
            if stages is not None:
                sync()
                t1 = time.perf_counter()
                stages.setdefault(name, []).append((t1 - t0) * 1e3)
                return t1
            return t0

        t0 = time.perf_counter()
        if self.mode == "gpu":
            dense = torch.from_numpy(dense_host).to(dev, non_blocking=True)
            t0 = tick("h2d", t0)
            pooled = self.lookup(tabs_host)
            t0 = tick("lookup", t0)
        else:
            pooled = self.lookup(tabs_host)
            t0 = tick("cpu_gather", t0)
            pooled = pooled.to(dev, non_blocking=True)
            dense = torch.from_numpy(dense_host).to(dev, non_blocking=True)
            t0 = tick("h2d", t0)
        bot = run_mlp(dense, self.bot, last_sigmoid=False)
        t0 = tick("dense_bot", t0)
        z = interact(bot, pooled)
        ctr = run_mlp(z, self.top, last_sigmoid=True)
        tick("interact_top", t0)
        return ctr


def write_csv(path, cfg, name, variant, stage_times):
    new = not os.path.exists(path)
    M = int(cfg["num_tables"])
    L = per_table(cfg["pooling"], M)[0]
    with open(path, "a") as f:
        if new:
            f.write("impl,variant,config,gpus,B,alpha,L,D,mlp_top,stage,median_ms,p10_ms,p90_ms,mean_ms\n")
        for stage, v in sorted(stage_times.items()):
            s = sorted(v)
            pct = lambda p: s[int(p * (len(s) - 1) + 0.5)]
            f.write(f"pytorch_dlrm,{variant},{name},1,{cfg['batch_size']},{float(cfg['zipf_alpha']):g},{L},"
                    f"{cfg['emb_dim']},{cfg['mlp_top']},{stage},{pct(0.5):.4f},{pct(0.1):.4f},{pct(0.9):.4f},"
                    f"{sum(v) / len(v):.4f}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--tables", choices=["gpu", "cpu"], default="gpu")
    ap.add_argument("--csv", default="data/results.csv")
    ap.add_argument("--stages", action="store_true", help="also record per-stage times (second pass)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    cfg = load_config(args.config)
    name = os.path.splitext(os.path.basename(args.config))[0]
    device = torch.device(args.device)
    if args.tables == "gpu" and device.type != "cuda":
        sys.exit("--tables gpu needs a CUDA device (use --tables cpu --device cpu to test on a laptop)")
    sync = torch.cuda.synchronize if device.type == "cuda" else (lambda: None)
    torch.set_grad_enabled(False)

    try:
        model = Dlrm(cfg, args.tables, device)
    except torch.cuda.OutOfMemoryError as e:
        print(f"OOM: tables for {name} do not fit on the GPU ({str(e).splitlines()[0]})")
        sys.exit(3)
    print(f"{name}: tables {model.nbytes / 1e9:.2f} GB in {args.tables} memory, device {device}")

    trace = list(read_trace(cfg["trace_file"], WARMUP + TIMED))
    warmup = WARMUP if len(trace) > WARMUP else 0  # tiny traces: time every batch

    totals = []
    for i, (dense, tabs) in enumerate(trace):
        sync()
        t0 = time.perf_counter()
        ctr = model.forward(dense, tabs)
        sync()
        if i >= warmup:
            totals.append((time.perf_counter() - t0) * 1e3)
    stage_times = {"total": totals}
    if args.stages:
        stages = {}
        for i, (dense, tabs) in enumerate(trace):
            model.forward(dense, tabs, stages=stages if i >= warmup else {}, sync=sync)
        stage_times.update(stages)

    t = sorted(totals)
    print(f"total: median {t[len(t) // 2]:.3f} ms, p10 {t[int(0.1 * (len(t) - 1) + 0.5)]:.3f}, "
          f"p90 {t[int(0.9 * (len(t) - 1) + 0.5)]:.3f}; ctr[0..3] = {ctr[:4].flatten().tolist()}")
    os.makedirs(os.path.dirname(args.csv) or ".", exist_ok=True)
    write_csv(args.csv, cfg, name, f"tables={args.tables}", stage_times)


if __name__ == "__main__":
    main()
