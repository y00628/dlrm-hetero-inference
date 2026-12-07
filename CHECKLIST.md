# Project checklist

Last updated: Dec 6. `origin/main` is at d3d24d5 (PR #23: wide-kernel sweeps and figures). Owners follow the revised schedule (below), not the old PLAN.md.
`[x]` done, `[~]` partly done or untested, `[ ]` not started, `[?]` status unknown, confirm with Louis.

## Deadlines
- Final report: **Dec 10, 11:59 PM**. Poster session: **Dec 11**. (The Nov 23 milestone report is past.)
- The cluster changed from PSC to **NCSA Delta** (x86 nodes, A100 / A40 / H200). Delta names in `scripts/ncsa/` (partitions, modules, account, scratch path) are unverified guesses.

## Revised schedule (owners)
- Nov 24-26: cuBLAS dense stage and end-to-end CTR check (Yosen); table-wise sharding with NCCL all-to-all on 2 GPUs (Louis); random-row zero-copy microbenchmark (Yosen)
- Nov 27-29: median-vs-mean gap, 35% and 75% sweep points (Yosen); first 2-GPU table-wise run (Louis); NVIDIA DLRM baseline (Louis)
- Nov 30-Dec 2: multi-GPU correctness checks and Slurm scripts, validate sharding and all-to-all on two GPUs (Yosen); 4-GPU run, measure r (Louis)
- Dec 3-6: CUDA stream overlap vs serialized (Yosen); throughput at 1, 2, 4 (8) GPUs (Louis); vary pooling factor, skew, batch size, MLP width (Yosen); row-wise sharding if the core is done (Louis)
- Dec 7-10: rerun key benchmarks, scaling plots, per-stage charts (both); final report Dec 10
- Dec 11: poster

## Phase 0: setup and interfaces
Louis
- [x] Config parsing, hash-based init (`init.h`), timer, results CSV writer, checker
- [x] Zipf trace generator (`tools/gen_trace.py`)
- [x] Makefile: `ARCH` flag, emulated and NCCL multi-GPU targets (PR #20)
- [x] Interfaces in `include/`: `embedding.h`, `dense.h` (written by Yosen), `exchange.h`, `shard.h`
- [?] CSV `bytes` column (PLAN.md wanted it; `timing.h` does not write it; only `mean_ms` was added)

Yosen
- [x] CPU reference `src/ref/cpu_ref.cpp` (OpenMP + AVX2), `scripts/ghc/verify.sh` 12/12 on `ghc39`
- [x] Data converters: Criteo (1TB click logs slice), Meta (`fbgemm_t856_bs65536_0.pt`, 8 tables), `--keep-ids` option in `convert_meta.py` (merged, not yet run on the full Meta file)
- [~] `convert_mlperf.py` written, tested on synthetic npz only; skipped (the real set is ~163 GB)
- [~] PyTorch DLRM baseline: `tools/pytorch_dlrm.py` and `scripts/ncsa/baseline.sbatch` written (CPU path tested on a tiny trace); GPU path and Delta run not done. It is a stock-PyTorch reimplementation of the reference model, not NVIDIA's repo code

Both
- [?] NCSA Delta allocation: account string, allowed partitions and GPU types, and whether the allocation is active
- [x] Machine facts, GHC `ghc39`: i7-9700 8 cores (no HT), 15 GB RAM, RTX 2080 8 GB (`sm_75`), PCIe Gen3 x16 under load, `nvcc` 11.7, `ulimit -v` 16 GiB (address space, binding for large configs), `ulimit -l` ~1.9 GiB
- [ ] Delta machine facts: GPU memory, PCIe generation, host RAM, `ulimit -v` and `-l`, CUDA module

Gate: both machines build; traces load; serial reference produces dumps. Met on GHC. Delta build not yet tried.

## Phase 1: single GPU + CPU tier (done)
Louis
- [x] GPU embedding lookup + pooling kernel (`gpu_single`), tiered path `gpu_tier_pool`
- [x] PCIe microbenchmark `bench_pcie` (also run on `ghc39`: pinned 12.8, zero-copy stream 12.8, VRAM 394 GB/s)

Yosen
- [x] Dense stage: cuBLAS bottom/top MLP and dot interaction (`include/dense.h`, `src/gpu/dense.cu`); end-to-end all-resident `gpu_e2e` (0.95 ms on `small` vs 17.8 ms CPU on 8 threads)
- [x] `gpu_tier_zerocopy`, hot-row profiler `bin/hot_profile` with hold-out hit rates
- [x] Dense stage in both tiered paths; end-to-end CTR matches `cpu_ref` (tiny, small, medium_fit)
- [x] Hold-out timing (hot list ranked on the first half, timed on the second), `mean_ms` column, 35% and 75% sweep points
- [x] CPU baseline numbers (`results/cpu_baseline/summary.txt`)
- [x] Random-row gather microbenchmark `bin/bench_gather`: random 256 B rows from host memory reach 6.30 GB/s with the production scalar zero-copy kernel and 12.4 GB/s with the wide kernel (R=4, 8, 16), against 12.9 GB/s streaming (`results/gpu_e2e/bench_gather_zc.txt`)

Both
- [x] Correctness of all paths against the reference, pooled embeddings and CTR: 182 passed on tiny + small including the wide kernel (`scripts/ghc/phase1_eval.sh`), `medium_fit` 91 passed, 0 failed (logs not committed)
- [x] Milestone report page (past)

Gate: met.

## Phase 2: multi-GPU
- [~] Table-wise sharding with NCCL all-to-all (Louis; merged in PR #20, emulated and NCCL targets; not yet run by Yosen)
- [ ] 2-GPU run, 4-GPU run, r = GPU gather vs all-to-all bandwidth (Louis)
- [ ] Multi-GPU correctness checks vs `cpu_ref` (Yosen; Louis's code is on main, so unblocked: `scripts/ghc/mgpu_eval.sh` on GHC, `scripts/ncsa/mgpu_check.sbatch` on Delta, neither run)
- [ ] First Delta job: `scripts/ncsa/phase1.sbatch` (never run; names unverified)
- [ ] PyTorch DLRM baseline: GPU path on ghc39, then `scripts/ncsa/baseline.sbatch` on Delta

## Phase 3: overlap, sweeps, sharding
Yosen
- [x] Pool `--overlap` (double-buffered pinned staging, single stream): about 5% lower time per batch at an empty cache and about 20% at 25-50% cache on `small`; race test on every batch, tolerance 0 (92 passed)
- [x] Cache-size sweeps: `small`, `meta`, `medium_fit` (`results/gpu_e2e/sweep_*.csv`); `medium_fit` (26 tables x 1M rows, 6.66 GB) emulates oversubscription; three runs at 10/25/35% (`results/gpu_e2e/runs/`)
- [x] Parameter sweeps on `small` at cache 5/25/50% (skew, pooling factor, batch size, MLP width; `results/gpu_e2e/params/`)
- [x] Plots with error bars and the overlap line; crossover vs hit rate (`tools/plot_results.py`, `tools/plot_params.py`, `results/plots/`)
- [x] Parameter sweeps on `small` rerun with the wide kernel, three runs (`results/gpu_e2e/params_wide/`): crossover hit rate moves to about 0.2-0.4
- [ ] Parameter sweeps on `medium_fit` / `meta`
- [ ] `meta` with `--overlap --wide` and 3 repeats (needs the raw `.pt.gz` copied back to ghc39)
- [x] Wide-load (float4, R rows in flight) zero-copy kernel in `gpu_tier_zerocopy --wide`: bit-identical to scalar; 1.6-2.1x faster end to end; wide sweeps on `small` and `medium_fit`, three runs, cache 0-50% (`results/gpu_e2e/wide/runs/`); pool vs zero-copy now crosses at about 1% cache
- [ ] Pipelined zero-copy (optional)
- [ ] Real oversubscribed run on Delta with `configs/large.cfg` (49.9 GB, larger than one A100)
- [ ] `bench_pcie` and `bench_gather` on Delta

Louis
- [?] Two-stream overlap, NUMA binding
- [?] Throughput at 1, 2, 4 (8) GPUs; row-wise sharding (optional)

## Phase 4: final (Dec 7-11)
- [ ] Rerun key benchmarks with the final kernel; freeze all CSVs
- [ ] Regenerate figures and tables from the final CSVs
- [ ] Final report (Dec 10), poster (Dec 11)

## Scripts
- `scripts/ghc/` (GHC): `env.sh` (venv, `data/` symlink, `trace_ok`), `prepare_data.sh`, `verify.sh`, `experiments.sh` + `summarize.py` (CPU baseline), `phase1_eval.sh` + `phase1_summary.py` (correctness and cache-size sweep), `param_sweep.sh` + `param_summary.py` (parameter sweeps; both take repeat runs, `--runs`). `phase1_eval.sh` takes `SWEEP_CFGS`, `SWEEP_FRACS`, `REPO_OUT`, `PART`; it writes to `$WORK/phase1` and copies the summary into `REPO_OUT` (default `results/gpu`).
- `scripts/ncsa/` (Delta, never run): `env.sh`, `phase1.sbatch`, `baseline.sbatch`, `mgpu_check.sbatch`, `mgpu_scaling.sbatch`, `bench_alltoall.sbatch`.
- Known limits: the results CSV records only the first table's pooling factor in the `L` column. Never run `gen_trace.py` on `meta` or `criteo` (it overwrites the real trace with a synthetic one).

## Notes
- GHC has a 16 GiB address-space limit (`ulimit -v`). CUDA, cuBLAS and GPU allocations count against it, which is why `medium` (10 GB) does not run on GHC and `medium_fit` is sized as it is.
- Tiny CTR values only span 0.44-0.55 (small random weights), so the CTR check is weak. Always compare the `pooled` dumps too.
- Trace layout, output dump names and the 1e-4 tolerance are fixed in README.md; do not change them without telling the other person.
- The wide sweeps (`small`, `medium_fit`) and the wide parameter sweeps have three runs; `meta` and the scalar-kernel results are single runs (three for `medium_fit`). Zero-copy varies about +-15% between runs on some points.

## To ask Louis
- Status of the 2-GPU table-wise sharding: is anything pushed, and by when is a correctness run possible?
- Which of 4-GPU run, r, NVIDIA baseline and row-wise sharding will be done by Dec 8?
- Is the exchange-layer interface in `include/` agreed, and does it build on `src/gpu/embedding.cu`?
- The cluster is now NCSA Delta: does he have the allocation and a working login?

## MLPerf DLRM v2 multi-hot Criteo: format notes
Researched Nov 21 from the mlcommons inference and training repos. Not checked against real files. The training repo path is
`retired_benchmarks/recommendation_v2/torchrec_dlrm` (the old `recommendation_v2/...` path is a 404).
- **Files (inference benchmark uses day 23 only):** `day_23_dense.npy`, `day_23_labels.npy`, `day_23_sparse_multi_hot.npz`.
  Smaller variants: `*_sample` (download location unclear) and `*_debug` (~1 GB, from `tools/make_fake_criteo.sh`).
- **Sparse layout is NOT CSR.** One `.npz` with keys `"0"`..`"25"` (26 tables); each is a dense int32 array `[N][multi_hot_size_j]`.
  Bag width is fixed per table, so offsets are `arange(B+1) * width`. Members must be uncompressed to memmap (the loader asserts int32).
- **Multi-hot sizes per table:** `3,2,1,2,6,1,1,1,1,7,3,8,1,6,9,5,1,1,1,12,100,27,10,3,1,1` (214 IDs per sample in total).
- **Rows per table (hash sizes):** `40000000,39060,17295,7424,20265,3,7122,1543,63,40000000,3067956,405282,10,2209,11938,155,4,976,14,40000000,40000000,40000000,590152,12973,108,36`.
  Four tables hit the 40M cap. At D=128 one such table is ~20 GB, so the converter must compact IDs and keep only a few tables or a slice.
- **Embedding dim is 128** in the MLPerf model; our configs use 64. Decide which to use, since it doubles table and PCIe size.
- **Where the extra IDs come from:** the multi-hot set is synthetic. Per table, a lookup table maps each original ID `x` to `[x, r_1(x), ...]`, where
  the `r_k(x)` are uniform random in `[0, rows)` (`np.random.seed(0)`, `--multi_hot_distribution_type uniform`). Skew comes only from how often each
  original ID occurs; the extra IDs are scattered across the table. Mention this in the report when calling it "realistic access patterns".
- **Dense/labels:** dense is included; dtype, shape and any transform are not confirmed (13 features expected). Check the real file before converting.
- **Access:** raw Criteo 1TB is behind a CC BY-NC-SA terms acceptance at ailab.criteo.com (a person has to accept it). Preprocessed inference set via
  `mlc-r2-downloader` from `https://inference.mlcommons-storage.org/metadata/dlrm-v2-preprocessed-dataset.uri`; total size not found.
  Sources disagree on size (343 GB, ~100 GB, 3.8-4 TB), so check the file list before downloading.
