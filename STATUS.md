# Where the project stands (Yosen), as of Dec 6

`origin/main` is at d3d24d5 (PR #23). `[verified]` means run and checked on GHC (`ghc39`); `[written]` means the code exists but has not been run where it matters. See CHECKLIST.md for owners and the schedule.

## What exists

- **Model** [verified]: CPU reference (`src/ref/cpu_ref.cpp`), all-resident GPU (`gpu_single`, `gpu_e2e` with a cuBLAS dense stage and dot interaction), and two tiered paths with the full model: `gpu_tier_pool` (CPU pools cold rows, GPU adds hot rows) and `gpu_tier_zerocopy` (GPU reads cold rows from mapped host memory; `--wide[=R]` uses float4 loads with R rows in flight, default 8, bit-identical output to the scalar kernel). `gpu_tier_pool --overlap` pipelines batches.
- **Hot-row cache** [verified]: `bin/hot_profile` ranks rows on the first half of the trace, and timing uses the second half (hold-out), so hit rates are not inflated.
- **Microbenchmarks** [verified]: `bench_pcie` (link) and `bench_gather` (random-row gather over PCIe: the pooling kernel, the production zero-copy kernel and the wide kernel at R=4, 8, 16).
- **PyTorch DLRM baseline** [written]: `tools/pytorch_dlrm.py` (tables on the GPU, or on the CPU with the pooled result copied over) and `scripts/ncsa/baseline.sbatch`. Run on a CPU trace only; the GPU path and the Delta script have not run.
- **Multi-GPU** [written by Louis, merged in PR #20, not yet run by me]: table-wise sharding with an emulated and an NCCL all-to-all (`src/multigpu/`, `include/exchange.h`, `include/shard.h`), `scripts/ghc/mgpu_eval.sh`, `bench_alltoall`, Delta scaling scripts and `tools/plot_scaling.py`.
- **Data**: synthetic Zipf traces (`tiny`, `small`, `medium_fit`), the real Meta trace (`meta`), the Criteo click-log slice (CPU baseline only). `medium` (10 GB) does not run on GHC (16 GiB address-space limit); `medium_fit` (6.66 GB) is the largest config that does. `configs/large.cfg` (49.9 GB) is for Delta.
- **Scripts**: `scripts/ghc/` [verified], `scripts/ncsa/` [written, never run on Delta].

## Correctness [verified]

- Tiered paths and `gpu_e2e` match `cpu_ref` on pooled embeddings and CTR: 182 checks passed on `tiny` + `small` (this run includes the wide kernel at R=4, 8, 16), 91 passed with 0 failed on `medium_fit` (cache 0, 25%, 35%, wide included).
- `--overlap` output is identical to serial, and the wide kernel is identical to the scalar kernel (tolerance 0), on every batch.
- The log files of those two runs are not in the repo (`results/gpu_e2e/correctness.txt` is an empty file and `results/gpu/correctness.txt` is the old 92-check run); the counts above are from the terminal output.

## Key results (median ms per batch, B=2048, hold-out batches)

- **All on the GPU** (`gpu_e2e`): `small` 0.97 ms, `medium_fit` 2.38 ms. CPU on 8 threads: `small` 17.8 ms (5.8x over 1 thread).
- **Wide kernel, `small` and `medium_fit`** (three runs each, `results/gpu_e2e/wide/runs/`; pool / pool overlap / zero-copy scalar / zero-copy wide):

  | config | cache | pool | overlap | scalar | wide |
  |---|---:|---:|---:|---:|---:|
  | `small` | 0% | 6.79 | 6.37 | 15.91 | 9.60 |
  | `small` | 5% | 4.56 | 3.92 | 6.89 | 3.35 |
  | `small` | 25% | 3.88 | 3.17 | 4.50 | 2.62 |
  | `small` | 50% | 3.41 | 2.68 | 2.98 | 1.86 |
  | `medium_fit` | 0% | 25.87 | 24.75 | 67.76 | 35.01 |
  | `medium_fit` | 5% | 16.93 | 14.77 | 20.80 | 11.12 |
  | `medium_fit` | 25% | 14.51 | 12.32 | 13.27 | 7.67 |
  | `medium_fit` | 50% | 12.94 | 10.51 | 8.77 | 5.08 |

  Wide beats scalar zero-copy by 1.6-2.1x. Against serial pool it wins from 1% cache (1.26x `medium_fit`, 1.17x `small`) and by 1.8-2.6x at 50%; against pool overlap by 1.04-1.14x at 1% and 1.4-2.1x at 50%. At 0% cache pool still wins (1.35-1.41x, overlap 1.41-1.51x). Run-to-run spread is under 2% for pool and overlap; the wide column has a few outlier runs (up to about 15%), so ratios under 1.05x are ties.
- **Parameter sweeps with the wide kernel** (`small`, cache 5/25/50%, three runs, `results/gpu_e2e/params_wide/`): the crossover hit rate moves from about 0.75-0.9 (scalar kernel) to about 0.2-0.4. For uniform and low skew, wide zero-copy ties with pool overlap at hit rates 0.2-0.45 and wins clearly above about 0.6; with skew 1.0 and 1.2 it wins everywhere. The advantage grows with pooling factor (1.83x at L=8, 2.02x at L=128, at 50% cache) and with batch size (1.56x at B=512, 2.33x at B=8192), and shrinks with MLP width (W=1024: only 1.02x over overlap at 5%, overlap ahead by 1% at 25%). At skew 1.2 and 50% cache wide and scalar are equal (almost no cold rows).
- **Older scalar-kernel results** (`results/gpu_e2e/sweep_*.csv`, `runs/`, `params/`, one run except three for `medium_fit`): zero-copy overtook serial pool near 50% cache on `small` and at 25% on `medium_fit`; `meta` has no wide data yet and still shows pool ahead until about 75% cache.
- **PCIe and gathers** (`ghc39`, Gen3 x16): pinned H2D 12.8, zero-copy stream 12.8, VRAM 394 GB/s. Random 256 B rows from host memory: the production scalar zero-copy kernel 6.30 GB/s, the wide kernel 12.4 GB/s at R=4, 8 and 16 (about 2x, near the 12.9 GB/s streaming rate; `results/gpu_e2e/bench_gather_zc.txt`). For rows of 64-128 B all kernels stall near 50-60 million rows/s.
- **Tiering is never faster than all-resident** (for example 2.6 ms vs 0.97 ms on `small` at 25% cache with the wide kernel). Its value is running tables that do not fit.

## Caveats

- `medium_fit` fits on the 8 GB GPU, so oversubscription is emulated by capping the cache. A real oversubscribed result needs Delta.
- The wide sweeps on `small` and `medium_fit` and the wide parameter sweeps have three runs; `meta`, the scalar-kernel sweeps and the scalar parameter sweeps are single runs (except three for `medium_fit`). Zero-copy varies about +-15% on some points. Overlap numbers are throughput, not single-batch latency.
- The parameter sweeps use only `small`, and the wide kernel is run with the default R=8; R was not swept in the pipeline.
- The wide sweeps cover 0-50% cache, so they have no 35% or 100% points.
- The hit rate differs with batch size at the same cache fraction (a bigger trace ranks the hot list better), so the batch-size sweep mixes two effects.
- Skew points cover hit rates of 0.05-0.97; the other three sweeps reach only 0.75-0.94, so the crossover figure is dense near the line and sparse elsewhere.

## Not done

- `meta` with `--overlap --wide` and repeats (needs the raw `.pt.gz` copied back to ghc39); the full Meta file with `--keep-ids`; parameter sweeps on `medium_fit` or `meta`; pipelined zero-copy (optional); a sweep over R.
- Saved correctness logs for the 182-check and 91-check runs.
- First Delta job, then `bench_pcie`, `bench_gather`, `medium_fit` and `configs/large.cfg` on Delta. Partition, module, account and scratch names in `scripts/ncsa/` are unverified.
- Multi-GPU: Louis's emulated and NCCL code is merged but I have not built or run it; correctness checks (`scripts/ghc/mgpu_eval.sh`, `mgpu_check.sbatch`) and the 2-, 4-GPU runs and r are still to do.
- NVIDIA DLRM baseline: first GPU run on ghc39 and on Delta (`scripts/ncsa/baseline.sbatch`); real-file MLPerf conversion; the CSV `bytes` column.
- Freeze data (Dec 8-9), regenerate figures, report (Dec 10) and poster (Dec 11).

## Git state

- Everything above is on `main` (PRs #12-#23). Phase 4 work goes on `yosen/phase4`.
- Old stashes remain in the local repo (`yosen/cublas` pre-pull edits, an old phase-0 branch); safe to drop once checked.
