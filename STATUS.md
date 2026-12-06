# Where the project stands (Yosen), as of Dec 6

`origin/main` is at 555f4ab. `[verified]` means run and checked on GHC (`ghc39`); `[written]` means the code exists but has not been run where it matters. See CHECKLIST.md for owners and the schedule.

## What exists

- **Model** [verified]: CPU reference (`src/ref/cpu_ref.cpp`), all-resident GPU (`gpu_single`, `gpu_e2e` with a cuBLAS dense stage and dot interaction), and two tiered paths with the full model: `gpu_tier_pool` (CPU pools cold rows, GPU adds hot rows) and `gpu_tier_zerocopy` (GPU reads cold rows from mapped host memory). `gpu_tier_pool --overlap` pipelines batches.
- **Hot-row cache** [verified]: `bin/hot_profile` ranks rows on the first half of the trace, and timing uses the second half (hold-out), so hit rates are not inflated.
- **Microbenchmarks** [verified]: `bench_pcie` (link) and `bench_gather` (random-row gather, two kernels).
- **Data**: synthetic Zipf traces (`tiny`, `small`, `medium_fit`), the real Meta trace (`meta`), the Criteo click-log slice (CPU baseline only). `medium` (10 GB) does not run on GHC (16 GiB address-space limit); `medium_fit` (6.66 GB) is the largest config that does. `configs/large.cfg` (49.9 GB) is for Delta.
- **Scripts**: `scripts/ghc/` [verified], `scripts/ncsa/` [written, never run on Delta].

## Correctness [verified]

- Tiered paths and `gpu_e2e` match `cpu_ref` on pooled embeddings and CTR: 92 passed on `tiny` + `small`, 12 of 12 on `medium_fit`.
- `--overlap` output is identical to serial (tolerance 0) on every batch.
- The zero-copy chunked cache upload was added after the 92-check run; `medium_fit` passed with it, `tiny` and `small` have not been rerun since.

## Key results (median ms per batch, B=2048, hold-out batches, one run unless noted)

- **All on the GPU** (`gpu_e2e`): `small` 0.95 ms, `medium_fit` 2.38 ms. CPU on 8 threads: `small` 17.8 ms (5.8x over 1 thread).
- **`small`**, pool / pool overlap / zero-copy: 0% cache 6.79 / 6.42 / 15.65; 10% 4.29 / 3.62 / 5.90; 25% 3.86 / 3.17 / 4.49. Zero-copy overtakes serial pool near 50% cache.
- **`medium_fit`** (three runs, spread under 2%): 10% 15.8 / 13.7 / 17.4; 25% 14.4 / 12.2 / 13.1; 35% 13.6 / 11.4 / 10.8. Zero-copy overtakes serial pool at 25%, and pool overlap stays within about 5% of it at 35% (11.4 vs 10.8 ms).
- **Parameter sweeps** (`small`, cache 5/25/50%, one run each): the crossover is mostly set by the hit rate, roughly 0.75-0.9. Skew moves it most (alpha 0 and 0.5: pool wins everywhere; alpha 1.2: zero-copy wins from 5% cache). Fewer lookups per sample (small pooling factor) cross earlier. Batch size and MLP width barely move it. Pool overlap is flat in MLP width up to 1024 because the dense stage hides behind the CPU gather.
- **PCIe and gathers** (`ghc39`, Gen3 x16): pinned H2D 12.8, zero-copy stream 12.8, VRAM 394 GB/s. Random 256 B rows: production kernel 7.96 GB/s, wide float4 gather 11.84 GB/s. For rows of 64-128 B both kernels stall near 50-60 million rows/s. In the sweeps the effective zero-copy rate is lower still (4.5-5 GB/s), because that kernel also serves cache hits and waits on stragglers in each bag.
- **Tiering is never faster than all-resident** (for example 3.2 ms vs 0.96 ms on `small` at 25% cache). Its value is running tables that do not fit.

## Caveats

- `medium_fit` fits on the 8 GB GPU, so oversubscription is emulated by capping the cache. A real oversubscribed result needs Delta.
- Single runs everywhere except the three `medium_fit` repeats; zero-copy varies about +-15% on some points. Overlap numbers are throughput, not single-batch latency.
- The hit rate differs with batch size at the same cache fraction (a bigger trace ranks the hot list better), so the batch-size sweep mixes two effects.
- Skew points cover hit rates of 0.05-0.97; the other three sweeps reach only 0.75-0.94, so the crossover figure is dense near the line and sparse elsewhere.

## Not done

- Wide-load (several rows in flight) zero-copy kernel in the real pipeline; pipelined zero-copy.
- `meta` with `--overlap` and repeats; the full Meta file with `--keep-ids`; parameter sweeps with repeats and on larger configs.
- First Delta job, then `bench_pcie`, `bench_gather`, `medium_fit` and `configs/large.cfg` on Delta. Partition, module, account and scratch names in `scripts/ncsa/` are unverified.
- Multi-GPU: NCCL sharding is Louis's, in progress; correctness checks and Delta validation wait on it.
- NVIDIA DLRM baseline; real-file MLPerf conversion; the CSV `bytes` column and exchange-layer interface.
- Final reruns on the frozen kernel, then the report (Dec 10) and poster (Dec 11).

## Git state

- Everything above is on `main` (PRs #12-#18). Branch `yosen/status-update` holds this file and CHECKLIST.md, uncommitted.
- Old stashes remain in the local repo (`yosen/cublas` pre-pull edits, an old phase-0 branch); safe to drop once checked.
