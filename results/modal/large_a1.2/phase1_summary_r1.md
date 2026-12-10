# Phase 1 results: pool vs zero-copy

PCIe link: link gen seen during bench_pcie: 4 (x16); max supported: NVIDIA A100-SXM4-40GB, 4, 16

## large_a1.2

Totals below are end-to-end (embedding + dense stage).

| cache | hit rate | pool total ms | pool cpu_gather | pool h2d | pool lookup | pool dense ms | pool overlap ms | pool H2D payload MB | cold rows as raw MB | zc total ms | zc lookup ms | zc dense ms | zc PCIe MB | zc GB/s | zc wide ms | faster | faster vs overlap |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:--|:--|
| 10% | 0.942 | 5.48 | 3.13 | 1.87 | 0.22 | 0.37 | 3.41 | 20.27 | 25.20 | 10.97 | 9.09 | 0.29 | 25.20 | 2.77 | 6.53 | pool 1.19x | pool 1.91x |
| 35% | 0.958 | 4.98 | 2.72 | 1.86 | 0.20 | 0.29 | 2.72 | 20.38 | 18.20 | 8.30 | 6.97 | 0.30 | 18.20 | 2.61 | 5.28 | pool 1.06x | pool 1.94x |

Notes: `zc wide ms` is gpu_tier_zerocopy --wide (float4 loads, 8 lookups in flight); the other `zc` columns are the scalar kernel. `faster` compares serial pool with the wide kernel (the scalar kernel when a run has no wide row); `faster vs overlap` compares pool --overlap with it. `pool overlap ms` is the steady-state time per batch with batches pipelined (gpu_tier_pool --overlap); the other totals are per-batch latency with no pipelining. The pool dense column includes the bottom MLP, which overlaps with the CPU gather, so it is not additive with cpu_gather. Times are medians per batch over 50 batches after 5 warm-up batches. `pool H2D payload MB` is what is calculated from copy sizes (hot slots, offsets and one partial sum per bag); `cold rows as raw MB` is the logical cold-vector payload, excluding metadata and cache effects, not measured bus traffic. The hot list is ranked on the first half of the trace; sweeps run with HOLDOUT_FRAC=0.5 time only the second half, so hit rates are hold-out rates (older runs cycled through all batches and were slightly optimistic).

