# Phase 1 results: pool vs zero-copy

PCIe link: link gen seen during bench_pcie: 4 (x16); max supported: NVIDIA A100-SXM4-40GB, 4, 16

## large_a0.5

Totals below are end-to-end (embedding + dense stage).

| cache | hit rate | pool total ms | pool cpu_gather | pool h2d | pool lookup | pool dense ms | pool overlap ms | pool H2D payload MB | cold rows as raw MB | zc total ms | zc lookup ms | zc dense ms | zc PCIe MB | zc GB/s | zc wide ms | faster | faster vs overlap |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:--|:--|
| 10% | 0.199 | 25.46 | 24.25 | 0.81 | 0.14 | 0.36 | 19.91 | 15.20 | 349.31 | 122.42 | 121.57 | 0.28 | 349.31 | 2.87 | 62.41 | pool 2.45x | pool 3.13x |
| 35% | 0.448 | 21.71 | 19.99 | 1.22 | 0.25 | 0.36 | 19.58 | 16.90 | 240.70 | 86.27 | 85.50 | 0.28 | 240.70 | 2.82 | 44.35 | pool 2.04x | pool 2.27x |

Notes: `zc wide ms` is gpu_tier_zerocopy --wide (float4 loads, 8 lookups in flight); the other `zc` columns are the scalar kernel. `faster` compares serial pool with the wide kernel (the scalar kernel when a run has no wide row); `faster vs overlap` compares pool --overlap with it. `pool overlap ms` is the steady-state time per batch with batches pipelined (gpu_tier_pool --overlap); the other totals are per-batch latency with no pipelining. The pool dense column includes the bottom MLP, which overlaps with the CPU gather, so it is not additive with cpu_gather. Times are medians per batch over 50 batches after 5 warm-up batches. `pool H2D payload MB` is what is calculated from copy sizes (hot slots, offsets and one partial sum per bag); `cold rows as raw MB` is the logical cold-vector payload, excluding metadata and cache effects, not measured bus traffic. The hot list is ranked on the first half of the trace; sweeps run with HOLDOUT_FRAC=0.5 time only the second half, so hit rates are hold-out rates (older runs cycled through all batches and were slightly optimistic).

