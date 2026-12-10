# Phase 1 results: pool vs zero-copy

PCIe link: link gen seen during bench_pcie: 4 (x16); max supported: NVIDIA A100-SXM4-40GB, 4, 16

## large_a1.2_b16384

Totals below are end-to-end (embedding + dense stage).

| cache | hit rate | pool total ms | pool cpu_gather | pool h2d | pool lookup | pool dense ms | pool overlap ms | pool H2D payload MB | cold rows as raw MB | zc total ms | zc lookup ms | zc dense ms | zc PCIe MB | zc GB/s | zc wide ms | faster | faster vs overlap |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:--|:--|
| 10% | 0.963 | 46.41 | 30.96 | 12.49 | 1.58 | 1.78 | 39.07 | 163.27 | 129.04 | 30.10 | 23.56 | 1.47 | 129.04 | 5.47 | 28.43 | zero-copy 1.63x | zero-copy 1.37x |
| 35% | 0.973 | 42.15 | 28.33 | 10.81 | 1.62 | 1.78 | 32.59 | 163.83 | 93.20 | 23.70 | 17.42 | 1.45 | 93.20 | 5.22 | 23.48 | zero-copy 1.80x | zero-copy 1.39x |

Notes: `zc wide ms` is gpu_tier_zerocopy --wide (float4 loads, 8 lookups in flight); the other `zc` columns are the scalar kernel. `faster` compares serial pool with the wide kernel (the scalar kernel when a run has no wide row); `faster vs overlap` compares pool --overlap with it. `pool overlap ms` is the steady-state time per batch with batches pipelined (gpu_tier_pool --overlap); the other totals are per-batch latency with no pipelining. The pool dense column includes the bottom MLP, which overlaps with the CPU gather, so it is not additive with cpu_gather. Times are medians per batch over 50 batches after 5 warm-up batches. `pool H2D payload MB` is what is calculated from copy sizes (hot slots, offsets and one partial sum per bag); `cold rows as raw MB` is the logical cold-vector payload, excluding metadata and cache effects, not measured bus traffic. The hot list is ranked on the first half of the trace; sweeps run with HOLDOUT_FRAC=0.5 time only the second half, so hit rates are hold-out rates (older runs cycled through all batches and were slightly optimistic).

