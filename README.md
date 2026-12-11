# dlrm-hetero-inference

15-418/618 Final Project: Scalable DLRM Inference across GPUs and CPU Memory.
Project web page sources are in `docs/`.

## Layout

```
include/        config, trace, init (model parameters), timing, check, cuda_utils, embedding/dense kernels,
                cold_pool (CPU tier), zc_kernels (zero-copy kernels), shard + exchange (multi-GPU)
src/common/     config, trace, timing, check
src/ref/        cpu_ref: multi-threaded CPU reference (numerical ground truth)
src/gpu/        gpu_single (all tables on GPU), gpu_tier_pool (hot rows on GPU, cold rows pooled on CPU),
                gpu_tier_zerocopy (hot rows on GPU, cold rows read over PCIe), gpu_e2e (full model, one GPU),
                embedding.cu, dense.cu (cuBLAS MLPs + interaction)
src/cpu/        cold_pool: CPU cold-row pooling (OpenMP + AVX2)
src/multigpu/   mgpu_table: table-wise / row-wise sharding over K GPUs (NCCL, or an emulated single-GPU build)
src/tools/      trace_info, check, hot_profile (hot-row ranking), bench_pcie, bench_gather, bench_alltoall
tools/          gen_trace.py (synthetic Zipf traces), convert_{criteo,meta,mlperf}.py (real traces),
                pytorch_dlrm.py (PyTorch baseline), plot_*.py and predict_q3.py (figures, model)
configs/        tiny (correctness), small (fits one RTX 2080), medium_fit / medium, meta, criteo (real data),
                large (49.9 GB, needs the CPU tier or several GPUs); *_a<alpha> and *_b16384 are skew / batch sweeps
scripts/ghc/    GHC (RTX 2080) experiment and verification scripts
scripts/ncsa/   NCSA Delta sbatch jobs (A100/A40)
scripts/modal/  Modal runs (large model, multi-GPU)
results/        raw results (CSV / logs) and plots: cpu_baseline, gpu, gpu_e2e, delta, modal, plots
docs/           project web page sources (index, proposal, milestone)
data/           generated traces and result CSVs (not committed)
```

## Build and run

```
make                                          # GHC (sm_75); use "make ARCH=sm_80" on NCSA Delta (A100)
make bin/mgpu_table_nccl bin/bench_alltoall ARCH=sm_80 [NCCL_HOME=<dir>]   # multi-GPU NCCL engine
python3 tools/gen_trace.py configs/tiny.cfg
./bin/trace_info configs/tiny.cfg             # prints OK if the trace matches the config
./bin/cpu_ref configs/tiny.cfg                # CPU reference, writes ref_b{0,1}_*.bin
./bin/gpu_single configs/tiny.cfg             # all tables on the GPU
./bin/gpu_tier_pool configs/tiny.cfg 0.3      # 30% of rows cached on the GPU, rest pooled on the CPU
./bin/hot_profile configs/small.cfg data/small.hot     # rank rows by access count (hot file)
./bin/gpu_tier_zerocopy configs/small.cfg 0.25 data/small.hot [--wide[=R]]   # cold rows read over PCIe
./bin/gpu_e2e configs/small.cfg               # full model, all tables on one GPU
./bin/mgpu_table_nccl configs/medium_fit.cfg data/results.csv --gpus 4 [--serial] [--rowwise]
./bin/check data/gpu_single_tiny_b0_pooled.bin data/gpu_tier_pool_tiny_b0_pooled.bin
python3 tools/pytorch_dlrm.py configs/small.cfg --tables gpu     # PyTorch baseline
```

Results are appended to `data/results.csv`. Plot scripts in `tools/` (`plot_results.py`, `plot_params.py`,
`plot_scaling.py`, `plot_final.py`, `plot_q3_*.py`) read the result directories under `results/`.
`scripts/ghc/verify.sh` runs the correctness checks.

## Model definition (all implementations must match)

- Bottom MLP: `x = dense[b]`; for every layer `x = relu(W x)`. Output `bot[b]` has D values.
- Embeddings: `e_m[b]` = sum of the rows of table m listed in bag b.
- Interaction: `z[b] = [bot[b], dot(v_i, v_j) for i < j]` with `v = (bot[b], e_0[b], ..., e_{M-1}[b])`,
  pairs in order (0,1), (0,2), ..., (1,2), ... Size `D + n(n-1)/2`, `n = M + 1`.
- Top MLP: `z = relu(W z)` for every layer except the last, which has no relu.
- Output: `ctr[b] = sigmoid(top output)`.
- No biases. Weights and embedding rows come from `include/init.h`.

## Conventions

- Layouts are row-major: dense `[B][num_dense]`, pooled `[B][M][D]`, ctr `[B]`.
- Correctness: dump pooled and ctr for batches 0 and 1 (`include/check.h`);
  pass if `|x - ref| <= 1e-4 * max(|ref|, 1)`.
- Timing: 5 warm-up batches, 50 timed batches, results appended with `append_results` (`include/timing.h`).
