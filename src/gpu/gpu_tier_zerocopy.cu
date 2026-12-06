// gpu_tier_zerocopy: hot rows cached in GPU memory, full table in mapped (zero-copy) host memory.
// Per batch the CPU does no pooling at all: the GPU kernel pools every bag itself, reading hot rows from the
// GPU cache and cold rows straight from host memory across PCIe.
//
// Usage: ./bin/gpu_tier_zerocopy <config> <cache_fraction> [hot_file] [results.csv] [--wide[=R]]
//   cache_fraction  fraction of all rows kept on the GPU, e.g. 0.25 (same meaning as gpu_tier_pool)
//   hot_file        int32 pairs (table, row), hottest first, written by bin/hot_profile.
//                   Without it the first rows of each table are cached (for correctness tests).
//   --wide[=R]      float4 loads with R lookups in flight per bag (R = 4, 8 or 16, default 8; see include/zc_kernels.h)
//                   instead of the scalar kernel. The output is bit-identical. Results are then reported as impl
//                   "gpu_tier_zerocopy_wide" and the dumps are named gpu_tier_zerocopy_wide_<config>_*.
// Runs the full model (cuBLAS dense stage after the lookup).
// Writes data/gpu_tier_zerocopy_<config>_b{0,1}_{pooled,ctr}.bin (and zc_b{0,1}_pooled.bin in the current
// directory) and appends to data/results.csv.
//
// Compare with gpu_tier_pool at the same cache_fraction and hot_file: that path pools cold rows on the CPU and
// sends one partial sum per bag, this one moves every cold row over PCIe.

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "config.h"
#include "cuda_utils.h"
#include "dense.h"
#include "embedding.h"
#include "init.h"
#include "timing.h"
#include "trace.h"
#include "zc_kernels.h"

using namespace std;
using i64 = long long;

// Global rows to cache, hottest first (same rule as gpu_tier_pool).
static vector<int> pick_cached_rows(const Config& cfg, const vector<i64>& base, i64 capacity, const char* hot_file) {
    vector<int> rows;
    if (hot_file != nullptr) {
        FILE* f = fopen(hot_file, "rb");
        if (!f) {
            fprintf(stderr, "cannot open %s\n", hot_file);
            exit(1);
        }
        int pair[2];  // table, row
        while ((i64)rows.size() < capacity && fread(pair, sizeof(int), 2, f) == 2) {
            rows.push_back((int)(base[pair[0]] + pair[1]));
        }
        fclose(f);
    } else {
        double fraction = (double)capacity / base[cfg.num_tables];
        for (int t = 0; t < cfg.num_tables; t++) {
            i64 n = (i64)(fraction * cfg.rows[t]);
            for (i64 r = 0; r < n; r++) rows.push_back((int)(base[t] + r));
        }
    }
    return rows;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        printf("usage: %s <config> <cache_fraction> [hot_file] [results.csv]\n", argv[0]);
        return 1;
    }
    Config cfg = load_config(argv[1]);
    double fraction = atof(argv[2]);
    const char* hot_file = nullptr;
    string csv = "data/results.csv";
    int wide_rows = 0;  // 0: scalar kernel; 4, 8 or 16: wide kernel with that many lookups in flight
    for (int a = 3; a < argc; a++) {
        string arg = argv[a];
        if (arg == "--wide" || arg.rfind("--wide=", 0) == 0) {
            wide_rows = arg == "--wide" ? 8 : atoi(arg.c_str() + 7);
            if (wide_rows != 4 && wide_rows != 8 && wide_rows != 16) {
                fprintf(stderr, "--wide=R needs R = 4, 8 or 16\n");
                return 1;
            }
        } else if (arg.size() >= 4 && arg.substr(arg.size() - 4) == ".csv") {
            csv = arg;
        } else {
            hot_file = argv[a];
        }
    }
    int D = cfg.emb_dim;
    if (wide_rows && !zc_wide_ok(D)) {
        fprintf(stderr, "--wide needs emb_dim %% 4 == 0 and emb_dim / 4 a power of two or a multiple of 32 (got %d)\n", D);
        return 1;
    }
    const string impl = wide_rows ? "gpu_tier_zerocopy_wide" : "gpu_tier_zerocopy";
    auto base = table_base(cfg);
    i64 total_rows = base[cfg.num_tables];

    // Must run before the CUDA context exists; harmless where unified addressing already maps host memory.
    cudaSetDeviceFlags(cudaDeviceMapHost);
    cudaGetLastError();

    // CPU tier: the full table in pinned, mapped host memory. The GPU reads it through host_table_dev.
    float* host_table = nullptr;
    cudaError_t err = cudaHostAlloc(&host_table, total_rows * D * sizeof(float), cudaHostAllocMapped);
    if (err != cudaSuccess) {
        fprintf(stderr, "cannot pin %.2f GB of host memory (%s); the locked-memory limit (ulimit -l) or RAM may be too small\n",
                total_rows * D * 4.0 / 1e9, cudaGetErrorString(err));
        return 1;
    }
    for (int t = 0; t < cfg.num_tables; t++) {
        fill_table(cfg.seed, t, 0, cfg.rows[t], D, host_table + base[t] * D);
    }
    float* host_table_dev = nullptr;
    CUDA_CHECK(cudaHostGetDevicePointer(&host_table_dev, host_table, 0));

    // GPU tier: cache of the chosen rows, and remap[global_row] = cache slot or -1 (also copied to the GPU)
    i64 capacity = (i64)(fraction * total_rows);
    auto cached = pick_cached_rows(cfg, base, capacity, hot_file);
    i64 num_cached = cached.size();
    vector<int> remap(total_rows, -1);
    float* d_cache;
    int* d_remap;
    CUDA_CHECK(cudaMalloc(&d_cache, max(num_cached, 1LL) * D * sizeof(float)));
    // Upload the cache in chunks: a full host copy of it would add up to a whole cache of address space, and GHC
    // caps a process at 16 GiB.
    {
        const i64 chunk_rows = 65536;
        vector<float> staging(chunk_rows * D);
        for (i64 s = 0; s < num_cached; s += chunk_rows) {
            i64 count = min(chunk_rows, num_cached - s);
            for (i64 i = 0; i < count; i++) {
                i64 slot = s + i;
                remap[cached[slot]] = (int)slot;
                memcpy(&staging[i * D], host_table + (i64)cached[slot] * D, D * sizeof(float));
            }
            CUDA_CHECK(cudaMemcpy(d_cache + s * D, staging.data(), count * D * sizeof(float), cudaMemcpyHostToDevice));
        }
    }
    vector<int>().swap(cached);
    CUDA_CHECK(cudaMalloc(&d_remap, total_rows * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_remap, remap.data(), total_rows * sizeof(int), cudaMemcpyHostToDevice));
    printf("kernel: %s\n", wide_rows ? ("wide, " + to_string(wide_rows) + " lookups in flight").c_str() : "scalar, 4 lookups in flight");
    printf("tables: %.2f GB in mapped host memory, %lld rows (%.2f GB) cached on GPU\n", total_rows * D * 4.0 / 1e9,
           num_cached, num_cached * D * 4.0 / 1e9);

    DenseStage dense;
    dense.init(cfg);

    Trace tr = load_trace(cfg.trace_file);
    vector<vector<float>> dense_in;  // dense features per batch
    for (auto& b : tr.batches) dense_in.push_back(b.dense);
    auto batches = flatten_trace(tr, base);
    tr.batches.clear();

    int num_bags = batches[0].num_bags;

    // Optional hold-out timing: HOLDOUT_FRAC=F cycles only over the batches after the first F of the trace,
    // the same split bin/hot_profile uses (--profile-frac, default 0.5), so no timed batch was used to rank the hot list.
    int cycle_start = 0;
    if (const char* e = getenv("HOLDOUT_FRAC")) {
        int nb = (int)batches.size();
        int s = max(1, (int)(atof(e) * nb + 0.5));
        if (s < nb) {
            cycle_start = s;
            printf("timing on hold-out batches %d..%d only (HOLDOUT_FRAC=%s)\n", s, nb - 1, e);
        } else {
            printf("HOLDOUT_FRAC=%s leaves no hold-out batches; using all batches\n", e);
        }
    }
    const int cycle_len = (int)batches.size() - cycle_start;
    int max_lookups = 0;
    for (const auto& fb : batches) max_lookups = max(max_lookups, fb.num_lookups);

    // Cold lookups per batch, counted once outside the timed loop (for hit rate and PCIe traffic)
    vector<i64> cold_per_batch(batches.size(), 0);
    for (size_t b = 0; b < batches.size(); b++) {
        for (int i = 0; i < batches[b].num_lookups; i++) {
            if (remap[batches[b].rows[i]] < 0) cold_per_batch[b]++;
        }
    }

    int *d_offsets, *d_rows;
    float *d_out, *d_dense, *d_ctr;
    CUDA_CHECK(cudaMalloc(&d_offsets, (num_bags + 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_rows, max_lookups * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_out, (i64)num_bags * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dense, (i64)cfg.batch_size * cfg.num_dense * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ctr, cfg.batch_size * sizeof(float)));

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    dense.set_stream(stream);
    GpuTimer h2d_timer, lookup_timer, bot_timer, top_timer;
    StageTimes times;
    i64 lookups_total = 0, cold_total = 0;
    double lookup_ms_total = 0;

    for (int i = 0; i < WARMUP_BATCHES + TIMED_BATCHES; i++) {
        size_t bi = cycle_start + i % cycle_len;
        auto& fb = batches[bi];
        double t0 = now_ms();

        // PCIe: row ids only (4 bytes per lookup); the rows themselves are read by the kernel
        h2d_timer.start(stream);
        CUDA_CHECK(cudaMemcpyAsync(d_offsets, fb.offsets, (num_bags + 1) * sizeof(int), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_rows, fb.rows, fb.num_lookups * sizeof(int), cudaMemcpyHostToDevice, stream));
        h2d_timer.stop(stream);

        // GPU: bottom MLP on the dense features
        bot_timer.start(stream);
        CUDA_CHECK(cudaMemcpyAsync(d_dense, dense_in[bi].data(), (size_t)cfg.batch_size * cfg.num_dense * sizeof(float),
                                   cudaMemcpyHostToDevice, stream));
        dense.bottom(d_dense, stream);
        bot_timer.stop(stream);

        // GPU: hot rows from the cache, cold rows over PCIe
        lookup_timer.start(stream);
        if (wide_rows) {
            CUDA_CHECK(launch_pool_zc_wide(d_cache, host_table_dev, d_remap, d_offsets, d_rows, num_bags, D, d_out,
                                           stream, wide_rows));
        } else {
            CUDA_CHECK(launch_pool_zc(d_cache, host_table_dev, d_remap, d_offsets, d_rows, num_bags, D, d_out, stream));
        }
        lookup_timer.stop(stream);

        top_timer.start(stream);
        dense.top_and_ctr(d_out, d_ctr, stream);
        top_timer.stop(stream);

        CUDA_CHECK(cudaStreamSynchronize(stream));
        double total = now_ms() - t0;

        if (i < 2) {
            string path = "data/" + impl + "_" + cfg.name + "_b" + to_string(i) + "_pooled.bin";
            dump_device(d_out, (size_t)num_bags * D, path);
            dump_device(d_out, (size_t)num_bags * D, string(wide_rows ? "zcw_b" : "zc_b") + to_string(i) + "_pooled.bin");
            dump_device(d_ctr, cfg.batch_size, "data/" + impl + "_" + cfg.name + "_b" + to_string(i) + "_ctr.bin");
        }
        if (i >= WARMUP_BATCHES) {
            float lookup_ms = lookup_timer.elapsed_ms();
            times["h2d"].push_back(h2d_timer.elapsed_ms());
            times["lookup"].push_back(lookup_ms);
            times["dense_bot"].push_back(bot_timer.elapsed_ms());
            times["interact_top"].push_back(top_timer.elapsed_ms());
            times["total"].push_back(total);
            lookups_total += fb.num_lookups;
            cold_total += cold_per_batch[bi];
            lookup_ms_total += lookup_ms;
        }
    }

    double hit_rate = 1.0 - (double)cold_total / lookups_total;
    double cold_mb = (double)cold_total * D * 4.0 / TIMED_BATCHES / 1e6;
    printf("hit rate %.3f, cold rows per batch %.0f\n", hit_rate, (double)cold_total / TIMED_BATCHES);
    printf("PCIe zero-copy reads per batch: %.2f MB; effective rate %.2f GB/s (cold bytes / lookup kernel time; "
           "includes the hot-row work)\n",
           cold_mb, (double)cold_total * D * 4.0 / (lookup_ms_total * 1e6));

    string variant = string("cache=") + argv[2];
    if (hot_file == nullptr) variant += " first-rows";
    append_results(csv, cfg, impl, variant, 1, times);

    free_flat_batches(batches);
    dense.destroy();
    cudaFreeHost(host_table);
    cudaFree(d_cache);
    cudaFree(d_remap);
    cudaFree(d_offsets);
    cudaFree(d_rows);
    cudaFree(d_out);
    cudaFree(d_dense);
    cudaFree(d_ctr);
    cudaStreamDestroy(stream);
    return 0;
}
