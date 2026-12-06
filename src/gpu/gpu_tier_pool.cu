// gpu_tier_pool: hot rows cached in GPU memory, full table in host memory.
// Per batch: CPU threads split lookups into hot/cold and sum the cold rows of each bag (AVX2),
// one partial sum per bag crosses PCIe, and the GPU adds the hot rows on top.
//
// Usage: ./bin/gpu_tier_pool <config> <cache_fraction> [hot_file] [results.csv] [--overlap] [--dump-all-ctr]
//   cache_fraction  fraction of all rows kept on the GPU, e.g. 0.25
//   hot_file        int32 pairs (table, row), hottest first (from the hot-row profiler).
//                   Without it the first rows of each table are cached (for correctness tests).
// Runs the full model: the bottom MLP is launched before the CPU gather so it overlaps with it.
//
// --overlap pipelines batches: the CPU gathers batch i+1 while the GPU copies, pools and runs the dense stage of
// batch i. Results are then reported as impl "gpu_tier_pool_overlap" and "total" is the steady-state time per batch
// (gap between consecutive batch completions), not the latency of one batch. Without --overlap every batch finishes
// before the next one starts, as before. The pipeline can hide at most the GPU-side work behind the CPU gather,
// so the gain is small when the CPU gather dominates.
//
// --dump-all-ctr also writes the CTR of every batch (warm-up and timed) to data/<impl>_<config>_allctr.bin. Only the
// first two batches are dumped otherwise, and those are synchronized, so they never go through the pipelined path.
// Compare the serial and --overlap files with bin/check to test the pipeline on all batches.
// Writes data/gpu_tier_pool_<config>_b{0,1}_{pooled,ctr}.bin and appends to data/results.csv.

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "check.h"
#include "cold_pool.h"
#include "config.h"
#include "cuda_utils.h"
#include "dense.h"
#include "embedding.h"
#include "init.h"
#include "timing.h"
#include "trace.h"

using namespace std;
using i64 = long long;

// Global rows to cache, hottest first.
static vector<int> pick_cached_rows(const Config& cfg, const vector<i64>& base, i64 capacity,
                                    const char* hot_file) {
    vector<int> rows;
    rows.reserve(capacity);
    if (hot_file != nullptr) {
        FILE* f = fopen(hot_file, "rb");
        if (!f) {
            fprintf(stderr, "cannot open %s\n", hot_file);
            exit(1);
        }
        const size_t buf_pairs = 65536;
        vector<int> buf(buf_pairs * 2);
        while ((i64)rows.size() < capacity) {
            size_t to_read = min(buf_pairs, (size_t)(capacity - rows.size()));
            size_t n = fread(buf.data(), sizeof(int) * 2, to_read, f);
            if (n == 0) break;
            for (size_t i = 0; i < n; i++) {
                int tbl = buf[i * 2];
                int r = buf[i * 2 + 1];
                rows.push_back((int)(base[tbl] + r));
            }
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
    bool overlap = false, dump_all_ctr = false;
    for (int a = 3; a < argc; a++) {
        string arg = argv[a];
        if (arg == "--dump-all-ctr") {
            dump_all_ctr = true;
            continue;
        }
        if (arg == "--overlap") {
            overlap = true;
            continue;
        }
        if (arg.size() >= 4 && arg.substr(arg.size() - 4) == ".csv") {
            csv = arg;
        } else {
            hot_file = argv[a];
        }
    }
    int D = cfg.emb_dim;
    auto base = table_base(cfg);
    i64 total_rows = base[cfg.num_tables];

    // CPU tier: the full table in host memory
    float* host_table = (float*)malloc(total_rows * D * sizeof(float));
    if (!host_table) {
        fprintf(stderr, "cannot allocate %.2f GB of host memory\n", total_rows * D * 4.0 / 1e9);
        return 1;
    }
    for (int t = 0; t < cfg.num_tables; t++) {
        fill_table(cfg.seed, t, 0, cfg.rows[t], D, host_table + base[t] * D);
    }

    // GPU tier: cache of the chosen rows, and remap[global_row] = cache slot or -1
    i64 capacity = (i64)(fraction * total_rows);
    auto cached = pick_cached_rows(cfg, base, capacity, hot_file);
    i64 num_cached = cached.size();
    vector<int> remap(total_rows, -1);

    // GHC GPUs are shared: other users' processes can hold GPU memory
    size_t gpu_free, gpu_total;
    CUDA_CHECK(cudaMemGetInfo(&gpu_free, &gpu_total));
    printf("GPU memory: %.2f GB free of %.2f GB, cache needs %.2f GB\n", gpu_free / 1e9, gpu_total / 1e9,
           num_cached * D * 4.0 / 1e9);

    float* d_cache = nullptr;
    fflush(stdout);
    cudaError_t cache_err = cudaMalloc(&d_cache, max(num_cached, 1LL) * D * sizeof(float));
    if (cache_err != cudaSuccess) {
        fprintf(stderr, "CUDA cache allocation failed: %s; requested %.2f GB, previously free %.2f GB\n",
                cudaGetErrorString(cache_err), num_cached * D * 4.0 / 1e9, gpu_free / 1e9);
        // Read this process, not the parent shell: CUDA mappings consume address space.
        for (const char* path : {"/proc/self/status", "/proc/self/limits"}) {
            fprintf(stderr, "--- %s ---\n", path);
            FILE* f = fopen(path, "r");
            if (!f) { fprintf(stderr, "unavailable\n"); continue; }
            char line[1024];
            while (fgets(line, sizeof(line), f)) fputs(line, stderr);
            fclose(f);
        }
        fprintf(stderr, "Check address-space limits as well as GPU availability; free VRAM alone does not establish the cause.\n");
        return 1;
    }

    // Stream into d_cache in chunks to avoid allocating another 5 GB on host
    const i64 chunk_rows = 65536;
    vector<float> staging(chunk_rows * D);
    for (i64 s = 0; s < num_cached; s += chunk_rows) {
        i64 count = min(chunk_rows, num_cached - s);
        for (i64 i = 0; i < count; i++) {
            i64 slot = s + i;
            int r = cached[slot];
            remap[r] = (int)slot;
            memcpy(&staging[i * D], host_table + (i64)r * D, D * sizeof(float));
        }
        CUDA_CHECK(cudaMemcpy(d_cache + s * D, staging.data(), count * D * sizeof(float), cudaMemcpyHostToDevice));
    }
    vector<int>().swap(cached);
    vector<float>().swap(staging);
    printf("tables: %.2f GB in host memory, %lld rows (%.2f GB) cached on GPU\n", total_rows * D * 4.0 / 1e9,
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

    // Pinned staging buffers written by the CPU. Two sets: with --overlap the CPU fills one set for batch i while
    // the copies of batch i-1 may still be reading the other.
    int *h_hot_offsets[2], *h_hot_slots[2];
    float* h_cold_sum[2];
    for (int k = 0; k < 2; k++) {
        CUDA_CHECK(cudaMallocHost(&h_hot_offsets[k], (num_bags + 1) * sizeof(int)));
        CUDA_CHECK(cudaMallocHost(&h_hot_slots[k], max_lookups * sizeof(int)));
        CUDA_CHECK(cudaMallocHost(&h_cold_sum[k], (i64)num_bags * D * sizeof(float)));
    }

    // Dense features of every batch in one pinned array, so their copy is truly asynchronous
    const size_t dense_stride = (size_t)cfg.batch_size * cfg.num_dense;
    float* h_dense_all;
    CUDA_CHECK(cudaMallocHost(&h_dense_all, dense_in.size() * dense_stride * sizeof(float)));
    for (size_t b = 0; b < dense_in.size(); b++) memcpy(h_dense_all + b * dense_stride, dense_in[b].data(), dense_stride * sizeof(float));
    vector<vector<float>>().swap(dense_in);

    // Device buffers. One set is enough: everything GPU-side runs on one stream, so batch i+1 only touches a
    // buffer after batch i has finished with it.
    int *d_hot_offsets, *d_hot_slots;
    float *d_cold_sum, *d_out, *d_dense, *d_ctr;
    CUDA_CHECK(cudaMalloc(&d_hot_offsets, (num_bags + 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_hot_slots, max_lookups * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_cold_sum, (i64)num_bags * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, (i64)num_bags * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dense, dense_stride * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ctr, cfg.batch_size * sizeof(float)));

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    dense.set_stream(stream);

    // Every iteration gets its own events: with --overlap several batches are in flight at once
    struct IterEvents {
        cudaEvent_t h2d0, h2d1, bot0, bot1, lk0, lk1, top0, top1, done;
    };
    const int total_iters = WARMUP_BATCHES + TIMED_BATCHES;
    vector<IterEvents> ev(total_iters);
    for (auto& e : ev) {
        for (cudaEvent_t* pe : {&e.h2d0, &e.h2d1, &e.bot0, &e.bot1, &e.lk0, &e.lk1, &e.top0, &e.top1, &e.done})
            CUDA_CHECK(cudaEventCreate(pe));
    }
    auto elapsed = [](cudaEvent_t a, cudaEvent_t b) {
        float ms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
        return (double)ms;
    };

    vector<double> cpu_ms_all(total_iters, 0.0), wall_all(total_iters, 0.0);
    float* h_ctr_all = nullptr;  // CTR of every batch, copied back asynchronously (only with --dump-all-ctr)
    if (dump_all_ctr) CUDA_CHECK(cudaMallocHost(&h_ctr_all, (size_t)total_iters * cfg.batch_size * sizeof(float)));
    long long hot_total = 0, cold_total = 0;
    double pcie_bytes = 0;
    printf("mode: %s\n", overlap ? "overlap (CPU gathers batch i+1 while the GPU runs batch i)" : "serial");

    for (int i = 0; i < total_iters; i++) {
        int bi = cycle_start + i % cycle_len;
        auto& fb = batches[bi];
        IterEvents& e = ev[i];
        const int hs = overlap ? i % 2 : 0;  // host staging set for this batch
        double t0 = now_ms();

        // The copies of batch i-2 read this staging set; wait until they are done before the CPU overwrites it
        if (overlap && i >= 2) CUDA_CHECK(cudaEventSynchronize(ev[i - 2].h2d1));

        // GPU: bottom MLP on the dense features, running while the CPU gathers cold rows below
        CUDA_CHECK(cudaEventRecord(e.bot0, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_dense, h_dense_all + (size_t)bi * dense_stride, dense_stride * sizeof(float),
                                   cudaMemcpyHostToDevice, stream));
        dense.bottom(d_dense, stream);
        CUDA_CHECK(cudaEventRecord(e.bot1, stream));

        // CPU: split hot/cold and pool cold rows into the staging set
        long long num_cold = 0;
        int num_hot = split_and_pool(fb.offsets, fb.rows, num_bags, remap.data(), host_table, D, h_hot_offsets[hs],
                                     h_hot_slots[hs], h_cold_sum[hs], &num_cold);
        cpu_ms_all[i] = now_ms() - t0;

        // PCIe: hot slots and one partial sum per bag
        CUDA_CHECK(cudaEventRecord(e.h2d0, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_hot_offsets, h_hot_offsets[hs], (num_bags + 1) * sizeof(int), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_hot_slots, h_hot_slots[hs], num_hot * sizeof(int), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_cold_sum, h_cold_sum[hs], (i64)num_bags * D * sizeof(float), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaEventRecord(e.h2d1, stream));

        // GPU: out = cold partial sum + hot rows from the cache
        CUDA_CHECK(cudaEventRecord(e.lk0, stream));
        launch_pool(d_cache, d_hot_offsets, d_hot_slots, num_bags, D, d_cold_sum, d_out, stream);
        CUDA_CHECK(cudaEventRecord(e.lk1, stream));

        CUDA_CHECK(cudaEventRecord(e.top0, stream));
        dense.top_and_ctr(d_out, d_ctr, stream);
        CUDA_CHECK(cudaEventRecord(e.top1, stream));
        if (dump_all_ctr)
            CUDA_CHECK(cudaMemcpyAsync(h_ctr_all + (size_t)i * cfg.batch_size, d_ctr, cfg.batch_size * sizeof(float),
                                       cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaEventRecord(e.done, stream));

        // Serial mode finishes every batch before starting the next; overlap mode only does so for the dumped ones
        if (!overlap || i < 2) CUDA_CHECK(cudaStreamSynchronize(stream));
        wall_all[i] = now_ms() - t0;

        if (i < 2) {
            string pre = overlap ? "data/gpu_tier_pool_overlap_" : "data/gpu_tier_pool_";
            string path = pre + cfg.name + "_b" + to_string(i) + "_pooled.bin";
            dump_device(d_out, (size_t)num_bags * D, path);
            dump_device(d_out, (size_t)num_bags * D, string(overlap ? "tierov_b" : "tier_b") + to_string(i) + "_pooled.bin");
            dump_device(d_ctr, cfg.batch_size, pre + cfg.name + "_b" + to_string(i) + "_ctr.bin");
        }
        if (i >= WARMUP_BATCHES) {
            hot_total += num_hot;
            cold_total += num_cold;
            pcie_bytes += (num_bags + 1 + num_hot) * 4.0 + (double)num_bags * D * 4.0;
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (dump_all_ctr) {
        string path = string(overlap ? "data/gpu_tier_pool_overlap_" : "data/gpu_tier_pool_") + cfg.name + "_allctr.bin";
        write_dump(path, h_ctr_all, (size_t)total_iters * cfg.batch_size);
        printf("wrote %s (CTR of all %d batches)\n", path.c_str(), total_iters);
        cudaFreeHost(h_ctr_all);
    }

    StageTimes times;
    for (int i = WARMUP_BATCHES; i < total_iters; i++) {
        times["cpu_gather"].push_back(cpu_ms_all[i]);
        times["h2d"].push_back(elapsed(ev[i].h2d0, ev[i].h2d1));
        times["lookup"].push_back(elapsed(ev[i].lk0, ev[i].lk1));
        times["dense_bot"].push_back(elapsed(ev[i].bot0, ev[i].bot1));
        times["interact_top"].push_back(elapsed(ev[i].top0, ev[i].top1));
        // overlap: steady-state time per batch = gap between consecutive completions on the GPU
        times["total"].push_back(overlap ? elapsed(ev[i - 1].done, ev[i].done) : wall_all[i]);
    }
    {
        vector<double> t = times["total"];
        sort(t.begin(), t.end());
        printf("%s: median %.2f ms/batch (B=%d)%s -> %.0f samples/s\n", cfg.name.c_str(), t[t.size() / 2], cfg.batch_size,
               overlap ? " steady state" : "", cfg.batch_size / (t[t.size() / 2] / 1000.0));
    }

    double hit_rate = (double)hot_total / (hot_total + cold_total);
    double raw_cold_mb = (double)cold_total * D * 4.0 / TIMED_BATCHES / 1e6;
    printf("hit rate %.3f, cold rows per batch %.0f\n", hit_rate, (double)cold_total / TIMED_BATCHES);
    double partial_mb = (double)num_bags * D * sizeof(float) / 1e6;
    double metadata_mb = ((double)num_bags + 1 + (double)hot_total / TIMED_BATCHES) * sizeof(int) / 1e6;
    printf("H2D payload per batch: %.2f MB total; %.2f MB cold partial sums; %.2f MB hot IDs + offsets\n",
           pcie_bytes / TIMED_BATCHES / 1e6, partial_mb, metadata_mb);
    printf("Unpooled cold-vector payload per batch: %.2f MB (metadata excluded)\n", raw_cold_mb);
    printf("Payloads are calculated buffer bytes, not measured PCIe bus traffic. Partial sums include zero vectors for all-hot bags.\n");

    string variant = string("cache=") + argv[2];
    if (hot_file == nullptr) variant += " first-rows";
    append_results(csv, cfg, overlap ? "gpu_tier_pool_overlap" : "gpu_tier_pool", variant, 1, times);

    free_flat_batches(batches);
    dense.destroy();
    free(host_table);
    for (int k = 0; k < 2; k++) {
        cudaFreeHost(h_hot_offsets[k]);
        cudaFreeHost(h_hot_slots[k]);
        cudaFreeHost(h_cold_sum[k]);
    }
    cudaFreeHost(h_dense_all);
    for (auto& e : ev) {
        for (cudaEvent_t pe : {e.h2d0, e.h2d1, e.bot0, e.bot1, e.lk0, e.lk1, e.top0, e.top1, e.done}) cudaEventDestroy(pe);
    }
    cudaFree(d_cache);
    cudaFree(d_hot_offsets);
    cudaFree(d_hot_slots);
    cudaFree(d_cold_sum);
    cudaFree(d_out);
    cudaFree(d_dense);
    cudaFree(d_ctr);
    cudaStreamDestroy(stream);
    return 0;
}
