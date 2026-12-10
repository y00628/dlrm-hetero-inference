// gpu_e2e: all tables resident in GPU memory, full model (embedding + cuBLAS dense stage).
// Usage: ./bin/gpu_e2e configs/small.cfg [results.csv]
// Writes data/gpu_e2e_<config>_b{0,1}_{pooled,ctr}.bin and appends to data/results.csv.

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

using namespace std;
using i64 = long long;

int main(int argc, char** argv) {
    if (argc < 2 || argc > 3) {
        printf("usage: %s <config> [results.csv]\n", argv[0]);
        return 1;
    }
    Config cfg = load_config(argv[1]);
    string csv = (argc >= 3) ? argv[2] : "data/results.csv";
    int B = cfg.batch_size, D = cfg.emb_dim;
    auto base = table_base(cfg);
    i64 total_rows = base[cfg.num_tables];

    float* d_table;
    CUDA_CHECK(cudaMalloc(&d_table, total_rows * D * sizeof(float)));
    for (int t = 0; t < cfg.num_tables; t++) {
        vector<float> h(cfg.rows[t] * D);
        fill_table(cfg.seed, t, 0, cfg.rows[t], D, h.data());
        CUDA_CHECK(cudaMemcpy(d_table + base[t] * D, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice));
    }
    printf("tables: %.2f GB on GPU\n", total_rows * D * 4.0 / 1e9);

    DenseStage dense;
    dense.init(cfg);

    Trace tr = load_trace(cfg.trace_file);
    // Keep the dense features; flatten_trace only needs the indices.
    vector<vector<float>> dense_in;
    vector<const float*> dense_ptr;
    for (auto& b : tr.batches) dense_in.push_back(b.dense);
    auto batches = flatten_trace(tr, base);
    tr.batches.clear();

    int* pinned_idx = nullptr;
    float* pinned_dense = nullptr;
    // Stage every batch in pinned host memory so H2D is DMA, as in mgpu_table.cu (pageable copies
    // ran at ~4.8 GB/s vs ~12.3 GB/s pinned and inflated h2d by ~1.9x).
    {
        size_t n_ints = 0;
        for (const auto& fb : batches) n_ints += (size_t)fb.num_bags + 1 + fb.num_lookups;
        int* h_idx;
        float* h_dense;
        size_t dense_per = dense_in.empty() ? 0 : dense_in[0].size();
        CUDA_CHECK(cudaMallocHost(&h_idx, n_ints * sizeof(int)));
        CUDA_CHECK(cudaMallocHost(&h_dense, dense_per * dense_in.size() * sizeof(float)));
        size_t pos = 0;
        for (size_t i = 0; i < batches.size(); i++) {
            FlatBatch& fb = batches[i];
            memcpy(h_idx + pos, fb.offsets, (fb.num_bags + 1) * sizeof(int));
            free(fb.offsets);
            fb.offsets = h_idx + pos;
            pos += fb.num_bags + 1;
            memcpy(h_idx + pos, fb.rows, fb.num_lookups * sizeof(int));
            free(fb.rows);
            fb.rows = h_idx + pos;
            pos += fb.num_lookups;
            memcpy(h_dense + i * dense_per, dense_in[i].data(), dense_per * sizeof(float));
            vector<float>().swap(dense_in[i]);
            dense_in[i].shrink_to_fit();
        }
        pinned_idx = h_idx;
        pinned_dense = h_dense;
        dense_ptr.resize(batches.size());
        for (size_t i = 0; i < batches.size(); i++) dense_ptr[i] = h_dense + i * dense_per;
    }

    int num_bags = batches[0].num_bags;
    int max_lookups = 0;
    for (const auto& fb : batches) max_lookups = max(max_lookups, fb.num_lookups);

    int *d_offsets, *d_rows;
    float *d_out, *d_dense, *d_ctr;
    CUDA_CHECK(cudaMalloc(&d_offsets, (num_bags + 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_rows, max_lookups * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_out, (i64)num_bags * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dense, (i64)B * cfg.num_dense * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ctr, B * sizeof(float)));

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    dense.set_stream(stream);
    GpuTimer h2d_timer, lookup_timer, bot_timer, top_timer;
    StageTimes times;

    for (int i = 0; i < WARMUP_BATCHES + TIMED_BATCHES; i++) {
        int bi = i % batches.size();
        auto& fb = batches[bi];
        double t0 = now_ms();

        h2d_timer.start(stream);
        CUDA_CHECK(cudaMemcpyAsync(d_offsets, fb.offsets, (num_bags + 1) * sizeof(int), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_rows, fb.rows, fb.num_lookups * sizeof(int), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_dense, dense_ptr[bi], (size_t)B * cfg.num_dense * sizeof(float),
                                   cudaMemcpyHostToDevice, stream));
        h2d_timer.stop(stream);

        lookup_timer.start(stream);
        launch_pool(d_table, d_offsets, d_rows, num_bags, D, nullptr, d_out, stream);
        lookup_timer.stop(stream);

        bot_timer.start(stream);
        dense.bottom(d_dense, stream);
        bot_timer.stop(stream);

        top_timer.start(stream);
        dense.top_and_ctr(d_out, d_ctr, stream);
        top_timer.stop(stream);

        CUDA_CHECK(cudaStreamSynchronize(stream));
        double total = now_ms() - t0;

        if (i < 2) {
            string p = "data/gpu_e2e_" + cfg.name + "_b" + to_string(i);
            dump_device(d_out, (size_t)num_bags * D, p + "_pooled.bin");
            dump_device(d_ctr, B, p + "_ctr.bin");
        }
        if (i >= WARMUP_BATCHES) {
            times["h2d"].push_back(h2d_timer.elapsed_ms());
            times["lookup"].push_back(lookup_timer.elapsed_ms());
            times["dense_bot"].push_back(bot_timer.elapsed_ms());
            times["interact_top"].push_back(top_timer.elapsed_ms());
            times["total"].push_back(total);
        }
    }

    vector<double> tot = times["total"];
    sort(tot.begin(), tot.end());
    printf("%s: median %.2f ms/batch (B=%d) -> %.0f samples/s\n", cfg.name.c_str(), tot[tot.size() / 2], B,
           B / (tot[tot.size() / 2] / 1000.0));
    append_results(csv, cfg, "gpu_e2e", "", 1, times);

    cudaFreeHost(pinned_idx);  // batches point into it, so no free_flat_batches
    cudaFreeHost(pinned_dense);
    dense.destroy();
    cudaFree(d_table);
    cudaFree(d_offsets);
    cudaFree(d_rows);
    cudaFree(d_out);
    cudaFree(d_dense);
    cudaFree(d_ctr);
    cudaStreamDestroy(stream);
    return 0;
}
