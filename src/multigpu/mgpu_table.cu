// mgpu_table: table-wise sharding over K GPUs, one thread per GPU.
// -DMGPU_EMUL: all ranks on GPU 0, exchange by D2D copies (correctness only).
// Usage: ./bin/mgpu_table_{emul,nccl} <config> [results.csv] [--gpus K]
// Stage times are the max over ranks, so they do not add up to total.

#include <algorithm>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>

#include "check.h"
#include "config.h"
#include "cuda_utils.h"
#include "dense.h"
#include "embedding.h"
#include "exchange.h"
#include "init.h"
#include "shard.h"
#include "timing.h"
#include "trace.h"

using namespace std;
using i64 = long long;

#ifdef MGPU_EMUL
const string IMPL = "mgpu_table_emul";
#else
const string IMPL = "mgpu_table_nccl";
#endif

const vector<string> STAGES = {"h2d", "lookup", "exchange", "dense_bot", "interact_top", "total"};

static double median(vector<double> v) {
    sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int main(int argc, char** argv) {
    if (argc < 2) {
        printf("usage: %s <config> [results.csv] [--gpus K]\n", argv[0]);
        return 1;
    }
    Config cfg = load_config(argv[1]);
    string csv = "data/results.csv";
#ifdef MGPU_EMUL
    int K = 2;
#else
    int K;
    CUDA_CHECK(cudaGetDeviceCount(&K));
#endif
    for (int a = 2; a < argc; a++) {
        string arg = argv[a];
        if (arg == "--gpus" && a + 1 < argc) {
            K = atoi(argv[++a]);
        } else if (arg.size() > 4 && arg.substr(arg.size() - 4) == ".csv") {
            csv = arg;
        } else {
            printf("unknown argument %s (the tiered cache is not supported yet)\n", argv[a]);
            return 1;
        }
    }

    int B = cfg.batch_size, M = cfg.num_tables, D = cfg.emb_dim, nd = cfg.num_dense;
    Placement pl = make_placement(M, K);
    ExchangeCtx ctx = make_exchange_ctx(pl, B, D);
    Barrier bar(K);
    ctx.barrier = &bar;

    Trace tr = load_trace(cfg.trace_file);
    int nb = (int)tr.batches.size();

#ifndef MGPU_EMUL
    vector<int> devs(K);
    for (int r = 0; r < K; r++) devs[r] = r;
    NCCL_CHECK(ncclCommInitAll(ctx.comms.data(), K, devs.data()));
#endif

    // times[r][stage][batch], written only by rank r
    vector<vector<vector<double>>> times(K, vector<vector<double>>(STAGES.size()));
    // full-batch dumps, each rank fills its slice
    vector<float> h_pooled((size_t)B * M * D), h_ctr(B);

    auto rank_main = [&](int r) {
#ifdef MGPU_EMUL
        CUDA_CHECK(cudaSetDevice(0));
#else
        CUDA_CHECK(cudaSetDevice(r));
#endif
        const vector<int>& ts = pl.tables[r];
        int Mr = ctx.Ms[r], Br = ctx.Bs[r], b0 = ctx.b0[r];

        // own tables only
        vector<i64> base = shard_base(cfg, pl, r);
        float* d_table;
        CUDA_CHECK(cudaMalloc(&d_table, base[Mr] * D * sizeof(float)));
        for (int j = 0; j < Mr; j++) {
            vector<float> h(cfg.rows[ts[j]] * D);
            fill_table(cfg.seed, ts[j], 0, cfg.rows[ts[j]], D, h.data());
            CUDA_CHECK(cudaMemcpy(d_table + base[j] * D, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice));
        }

        // dense stage on B_r samples
        Config local_cfg = cfg;
        local_cfg.batch_size = Br;
        DenseStage dense;
        dense.init(local_cfg);

        vector<FlatBatch> batches = flatten_shard(tr, cfg, pl, r);
        vector<vector<float>> dense_in = slice_dense(tr, b0, Br);
        bar.wait();
        if (r == 0) vector<Batch>().swap(tr.batches);  // all ranks have flattened

        int max_lookups = 0;
        for (const auto& fb : batches) max_lookups = max(max_lookups, fb.num_lookups);

        int *d_offsets, *d_rows;
        float *d_send, *d_recv, *d_pooled, *d_dense, *d_ctr;
        CUDA_CHECK(cudaMalloc(&d_offsets, (B * Mr + 1) * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_rows, max(max_lookups, 1) * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_send, (i64)B * Mr * D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_recv, (i64)Br * M * D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pooled, (i64)Br * M * D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_dense, (i64)Br * nd * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ctr, Br * sizeof(float)));
        UnpackPlan up = make_unpack_plan(ctx, pl, r);
        ctx.d_send[r] = d_send;
        CUDA_CHECK(cudaEventCreate(&ctx.lookup_done[r]));

        // dense stream: bottom MLP; sparse stream: lookup, exchange, top MLP
        cudaStream_t s_dense, s_sparse;
        CUDA_CHECK(cudaStreamCreate(&s_dense));
        CUDA_CHECK(cudaStreamCreate(&s_sparse));
        cudaEvent_t bot_done;
        CUDA_CHECK(cudaEventCreate(&bot_done));
        GpuTimer h2d_timer, lookup_timer, ex_timer, bot_timer, top_timer;

        for (int i = 0; i < WARMUP_BATCHES + TIMED_BATCHES; i++) {
            int bi = i % nb;
            FlatBatch& fb = batches[bi];
            bar.wait();
            double t0 = now_ms();

            CUDA_CHECK(cudaMemcpyAsync(d_dense, dense_in[bi].data(), (size_t)Br * nd * sizeof(float),
                                       cudaMemcpyHostToDevice, s_dense));
            bot_timer.start(s_dense);
            dense.set_stream(s_dense);  // cuBLAS uses the handle's stream
            dense.bottom(d_dense, s_dense);
            bot_timer.stop(s_dense);
            CUDA_CHECK(cudaEventRecord(bot_done, s_dense));

            h2d_timer.start(s_sparse);
            CUDA_CHECK(cudaMemcpyAsync(d_offsets, fb.offsets, (fb.num_bags + 1) * sizeof(int),
                                       cudaMemcpyHostToDevice, s_sparse));
            CUDA_CHECK(cudaMemcpyAsync(d_rows, fb.rows, fb.num_lookups * sizeof(int), cudaMemcpyHostToDevice,
                                       s_sparse));
            h2d_timer.stop(s_sparse);

            lookup_timer.start(s_sparse);
            launch_pool(d_table, d_offsets, d_rows, fb.num_bags, D, nullptr, d_send, s_sparse);
            lookup_timer.stop(s_sparse);

            ex_timer.start(s_sparse);
            exchange(ctx, r, d_send, d_recv, s_sparse);
            launch_unpack(up, d_recv, d_pooled, s_sparse);
            ex_timer.stop(s_sparse);

            CUDA_CHECK(cudaStreamWaitEvent(s_sparse, bot_done, 0));
            top_timer.start(s_sparse);
            dense.set_stream(s_sparse);
            dense.top_and_ctr(d_pooled, d_ctr, s_sparse);
            top_timer.stop(s_sparse);

            // needed: next bottom() overwrites d_bot_out, emul peers read d_send
            CUDA_CHECK(cudaStreamSynchronize(s_sparse));
            CUDA_CHECK(cudaStreamSynchronize(s_dense));
            double total = now_ms() - t0;

            if (i < 2) {
                CUDA_CHECK(cudaMemcpy(h_pooled.data() + (size_t)b0 * M * D, d_pooled, (size_t)Br * M * D * sizeof(float),
                                      cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(h_ctr.data() + b0, d_ctr, Br * sizeof(float), cudaMemcpyDeviceToHost));
                bar.wait();
                if (r == 0) {
                    string p = "data/" + IMPL + "_" + cfg.name + "_b" + to_string(i);
                    write_dump(p + "_pooled.bin", h_pooled.data(), h_pooled.size());
                    write_dump(p + "_ctr.bin", h_ctr.data(), h_ctr.size());
                }
            }
            if (i >= WARMUP_BATCHES) {
                times[r][0].push_back(h2d_timer.elapsed_ms());
                times[r][1].push_back(lookup_timer.elapsed_ms());
                times[r][2].push_back(ex_timer.elapsed_ms());
                times[r][3].push_back(bot_timer.elapsed_ms());
                times[r][4].push_back(top_timer.elapsed_ms());
                times[r][5].push_back(total);
            }
        }
        bar.wait();  // peers done reading d_send

        free_flat_batches(batches);
        free_unpack_plan(up);
        dense.destroy();
        cudaFree(d_table);
        cudaFree(d_offsets);
        cudaFree(d_rows);
        cudaFree(d_send);
        cudaFree(d_recv);
        cudaFree(d_pooled);
        cudaFree(d_dense);
        cudaFree(d_ctr);
        cudaEventDestroy(bot_done);
        cudaEventDestroy(ctx.lookup_done[r]);
        cudaStreamDestroy(s_dense);
        cudaStreamDestroy(s_sparse);
    };

    vector<thread> threads;
    for (int r = 0; r < K; r++) threads.emplace_back(rank_main, r);
    for (auto& t : threads) t.join();

#ifndef MGPU_EMUL
    for (int r = 0; r < K; r++) ncclCommDestroy(ctx.comms[r]);
#endif

    // slowest rank per stage and batch
    StageTimes st;
    for (size_t s = 0; s < STAGES.size(); s++) {
        for (int i = 0; i < TIMED_BATCHES; i++) {
            double m = 0;
            for (int r = 0; r < K; r++) m = max(m, times[r][s][i]);
            st[STAGES[s]].push_back(m);
        }
    }

    double tot = median(st["total"]);
    printf("%s %s K=%d: median %.2f ms/batch (B=%d) -> %.0f samples/s\n", IMPL.c_str(), cfg.name.c_str(), K, tot, B,
           B / (tot / 1000.0));
    printf("  exchange: %.2f MB/batch across GPUs\n", cross_gpu_bytes(ctx) / 1e6);
    for (int r = 0; r < K; r++)
        printf("  rank %d: %d tables, %d samples, lookup %.3f ms, exchange %.3f ms\n", r, ctx.Ms[r], ctx.Bs[r],
               median(times[r][1]), median(times[r][2]));
#ifdef MGPU_EMUL
    printf("  (emul: all ranks share one GPU, times are not scaling results)\n");
#endif
    append_results(csv, cfg, IMPL, "", K, st);
    return 0;
}
