// mgpu_table: table-wise (default) or row-wise sharding over K GPUs, one thread per GPU.
// -DMGPU_EMUL: all ranks on GPU 0, exchange by D2D copies (correctness only).
// Usage: ./bin/mgpu_table_{emul,nccl} <config> [results.csv] [--gpus K] [--serial] [--rowwise] [--split-exchange]
//   --serial   bottom MLP on the sparse stream too (no overlap); CSV variant "serial"
//   --rowwise  every rank owns a slice of rows of every table; reduce-scatter instead of all-to-all
//   --split-exchange   every rank waits on the host until all lookups are done, then starts the exchange; stage
//               "peer_wait" is that wait and "exchange" is then the transfer (+ unpack) alone. The extra sync changes
//               total time, so compare these runs only with each other; CSV variant "split" / "serial-split"
// Stage times are the max over ranks, so they do not add up to total.

#include <algorithm>
#include <cstdio>
#include <cstring>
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
const string BACKEND = "emul";
#else
const string BACKEND = "nccl";
#endif

// embedding = lookup start to exchange end on one rank (then max over ranks), so waiting is not counted twice
const vector<string> STAGES = {"h2d", "lookup", "exchange", "dense_bot", "interact_top", "total", "embedding"};

static double median(vector<double> v) {
    sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int main(int argc, char** argv) {
    if (argc < 2) {
        printf("usage: %s <config> [results.csv] [--gpus K] [--serial] [--rowwise] [--split-exchange]\n", argv[0]);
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
    bool serial = false, rowwise = false, split = false;
    for (int a = 2; a < argc; a++) {
        string arg = argv[a];
        if (arg == "--gpus" && a + 1 < argc) {
            K = atoi(argv[++a]);
        } else if (arg == "--serial") {
            serial = true;
        } else if (arg == "--rowwise") {
            rowwise = true;
        } else if (arg == "--split-exchange") {
            split = true;
        } else if (arg.size() > 4 && arg.substr(arg.size() - 4) == ".csv") {
            csv = arg;
        } else {
            printf("unknown argument %s (the tiered cache is not supported yet)\n", argv[a]);
            return 1;
        }
    }

    int B = cfg.batch_size, M = cfg.num_tables, D = cfg.emb_dim, nd = cfg.num_dense;
    const string IMPL = (rowwise ? "mgpu_row_" : "mgpu_table_") + BACKEND;
    if (rowwise && B % K != 0) {
        printf("row-wise needs batch_size %% K == 0 (B = %d, K = %d)\n", B, K);
        return 1;
    }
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
    vector<string> stages = STAGES;
    if (split) stages.push_back("peer_wait");
    vector<vector<vector<double>>> times(K, vector<vector<double>>(stages.size()));
    // full-batch dumps, each rank fills its slice
    vector<float> h_pooled((size_t)B * M * D), h_ctr(B);

    auto rank_main = [&](int r) {
#ifdef MGPU_EMUL
        CUDA_CHECK(cudaSetDevice(0));
#else
        CUDA_CHECK(cudaSetDevice(r));
#endif
        const vector<int>& ts = pl.tables[r];
        int Br = ctx.Bs[r], b0 = ctx.b0[r];
        int Mr = rowwise ? M : ctx.Ms[r];  // tables (or row slices of tables) on this rank

        // table-wise: own tables; row-wise: own row slice of every table
        vector<i64> base = rowwise ? row_shard_base(cfg, K, r) : shard_base(cfg, pl, r);
        float* d_table;
        CUDA_CHECK(cudaMalloc(&d_table, max(base[Mr], 1LL) * D * sizeof(float)));
        for (int j = 0; j < Mr; j++) {
            int t = rowwise ? j : ts[j];
            int row0 = 0, row1 = (int)cfg.rows[t];
            if (rowwise) split_range((int)cfg.rows[t], K, r, row0, row1);
            vector<float> h((i64)(row1 - row0) * D);
            fill_table(cfg.seed, t, row0, row1 - row0, D, h.data());
            CUDA_CHECK(cudaMemcpy(d_table + base[j] * D, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice));
        }

        // dense stage on B_r samples
        Config local_cfg = cfg;
        local_cfg.batch_size = Br;
        DenseStage dense;
        dense.init(local_cfg);

        vector<FlatBatch> batches = rowwise ? flatten_rows(tr, cfg, K, r) : flatten_shard(tr, cfg, pl, r);
        vector<vector<float>> dense_in = slice_dense(tr, b0, Br);
        bar.wait();
        if (r == 0) vector<Batch>().swap(tr.batches);  // all ranks have flattened

        // Move all batches into pinned host memory so the H2D copies are DMA
        // (pageable copies from K threads were slow and noisy on the 8-GPU node)
        size_t n_ints = 0;
        for (const auto& fb : batches) n_ints += fb.num_bags + 1 + fb.num_lookups;
        int* h_idx;
        float* h_dense;
        CUDA_CHECK(cudaMallocHost(&h_idx, n_ints * sizeof(int)));
        CUDA_CHECK(cudaMallocHost(&h_dense, (size_t)nb * Br * nd * sizeof(float)));
        size_t pos = 0;
        for (int i = 0; i < nb; i++) {
            FlatBatch& fb = batches[i];
            memcpy(h_idx + pos, fb.offsets, (fb.num_bags + 1) * sizeof(int));
            free(fb.offsets);
            fb.offsets = h_idx + pos;
            pos += fb.num_bags + 1;
            memcpy(h_idx + pos, fb.rows, fb.num_lookups * sizeof(int));
            free(fb.rows);
            fb.rows = h_idx + pos;
            pos += fb.num_lookups;
            memcpy(h_dense + (size_t)i * Br * nd, dense_in[i].data(), (size_t)Br * nd * sizeof(float));
        }
        vector<vector<float>>().swap(dense_in);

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

        // dense stream: bottom MLP; sparse stream: lookup, exchange, top MLP. --serial: one stream for both.
        cudaStream_t s_dense, s_sparse;
        CUDA_CHECK(cudaStreamCreate(&s_sparse));
        if (serial)
            s_dense = s_sparse;
        else
            CUDA_CHECK(cudaStreamCreate(&s_dense));
        cudaEvent_t bot_done;
        CUDA_CHECK(cudaEventCreate(&bot_done));
        GpuTimer h2d_timer, lookup_timer, ex_timer, bot_timer, top_timer;

        for (int i = 0; i < WARMUP_BATCHES + TIMED_BATCHES; i++) {
            int bi = i % nb;
            FlatBatch& fb = batches[bi];
            bar.wait();
            double t0 = now_ms();

            CUDA_CHECK(cudaMemcpyAsync(d_dense, h_dense + (size_t)bi * Br * nd, (size_t)Br * nd * sizeof(float),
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

            // host time from this rank's lookup being done to every rank's lookup being done
            double peer_wait = 0;
            if (split) {
                CUDA_CHECK(cudaStreamSynchronize(s_sparse));
                double w0 = now_ms();
                bar.wait();
                peer_wait = now_ms() - w0;
            }

            ex_timer.start(s_sparse);
            if (rowwise) {
                reduce_scatter(ctx, r, M, d_send, d_pooled, s_sparse);
            } else {
                exchange(ctx, r, d_send, d_recv, s_sparse);
                launch_unpack(up, d_recv, d_pooled, s_sparse);
            }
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
                float emb = 0;
                CUDA_CHECK(cudaEventElapsedTime(&emb, lookup_timer.start_ev, ex_timer.stop_ev));
                times[r][6].push_back(emb);
                if (split) times[r][7].push_back(peer_wait);
            }
        }
        bar.wait();  // peers done reading d_send

        cudaFreeHost(h_idx);  // batches point into h_idx, so no free_flat_batches
        cudaFreeHost(h_dense);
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
        if (!serial) cudaStreamDestroy(s_dense);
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
    for (size_t s = 0; s < stages.size(); s++) {
        for (int i = 0; i < TIMED_BATCHES; i++) {
            double m = 0;
            for (int r = 0; r < K; r++) m = max(m, times[r][s][i]);
            st[stages[s]].push_back(m);
        }
    }

    double tot = median(st["total"]);
    printf("%s %s K=%d%s%s: median %.2f ms/batch (B=%d) -> %.0f samples/s\n", IMPL.c_str(), cfg.name.c_str(), K,
           serial ? " serial" : "", split ? " split" : "", tot, B, B / (tot / 1000.0));
    i64 bytes = rowwise ? rowwise_cross_bytes(ctx, M) : cross_gpu_bytes(ctx);
    printf("  exchange: %.2f MB/batch across GPUs\n", bytes / 1e6);
    for (int r = 0; r < K; r++) {
        printf("  rank %d: %d tables, %d samples, lookup %.3f ms, exchange %.3f ms, embedding %.3f ms", r,
               rowwise ? M : ctx.Ms[r], ctx.Bs[r], median(times[r][1]), median(times[r][2]), median(times[r][6]));
        if (split) printf(", peer wait %.3f ms", median(times[r][7]));
        printf("\n");
    }
#ifdef MGPU_EMUL
    printf("  (emul: all ranks share one GPU, times are not scaling results)\n");
#endif
    string variant = serial ? (split ? "serial-split" : "serial") : (split ? "split" : "");
    append_results(csv, cfg, IMPL, variant, K, st);
    return 0;
}
