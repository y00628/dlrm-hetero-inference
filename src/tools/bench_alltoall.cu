// bench_alltoall: NCCL all-to-all bandwidth using the engine's exchange(), one thread per GPU.
// Usage: ./bin/bench_alltoall [K]   (default: all visible GPUs)
// For each message size S per peer, time = median of 20 runs (barrier to barrier).
//   algbw = K * S / time        (whole buffer of one rank, like nccl-tests)
//   busbw = (K - 1) * S / time  (bytes one rank sends to other GPUs)

#include <algorithm>
#include <cstdio>
#include <thread>
#include <vector>

#include "cuda_utils.h"
#include "exchange.h"
#include "shard.h"
#include "timing.h"

using namespace std;

static double median(vector<double> v) {
    sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int main(int argc, char** argv) {
    int K;
    CUDA_CHECK(cudaGetDeviceCount(&K));
    if (argc > 1) K = atoi(argv[1]);
    const int WARMUP = 5, ITERS = 20;

    vector<long long> sizes;  // bytes per peer
    for (long long b = 64 << 10; b <= (256LL << 20); b *= 2) sizes.push_back(b);
    long long max_n = sizes.back() / sizeof(float);

    // one table per rank and D = 1, so every chunk is Bs[p] floats
    ExchangeCtx ctx;
    ctx.K = K;
    ctx.D = 1;
    ctx.b0.resize(K);
    ctx.Bs.resize(K);
    ctx.Ms.assign(K, 1);
    ctx.comms.resize(K);
    vector<int> devs(K);
    for (int r = 0; r < K; r++) devs[r] = r;
    NCCL_CHECK(ncclCommInitAll(ctx.comms.data(), K, devs.data()));

    Barrier bar(K);
    vector<double> ms(sizes.size());

    auto rank_main = [&](int r) {
        CUDA_CHECK(cudaSetDevice(r));
        float *d_send, *d_recv;
        CUDA_CHECK(cudaMalloc(&d_send, K * max_n * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_recv, K * max_n * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_send, 0, K * max_n * sizeof(float)));
        cudaStream_t s;
        CUDA_CHECK(cudaStreamCreate(&s));

        for (size_t k = 0; k < sizes.size(); k++) {
            ExchangeCtx c = ctx;  // own copy, so no thread writes shared state
            int n = (int)(sizes[k] / sizeof(float));
            for (int p = 0; p < K; p++) {
                c.Bs[p] = n;
                c.b0[p] = p * n;
            }
            vector<double> t;
            for (int it = 0; it < WARMUP + ITERS; it++) {
                bar.wait();
                double t0 = now_ms();
                exchange(c, r, d_send, d_recv, s);
                CUDA_CHECK(cudaStreamSynchronize(s));
                bar.wait();
                if (it >= WARMUP) t.push_back(now_ms() - t0);
            }
            if (r == 0) ms[k] = median(t);
        }
        cudaFree(d_send);
        cudaFree(d_recv);
        cudaStreamDestroy(s);
    };

    vector<thread> threads;
    for (int r = 0; r < K; r++) threads.emplace_back(rank_main, r);
    for (auto& t : threads) t.join();
    for (int r = 0; r < K; r++) ncclCommDestroy(ctx.comms[r]);

    int version;
    ncclGetVersion(&version);
    printf("bench_alltoall: K=%d GPUs, NCCL %d\n", K, version);
    printf("%12s %10s %12s %12s\n", "bytes/peer", "time_ms", "algbw_GB/s", "busbw_GB/s");
    double peak = 0;
    for (size_t k = 0; k < sizes.size(); k++) {
        double alg = K * sizes[k] / ms[k] / 1e6;
        double bus = (K - 1) * sizes[k] / ms[k] / 1e6;
        peak = max(peak, bus);
        printf("%12lld %10.3f %12.2f %12.2f\n", sizes[k], ms[k], alg, bus);
    }
    printf("K=%d peak busbw %.2f GB/s\n", K, peak);
    return 0;
}
