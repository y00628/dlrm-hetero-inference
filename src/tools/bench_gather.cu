// bench_gather: how fast can a GPU kernel gather embedding rows from host memory over PCIe (zero-copy), and what
// limits it? bench_pcie measures one number, a sequential stream; this measures row gathers, which is what the
// zero-copy tier does with every cold lookup.
//
// Usage: ./bin/bench_gather [table_mb] [num_rows] [bag_size] [only_D]
//   table_mb   table size in MB (default 2048; must be far above the 4 MB L2 so reads miss the cache)
//   num_rows   rows gathered per kernel launch (default 1048576)
//   bag_size   rows per bag for the pooling kernel (default 32, the 'small' config)
//   only_D     run just this row width (default 0 = all). A table larger than GPU memory (e.g. 49000 MB for `large`) skips the
//              vram reference rows; use only_D 64 there, since every width allocates and fills the whole host table
//
// For each row width D (floats) and each index pattern (sequential, uniform random) it times:
//   pool      launch_pool from embedding.cu: one warp per bag, one row at a time, scalar loads (the all-GPU kernel)
//   wide      a plain gather (out[i] = table[rows[i]]) with float4 loads and 4 rows in flight per thread
//   zc        pool_zc_kernel from include/zc_kernels.h, the kernel gpu_tier_zerocopy runs: scalar loads, 4 rows in flight
//   zcw4/8/16 pool_zc_wide_kernel with 4, 8 or 16 rows in flight: the pooling kernel with float4 loads
// pool and wide run on a table in mapped host memory (zero-copy) and, as a reference, on a table in GPU memory; the
// zc kernels (which read through a remap, here all -1 so every row is cold) run on the host table only.
// Payload GB/s = rows * D * 4 bytes / kernel time. The table is filled with values that depend on the row and
// column so the first rows of each kernel's output are checked against the table.

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include <cuda_runtime.h>

#include "embedding.h"
#include "zc_kernels.h"

#define CUDA_CHECK(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
} while (0)

// out[i] = table[rows[i]] for i in [0, n). A group of G = D/4 (at most 32) lanes copies one row with float4 loads;
// each thread handles R rows, issuing all R loads before using any of them, so R * G * 16 bytes per group are in
// flight instead of one row.
template <int R>
__global__ void wide_gather(const float4* __restrict__ table, const int* __restrict__ rows, int n, int D4,
                            float4* __restrict__ out) {
    int G = D4 < 32 ? D4 : 32;
    int groups_per_warp = 32 / G;
    long long warp = ((long long)blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    int group = lane / G;
    int lg = lane % G;
    long long first = (warp * groups_per_warp + group) * R;
    for (int c = lg; c < D4; c += G) {
        float4 v[R];
#pragma unroll
        for (int k = 0; k < R; k++) {
            long long i = first + k;
            if (i < n) v[k] = table[(long long)rows[i] * D4 + c];
        }
#pragma unroll
        for (int k = 0; k < R; k++) {
            long long i = first + k;
            if (i < n) out[i * D4 + c] = v[k];
        }
    }
}

// value of table[r][d]: exact in float, and a sum over a bag of up to a few hundred rows stays exact
static float cell(long long r, int d) { return (float)(r & 1023) * 0.5f + (float)d; }

static void fill(float* t, long long rows, int D) {
    for (long long r = 0; r < rows; r++)
        for (int d = 0; d < D; d++) t[r * D + d] = cell(r, d);
}

struct Timer {
    cudaEvent_t a, b;
    Timer() { CUDA_CHECK(cudaEventCreate(&a)); CUDA_CHECK(cudaEventCreate(&b)); }
    void start() { CUDA_CHECK(cudaEventRecord(a)); }
    float stop() {
        float ms = 0;
        CUDA_CHECK(cudaEventRecord(b));
        CUDA_CHECK(cudaEventSynchronize(b));
        CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
        return ms;
    }
};

int main(int argc, char** argv) {
    long long table_mb = argc > 1 ? atoll(argv[1]) : 2048;
    int N = argc > 2 ? atoi(argv[2]) : 1048576;
    int L = argc > 3 ? atoi(argv[3]) : 32;
    if (table_mb <= 0 || N <= 0 || L <= 0) { fprintf(stderr, "usage: bench_gather [table_mb] [num_rows] [bag_size]\n"); return 1; }
    N = N / L * L;  // whole bags
    int bags = N / L;
    const int iters = 10;
    int only_D = argc > 4 ? atoi(argv[4]) : 0;

    CUDA_CHECK(cudaSetDeviceFlags(cudaDeviceMapHost));  // before anything creates the context
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("bench_gather on %s: table %lld MB, %d rows per launch (%d bags of %d), %d timed launches per cell\n",
           prop.name, table_mb, N, bags, L, iters);
    printf("zero-copy = table in mapped host memory; vram = table in GPU memory (reference)\n\n");
    printf("|   D | row B | pattern    | kernel | memory    | payload GB/s | Mrows/s | check |\n");
    printf("|----:|------:|:-----------|:-------|:----------|-------------:|--------:|:------|\n");

    Timer tm;
    const int widths[] = {16, 32, 64, 128, 256};
    for (int D : widths) {
        if (only_D && D != only_D) continue;
        long long bytes = table_mb * 1024 * 1024;
        long long trows = bytes / ((long long)D * 4);
        if (trows > 2000000000LL || trows < N) { printf("| %3d | skipped: table has %lld rows, need at least %d\n", D, trows, N); continue; }

        float* h_table = nullptr;
        CUDA_CHECK(cudaHostAlloc((void**)&h_table, trows * D * sizeof(float), cudaHostAllocMapped));
        fill(h_table, trows, D);
        float* h_dev = nullptr;
        CUDA_CHECK(cudaHostGetDevicePointer((void**)&h_dev, h_table, 0));
        float* d_table = nullptr;
        bool have_vram = cudaMalloc((void**)&d_table, trows * D * sizeof(float)) == cudaSuccess;
        if (have_vram) {
            CUDA_CHECK(cudaMemcpy(d_table, h_table, trows * D * sizeof(float), cudaMemcpyHostToDevice));
        } else {
            cudaGetLastError();  // clear the out-of-memory error
            printf("| %3d | table (%lld MB) does not fit in GPU memory: vram reference rows skipped\n", D, table_mb);
            CUDA_CHECK(cudaMalloc((void**)&d_table, 4096));  // the zc kernels take it as the cache table, but every row is cold
        }

        std::vector<int> offsets(bags + 1);
        for (int b = 0; b <= bags; b++) offsets[b] = b * L;
        int *d_off, *d_rows;
        float *d_out;
        int* d_remap;
        CUDA_CHECK(cudaMalloc((void**)&d_off, offsets.size() * sizeof(int)));
        CUDA_CHECK(cudaMalloc((void**)&d_rows, (size_t)N * sizeof(int)));
        CUDA_CHECK(cudaMalloc((void**)&d_out, (size_t)N * D * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_off, offsets.data(), offsets.size() * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc((void**)&d_remap, (size_t)trows * sizeof(int)));
        CUDA_CHECK(cudaMemset(d_remap, 0xff, (size_t)trows * sizeof(int)));  // every row is cold

        for (int pat = 0; pat < 2; pat++) {
            const char* pname = pat == 0 ? "sequential" : "random";
            std::vector<int> idx(N);
            std::mt19937_64 rng(12345);
            for (int i = 0; i < N; i++) idx[i] = pat == 0 ? (int)(i % trows) : (int)(rng() % (unsigned long long)trows);
            CUDA_CHECK(cudaMemcpy(d_rows, idx.data(), (size_t)N * sizeof(int), cudaMemcpyHostToDevice));

            for (int mem = 0; mem < 2; mem++) {
                if (mem == 1 && !have_vram) continue;
                const float* tab = mem == 0 ? h_dev : d_table;
                const char* mname = mem == 0 ? "zero-copy" : "vram";
                // kernels: 0 pool, 1 wide, 2 zc, 3 zcw4, 4 zcw8, 5 zcw16 (2..5 on the host table only, and zcw needs a D it fits)
                const char* kname[] = {"pool", "wide", "zc", "zcw4", "zcw8", "zcw16"};
                for (int kern = 0; kern < 6; kern++) {
                    if (kern >= 2 && (mem != 0 || (kern >= 3 && !zc_wide_ok(D)))) continue;
                    auto run = [&]() {
                        if (kern == 0) {
                            launch_pool(tab, d_off, d_rows, bags, D, nullptr, d_out, 0);
                        } else if (kern == 2) {
                            CUDA_CHECK(launch_pool_zc(d_table, tab, d_remap, d_off, d_rows, bags, D, d_out, 0));
                        } else if (kern >= 3) {
                            CUDA_CHECK(launch_pool_zc_wide(d_table, tab, d_remap, d_off, d_rows, bags, D, d_out, 0,
                                                           kern == 3 ? 4 : kern == 4 ? 8 : 16));
                        } else {
                            const int R = 4;
                            int D4 = D / 4, G = D4 < 32 ? D4 : 32;
                            long long groups = ((long long)N + R - 1) / R;
                            long long warps = (groups * G + 31) / 32;
                            int threads = 256;
                            long long blocks = (warps * 32 + threads - 1) / threads;
                            wide_gather<R><<<(unsigned)blocks, threads>>>((const float4*)tab, d_rows, N, D4, (float4*)d_out);
                            CUDA_CHECK(cudaGetLastError());
                        }
                    };
                    CUDA_CHECK(cudaMemset(d_out, 0, (size_t)N * D * sizeof(float)));
                    run();
                    CUDA_CHECK(cudaDeviceSynchronize());
                    // check the first rows (wide) or bags (pool) of the output
                    bool ok = true;
                    std::vector<float> o((size_t)std::min(N, 64) * D);
                    CUDA_CHECK(cudaMemcpy(o.data(), d_out, o.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    if (kern == 1) {
                        for (int i = 0; i < std::min(N, 64) && ok; i++)
                            for (int d = 0; d < D; d++)
                                if (o[(size_t)i * D + d] != cell(idx[i], d)) { ok = false; break; }
                    } else {
                        for (int b = 0; b < std::min(bags, 64) && ok; b++)
                            for (int d = 0; d < D; d++) {
                                float want = 0;
                                for (int j = 0; j < L; j++) want += cell(idx[b * L + j], d);
                                if (o[(size_t)b * D + d] != want) { ok = false; break; }
                            }
                    }
                    tm.start();
                    for (int i = 0; i < iters; i++) run();
                    float ms = tm.stop() / iters;
                    double gbs = (double)N * D * 4 / (ms * 1e6);
                    printf("| %3d | %5d | %-10s | %-6s | %-9s | %12.2f | %7.1f | %-5s |\n", D, D * 4, pname,
                           kname[kern], mname, gbs, N / (ms * 1e3), ok ? "ok" : "WRONG");
                }
            }
        }
        CUDA_CHECK(cudaFree(d_off));
        CUDA_CHECK(cudaFree(d_rows));
        CUDA_CHECK(cudaFree(d_out));
        CUDA_CHECK(cudaFree(d_remap));
        CUDA_CHECK(cudaFree(d_table));
        CUDA_CHECK(cudaFreeHost(h_table));
    }
    printf("\nReference: bench_pcie streams about 12.8 GB/s over PCIe (zero-copy) and 394 GB/s from GPU memory.\n");
    return 0;
}
