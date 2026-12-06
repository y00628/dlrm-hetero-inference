#pragma once

// Pooling kernels for the zero-copy tier: hot rows come from a GPU cache, cold rows are read straight from mapped
// host memory over PCIe. Included only from .cu files (gpu_tier_zerocopy.cu and tools/bench_gather.cu).
//
// remap[global_row] = cache slot, or -1 when the row is only in host memory. Bag k pools rows[offsets[k]..offsets[k+1]).
// Every kernel adds the rows of a bag in lookup order, one float at a time, so all of them give bit-identical output.

#include <cuda_runtime.h>

// Baseline: one warp per bag, lanes cover the D columns with scalar loads. Four lookups are loaded before they are
// added, so up to four 128 B PCIe reads are in flight per warp.
__global__ void pool_zc_kernel(const float* __restrict__ cache, const float* host_table, const int* __restrict__ remap,
                               const int* __restrict__ offsets, const int* __restrict__ rows, int num_bags, int D,
                               float* __restrict__ out) {
    int bag = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    if (bag >= num_bags) return;

    int start = offsets[bag];
    int end = offsets[bag + 1];
    for (int d = lane; d < D; d += 32) {
        float sum = 0.0f;
        int i = start;
        for (; i + 4 <= end; i += 4) {
            float v[4];
#pragma unroll
            for (int j = 0; j < 4; j++) {
                int r = rows[i + j];
                int slot = remap[r];
                const float* src = (slot >= 0) ? cache + (long long)slot * D : host_table + (long long)r * D;
                v[j] = src[d];
            }
            sum += v[0];
            sum += v[1];
            sum += v[2];
            sum += v[3];
        }
        for (; i < end; i++) {
            int r = rows[i];
            int slot = remap[r];
            const float* src = (slot >= 0) ? cache + (long long)slot * D : host_table + (long long)r * D;
            sum += src[d];
        }
        out[(long long)bag * D + d] = sum;
    }
}

// Wide variant: float4 loads and R lookups in flight per bag. A group of G = min(D/4, 32) lanes owns one bag (two
// bags per warp for D = 64), each lane accumulates four columns, and a whole 256 B row is fetched by 16 lanes in
// one go. With R = 8 that is 2 KB in flight per bag against 512 B for the baseline. Needs D % 4 == 0 and D / 4 a
// power of two or a multiple of 32 (use zc_wide_ok).
template <int R>
__global__ void pool_zc_wide_kernel(const float4* __restrict__ cache, const float4* host_table,
                                    const int* __restrict__ remap, const int* __restrict__ offsets,
                                    const int* __restrict__ rows, int num_bags, int D4, float4* __restrict__ out) {
    const int G = D4 < 32 ? D4 : 32;
    const int groups_per_warp = 32 / G;
    long long warp = ((long long)blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    long long bag = warp * groups_per_warp + lane / G;
    int lg = lane % G;
    if (bag >= num_bags) return;

    int start = offsets[bag];
    int end = offsets[bag + 1];
    for (int c = lg; c < D4; c += G) {
        float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
        int i = start;
        for (; i + R <= end; i += R) {
            const float4* src[R];
#pragma unroll
            for (int j = 0; j < R; j++) {
                int r = rows[i + j];
                int slot = remap[r];
                src[j] = (slot >= 0) ? cache + (long long)slot * D4 : host_table + (long long)r * D4;
            }
            float4 v[R];
#pragma unroll
            for (int j = 0; j < R; j++) v[j] = src[j][c];
#pragma unroll
            for (int j = 0; j < R; j++) {
                sum.x += v[j].x;
                sum.y += v[j].y;
                sum.z += v[j].z;
                sum.w += v[j].w;
            }
        }
        for (; i < end; i++) {
            int r = rows[i];
            int slot = remap[r];
            float4 v = ((slot >= 0) ? cache + (long long)slot * D4 : host_table + (long long)r * D4)[c];
            sum.x += v.x;
            sum.y += v.y;
            sum.z += v.z;
            sum.w += v.w;
        }
        out[bag * D4 + c] = sum;
    }
}

// True when the wide kernel can be used for row width D (floats)
static inline bool zc_wide_ok(int D) {
    if (D % 4 != 0) return false;
    int d4 = D / 4;
    return (d4 & (d4 - 1)) == 0 || d4 % 32 == 0;
}

static inline cudaError_t launch_pool_zc(const float* cache, const float* host_table, const int* remap,
                                         const int* offsets, const int* rows, int num_bags, int D, float* out,
                                         cudaStream_t stream) {
    int threads = 256;  // 8 warps = 8 bags per block
    int blocks = (num_bags * 32 + threads - 1) / threads;
    pool_zc_kernel<<<blocks, threads, 0, stream>>>(cache, host_table, remap, offsets, rows, num_bags, D, out);
    return cudaGetLastError();
}

// R is the number of lookups in flight per bag: 4, 8 or 16. Returns cudaErrorInvalidValue for anything else or when
// the row width does not fit the kernel.
static inline cudaError_t launch_pool_zc_wide(const float* cache, const float* host_table, const int* remap,
                                              const int* offsets, const int* rows, int num_bags, int D, float* out,
                                              cudaStream_t stream, int R) {
    if (!zc_wide_ok(D)) return cudaErrorInvalidValue;
    int D4 = D / 4;
    int G = D4 < 32 ? D4 : 32;
    long long warps = ((long long)num_bags + (32 / G) - 1) / (32 / G);
    int threads = 256;
    unsigned blocks = (unsigned)((warps * 32 + threads - 1) / threads);
    const float4* c4 = (const float4*)cache;
    const float4* h4 = (const float4*)host_table;
    float4* o4 = (float4*)out;
    switch (R) {
        case 4: pool_zc_wide_kernel<4><<<blocks, threads, 0, stream>>>(c4, h4, remap, offsets, rows, num_bags, D4, o4); break;
        case 8: pool_zc_wide_kernel<8><<<blocks, threads, 0, stream>>>(c4, h4, remap, offsets, rows, num_bags, D4, o4); break;
        case 16: pool_zc_wide_kernel<16><<<blocks, threads, 0, stream>>>(c4, h4, remap, offsets, rows, num_bags, D4, o4); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}
