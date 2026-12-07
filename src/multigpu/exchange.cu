#include "exchange.h"

#include "cuda_utils.h"

using namespace std;

ExchangeCtx make_exchange_ctx(const Placement& pl, int B, int D) {
    ExchangeCtx ctx;
    ctx.K = pl.K;
    ctx.D = D;
    ctx.b0.resize(pl.K);
    ctx.Bs.resize(pl.K);
    ctx.Ms.resize(pl.K);
    for (int r = 0; r < pl.K; r++) {
        int begin, end;
        split_range(B, pl.K, r, begin, end);
        ctx.b0[r] = begin;
        ctx.Bs[r] = end - begin;
        ctx.Ms[r] = (int)pl.tables[r].size();
    }
    ctx.d_send.assign(pl.K, nullptr);
    ctx.lookup_done.resize(pl.K);
#ifndef MGPU_EMUL
    ctx.comms.resize(pl.K);
#endif
    return ctx;
}

long long send_offset(const ExchangeCtx& ctx, int r, int p) {
    return (long long)ctx.b0[p] * ctx.Ms[r] * ctx.D;
}

long long recv_offset(const ExchangeCtx& ctx, int r, int p) {
    long long tables_before = 0;
    for (int q = 0; q < p; q++) tables_before += ctx.Ms[q];
    return (long long)ctx.Bs[r] * tables_before * ctx.D;
}

long long cross_gpu_bytes(const ExchangeCtx& ctx) {
    long long floats = 0;
    for (int r = 0; r < ctx.K; r++)
        for (int p = 0; p < ctx.K; p++)
            if (p != r) floats += (long long)ctx.Bs[p] * ctx.Ms[r] * ctx.D;
    return floats * sizeof(float);
}

void exchange(ExchangeCtx& ctx, int r, const float* d_send, float* d_recv, cudaStream_t s) {
    // own chunk
    long long self_count = (long long)ctx.Bs[r] * ctx.Ms[r] * ctx.D;
    CUDA_CHECK(cudaMemcpyAsync(d_recv + recv_offset(ctx, r, r), d_send + send_offset(ctx, r, r),
                               self_count * sizeof(float), cudaMemcpyDeviceToDevice, s));

#ifdef MGPU_EMUL
    // wait until every peer's lookup is done, then copy from its send buffer
    CUDA_CHECK(cudaEventRecord(ctx.lookup_done[r], s));
    ctx.barrier->wait();
    for (int p = 0; p < ctx.K; p++) {
        if (p == r) continue;
        CUDA_CHECK(cudaStreamWaitEvent(s, ctx.lookup_done[p], 0));
        long long count = (long long)ctx.Bs[r] * ctx.Ms[p] * ctx.D;
        CUDA_CHECK(cudaMemcpyAsync(d_recv + recv_offset(ctx, r, p), ctx.d_send[p] + send_offset(ctx, p, r),
                                   count * sizeof(float), cudaMemcpyDeviceToDevice, s));
    }
#else
    NCCL_CHECK(ncclGroupStart());
    for (int p = 0; p < ctx.K; p++) {
        if (p == r) continue;
        long long send_count = (long long)ctx.Bs[p] * ctx.Ms[r] * ctx.D;
        long long recv_count = (long long)ctx.Bs[r] * ctx.Ms[p] * ctx.D;
        NCCL_CHECK(ncclSend(d_send + send_offset(ctx, r, p), send_count, ncclFloat, p, ctx.comms[r], s));
        NCCL_CHECK(ncclRecv(d_recv + recv_offset(ctx, r, p), recv_count, ncclFloat, p, ctx.comms[r], s));
    }
    NCCL_CHECK(ncclGroupEnd());
#endif
}

UnpackPlan make_unpack_plan(const ExchangeCtx& ctx, const Placement& pl, int r) {
    UnpackPlan up;
    up.Br = ctx.Bs[r];
    up.M = pl.M;
    up.D = ctx.D;

    vector<long long> off(pl.M), stride(pl.M);
    for (int t = 0; t < pl.M; t++) {
        int p = pl.owner[t];
        off[t] = recv_offset(ctx, r, p) + (long long)pl.local_idx[t] * ctx.D;
        stride[t] = (long long)ctx.Ms[p] * ctx.D;
    }
    CUDA_CHECK(cudaMalloc(&up.d_off, pl.M * sizeof(long long)));
    CUDA_CHECK(cudaMalloc(&up.d_stride, pl.M * sizeof(long long)));
    CUDA_CHECK(cudaMemcpy(up.d_off, off.data(), pl.M * sizeof(long long), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(up.d_stride, stride.data(), pl.M * sizeof(long long), cudaMemcpyHostToDevice));
    return up;
}

void free_unpack_plan(UnpackPlan& up) {
    cudaFree(up.d_off);
    cudaFree(up.d_stride);
    up.d_off = nullptr;
    up.d_stride = nullptr;
}

// one thread per output float
__global__ void unpack_kernel(const float* recv, float* pooled, const long long* off, const long long* stride,
                              int Br, int M, int D) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)Br * M * D) return;
    int d = (int)(i % D);
    int t = (int)((i / D) % M);
    long long b = i / ((long long)M * D);
    pooled[i] = recv[off[t] + b * stride[t] + d];
}

void launch_unpack(const UnpackPlan& up, const float* d_recv, float* d_pooled, cudaStream_t s) {
    long long n = (long long)up.Br * up.M * up.D;
    int threads = 256;
    int blocks = (int)((n + threads - 1) / threads);
    unpack_kernel<<<blocks, threads, 0, s>>>(d_recv, d_pooled, up.d_off, up.d_stride, up.Br, up.M, up.D);
    CUDA_CHECK(cudaGetLastError());
}

__global__ void add_kernel(float* out, const float* in, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] += in[i];
}

void reduce_scatter(ExchangeCtx& ctx, int r, int M, const float* d_partial, float* d_out, cudaStream_t s) {
    long long count = (long long)ctx.Bs[r] * M * ctx.D;
#ifdef MGPU_EMUL
    // all ranks on one GPU: sum every rank's chunk for rank r's samples
    long long off = (long long)ctx.b0[r] * M * ctx.D;
    int blocks = (int)((count + 255) / 256);
    CUDA_CHECK(cudaEventRecord(ctx.lookup_done[r], s));
    ctx.barrier->wait();
    CUDA_CHECK(cudaMemsetAsync(d_out, 0, count * sizeof(float), s));
    for (int p = 0; p < ctx.K; p++) {
        CUDA_CHECK(cudaStreamWaitEvent(s, ctx.lookup_done[p], 0));
        add_kernel<<<blocks, 256, 0, s>>>(d_out, ctx.d_send[p] + off, count);
    }
    CUDA_CHECK(cudaGetLastError());
#else
    NCCL_CHECK(ncclReduceScatter(d_partial, d_out, count, ncclFloat, ncclSum, ctx.comms[r], s));
#endif
}

long long rowwise_cross_bytes(const ExchangeCtx& ctx, int M) {
    long long floats = 0;
    for (int r = 0; r < ctx.K; r++)
        for (int p = 0; p < ctx.K; p++)
            if (p != r) floats += (long long)ctx.Bs[p] * M * ctx.D;
    return floats * sizeof(float);
}
