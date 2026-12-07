#pragma once

#include <cstdio>
#include <cstdlib>
#include <vector>

#include <cuda_runtime.h>

#ifndef MGPU_EMUL
#include <nccl.h>
#endif

#include "shard.h"

// Send buffer of rank r: [B][M_r][D]. Recv buffer of rank r: [peer][B_r][M_p][D].
// -DMGPU_EMUL: all ranks on one GPU, exchange by D2D copies. Otherwise NCCL send/recv.

#ifndef MGPU_EMUL
#define NCCL_CHECK(call)                                                                        \
    do {                                                                                        \
        ncclResult_t res = (call);                                                              \
        if (res != ncclSuccess) {                                                               \
            fprintf(stderr, "NCCL error at %s:%d: %s\n", __FILE__, __LINE__, ncclGetErrorString(res)); \
            exit(1);                                                                            \
        }                                                                                       \
    } while (0)
#endif

struct ExchangeCtx {
    int K = 0;
    int D = 0;
    std::vector<int> b0;  // rank r scores samples [b0[r], b0[r] + Bs[r])
    std::vector<int> Bs;
    std::vector<int> Ms;  // tables on rank r

    // set by the driver
    std::vector<float*> d_send;            // emul only
    std::vector<cudaEvent_t> lookup_done;  // emul only
    Barrier* barrier = nullptr;            // emul only
#ifndef MGPU_EMUL
    std::vector<ncclComm_t> comms;
#endif
};

ExchangeCtx make_exchange_ctx(const Placement& pl, int B, int D);

// Offsets in floats: chunk for peer p in r's send buffer, chunk from peer p in r's recv buffer.
long long send_offset(const ExchangeCtx& ctx, int r, int p);
long long recv_offset(const ExchangeCtx& ctx, int r, int p);

// Bytes sent between different GPUs per batch.
long long cross_gpu_bytes(const ExchangeCtx& ctx);

// Rank r's part of the all-to-all, on the same stream as its lookup.
// emul: the driver must sync at the end of each batch and barrier before the next lookup.
void exchange(ExchangeCtx& ctx, int r, const float* d_send, float* d_recv, cudaStream_t s);

// Output (b, t, d) = recv[off[t] + b * stride[t] + d].
struct UnpackPlan {
    int Br = 0;
    int M = 0;
    int D = 0;
    long long* d_off = nullptr;
    long long* d_stride = nullptr;
};

UnpackPlan make_unpack_plan(const ExchangeCtx& ctx, const Placement& pl, int r);
void free_unpack_plan(UnpackPlan& up);

// [peer][Br][M_p][D] -> [Br][M][D], tables in global order.
void launch_unpack(const UnpackPlan& up, const float* d_recv, float* d_pooled, cudaStream_t s);

// Row-wise: partial sums [B][M][D] on every rank -> d_out [B_r][M][D] summed over ranks.
// NCCL: ncclReduceScatter (needs B % K == 0). emul: rank r adds every rank's chunk for its samples.
void reduce_scatter(ExchangeCtx& ctx, int r, int M, const float* d_partial, float* d_out, cudaStream_t s);

// Row-wise bytes sent between different GPUs per batch.
long long rowwise_cross_bytes(const ExchangeCtx& ctx, int M);
