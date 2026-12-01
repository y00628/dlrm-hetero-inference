#pragma once

// GPU dense stage: bottom MLP, dot interaction, top MLP + sigmoid (cuBLAS).
// Same math as src/ref/cpu_ref.cpp: no biases, relu after every layer except the last top layer.
// Weights come from fill_mlp_layer (include/init.h), so they match the CPU reference.

#include <vector>

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include "config.h"

struct DenseStage {
    struct Layer {
        int in, out;
        float* W;  // device, row-major [out][in]
    };
    std::vector<Layer> bot, top;
    float *d_bot_buf[2], *d_top_buf[2];  // ping-pong activations
    float* d_bot_out;                    // [B][D], points into one of d_bot_buf
    float* d_z;                          // [B][Z]
    int B, M, D, Z;
    cublasHandle_t handle;

    // Builds weights on the host, copies them to the GPU, allocates activations for batch size cfg.batch_size.
    void init(const Config& cfg);
    void destroy();
    void set_stream(cudaStream_t s);

    // d_dense: [B][num_dense] -> bottom MLP -> d_bot_out [B][D]
    void bottom(const float* d_dense, cudaStream_t s);
    // d_pooled: [B][M][D] and d_bot_out -> interaction -> top MLP -> sigmoid -> d_ctr [B]
    void top_and_ctr(const float* d_pooled, float* d_ctr, cudaStream_t s);
};
