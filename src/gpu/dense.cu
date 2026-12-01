#include "dense.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>

#include "cuda_utils.h"
#include "init.h"

#define CUBLAS_CHECK(call)                                                                  \
    do {                                                                                    \
        cublasStatus_t st = (call);                                                         \
        if (st != CUBLAS_STATUS_SUCCESS) {                                                  \
            fprintf(stderr, "cuBLAS error %d at %s:%d\n", (int)st, __FILE__, __LINE__);     \
            exit(1);                                                                        \
        }                                                                                   \
    } while (0)

using namespace std;

// In-place relu
__global__ static void relu_kernel(float* x, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = fmaxf(x[i], 0.0f);
}

__global__ static void sigmoid_kernel(const float* x, float* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = 1.0f / (1.0f + expf(-x[i]));
}

// One block per sample. z[b] = [bot[b], dot(v_i, v_j) for i < j], v = (bot[b], e_0[b], ..., e_{M-1}[b]).
// The n = M + 1 vectors are staged in shared memory with row stride D + 1 to avoid bank conflicts.
__global__ static void interact_kernel(const float* bot, const float* pooled, float* z, int M, int D, int Z) {
    extern __shared__ float sv[];
    const int n = M + 1, ld = D + 1;
    const int b = blockIdx.x;

    for (int idx = threadIdx.x; idx < n * D; idx += blockDim.x) {
        int v = idx / D, d = idx % D;
        sv[v * ld + d] = (v == 0) ? bot[(size_t)b * D + d] : pooled[((size_t)b * M + (v - 1)) * D + d];
    }
    __syncthreads();

    float* out = z + (size_t)b * Z;
    for (int d = threadIdx.x; d < D; d += blockDim.x) out[d] = sv[d];

    const int num_pairs = n * (n - 1) / 2;
    for (int p = threadIdx.x; p < num_pairs; p += blockDim.x) {
        // pair index p -> (i, j), enumerated (0,1), (0,2), ..., (1,2), ...
        int i = 0, rem = p, row_len = n - 1;
        while (rem >= row_len) {
            rem -= row_len;
            i++;
            row_len--;
        }
        int j = i + 1 + rem;
        const float* a = sv + i * ld;
        const float* c = sv + j * ld;
        float acc = 0.0f;
        for (int d = 0; d < D; d++) acc += a[d] * c[d];
        out[D + p] = acc;
    }
}

static vector<DenseStage::Layer> make_layers(uint64_t seed, const vector<int>& dims, int id_base) {
    vector<DenseStage::Layer> layers;
    for (size_t i = 0; i + 1 < dims.size(); i++) {
        DenseStage::Layer L;
        L.in = dims[i];
        L.out = dims[i + 1];
        vector<float> h((size_t)L.in * L.out);
        fill_mlp_layer(seed, id_base + (int)i, L.out, L.in, h.data());
        CUDA_CHECK(cudaMalloc(&L.W, h.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(L.W, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice));
        layers.push_back(L);
    }
    return layers;
}

void DenseStage::init(const Config& cfg) {
    B = cfg.batch_size;
    M = cfg.num_tables;
    D = cfg.emb_dim;
    Z = interaction_dim(cfg);
    if (cfg.mlp_bot.front() != cfg.num_dense || cfg.mlp_bot.back() != D || cfg.mlp_top.front() != Z ||
        cfg.mlp_top.back() != 1) {
        fprintf(stderr, "config dimensions are inconsistent (mlp_bot, mlp_top, emb_dim, num_tables)\n");
        exit(1);
    }
    if ((size_t)(M + 1) * (D + 1) * sizeof(float) > 48 * 1024) {
        fprintf(stderr, "interaction kernel needs %zu B of shared memory, over 48 KB\n",
                (size_t)(M + 1) * (D + 1) * sizeof(float));
        exit(1);
    }
    bot = make_layers(cfg.seed, cfg.mlp_bot, 0);
    top = make_layers(cfg.seed, cfg.mlp_top, 100);

    int max_bot = 0, max_top = 0;
    for (auto& L : bot) max_bot = max(max_bot, L.out);
    for (auto& L : top) max_top = max(max_top, L.out);
    for (int k = 0; k < 2; k++) {
        CUDA_CHECK(cudaMalloc(&d_bot_buf[k], (size_t)B * max_bot * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_top_buf[k], (size_t)B * max_top * sizeof(float)));
    }
    CUDA_CHECK(cudaMalloc(&d_z, (size_t)B * Z * sizeof(float)));
    d_bot_out = nullptr;
    CUBLAS_CHECK(cublasCreate(&handle));
    CUBLAS_CHECK(cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH));  // plain FP32, no TF32, to match the reference
}

void DenseStage::destroy() {
    for (auto& L : bot) cudaFree(L.W);
    for (auto& L : top) cudaFree(L.W);
    for (int k = 0; k < 2; k++) {
        cudaFree(d_bot_buf[k]);
        cudaFree(d_top_buf[k]);
    }
    cudaFree(d_z);
    cublasDestroy(handle);
}

void DenseStage::set_stream(cudaStream_t s) { CUBLAS_CHECK(cublasSetStream(handle, s)); }

// Y[B][out] = X[B][in] * W^T, optional relu. Row-major buffers seen by column-major cuBLAS:
// W is the [in x out] matrix (ld = in), X is [in x B] (ld = in), Y is [out x B] (ld = out); Y = W^T X.
static void linear(cublasHandle_t h, const DenseStage::Layer& L, const float* X, float* Y, int B, bool relu,
                   cudaStream_t s) {
    const float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, L.out, B, L.in, &alpha, L.W, L.in, X, L.in, &beta, Y,
                             L.out));
    if (relu) {
        long long n = (long long)B * L.out;
        relu_kernel<<<(unsigned)((n + 255) / 256), 256, 0, s>>>(Y, n);
    }
}

// Runs layers; returns the buffer holding the last activations.
static float* run_mlp(cublasHandle_t h, const vector<DenseStage::Layer>& layers, const float* X, float* buf[2], int B,
                      bool relu_last, cudaStream_t s) {
    const float* in = X;
    float* out = nullptr;
    for (size_t i = 0; i < layers.size(); i++) {
        out = buf[i % 2];
        bool relu = (i + 1 < layers.size()) || relu_last;
        linear(h, layers[i], in, out, B, relu, s);
        in = out;
    }
    return out;
}

void DenseStage::bottom(const float* d_dense, cudaStream_t s) {
    d_bot_out = run_mlp(handle, bot, d_dense, d_bot_buf, B, /*relu_last=*/true, s);
}

void DenseStage::top_and_ctr(const float* d_pooled, float* d_ctr, cudaStream_t s) {
    size_t smem = (size_t)(M + 1) * (D + 1) * sizeof(float);
    interact_kernel<<<B, 128, smem, s>>>(d_bot_out, d_pooled, d_z, M, D, Z);
    float* t = run_mlp(handle, top, d_z, d_top_buf, B, /*relu_last=*/false, s);
    sigmoid_kernel<<<(B + 255) / 256, 256, 0, s>>>(t, d_ctr, B);
}
