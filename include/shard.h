#pragma once

#include <condition_variable>
#include <mutex>
#include <vector>

#include "config.h"
#include "embedding.h"
#include "trace.h"

// Splits total items into K parts; part r is [begin, end). The first total % K parts get one extra.
void split_range(int total, int K, int r, int& begin, int& end);

struct Placement {
    int K;
    int M;
    std::vector<std::vector<int>> tables;  // global table ids owned by rank r
    std::vector<int> owner;                // rank that owns table t
    std::vector<int> local_idx;            // position of table t on its owner
};

// Contiguous table-wise placement, 1 <= K <= M.
Placement make_placement(int M, int K);

// Row prefix sums of rank r's tables (M_r + 1 entries).
std::vector<long long> shard_base(const Config& cfg, const Placement& pl, int r);

// CSR of rank r's tables for all B samples: bag = b * M_r + j, local rows. Output is [B][M_r][D].
// Does not free the trace.
std::vector<FlatBatch> flatten_shard(const Trace& tr, const Config& cfg, const Placement& pl, int r);

// Row-wise: rank r owns rows split_range(rows[t], K, r) of every table t.
// Row prefix sums of rank r's row slices (M + 1 entries).
std::vector<long long> row_shard_base(const Config& cfg, int K, int r);

// CSR of all tables for all B samples, keeping only rows rank r owns: bag = b * M + t, local rows.
// Output is a partial sum [B][M][D]. Does not free the trace.
std::vector<FlatBatch> flatten_rows(const Trace& tr, const Config& cfg, int K, int r);

// Dense features of samples [b0, b0 + Br) for every batch.
std::vector<std::vector<float>> slice_dense(const Trace& tr, int b0, int Br);

struct Barrier {
    std::mutex m;
    std::condition_variable cv;
    int n;
    int count = 0;
    int generation = 0;

    explicit Barrier(int n_threads) : n(n_threads) {}

    void wait() {
        std::unique_lock<std::mutex> lock(m);
        int gen = generation;
        if (++count == n) {
            count = 0;
            generation++;
            cv.notify_all();
        } else {
            cv.wait(lock, [&] { return generation != gen; });
        }
    }
};
