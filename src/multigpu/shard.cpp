#include "shard.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>

using namespace std;

void split_range(int total, int K, int r, int& begin, int& end) {
    int base = total / K;
    int extra = total % K;
    begin = r * base + min(r, extra);
    end = begin + base + (r < extra ? 1 : 0);
}

Placement make_placement(int M, int K) {
    if (K < 1 || K > M) {
        fprintf(stderr, "need 1 <= K <= num_tables (K = %d, M = %d)\n", K, M);
        exit(1);
    }
    Placement pl;
    pl.K = K;
    pl.M = M;
    pl.tables.resize(K);
    pl.owner.resize(M);
    pl.local_idx.resize(M);
    for (int r = 0; r < K; r++) {
        int t0, t1;
        split_range(M, K, r, t0, t1);
        for (int t = t0; t < t1; t++) {
            pl.tables[r].push_back(t);
            pl.owner[t] = r;
            pl.local_idx[t] = t - t0;
        }
    }
    return pl;
}

vector<long long> shard_base(const Config& cfg, const Placement& pl, int r) {
    const vector<int>& ts = pl.tables[r];
    vector<long long> base(ts.size() + 1, 0);
    for (size_t j = 0; j < ts.size(); j++) base[j + 1] = base[j] + cfg.rows[ts[j]];
    return base;
}

vector<FlatBatch> flatten_shard(const Trace& tr, const Config& cfg, const Placement& pl, int r) {
    const vector<int>& ts = pl.tables[r];
    int Mr = (int)ts.size();
    int B = tr.batch_size;
    vector<long long> base = shard_base(cfg, pl, r);

    vector<FlatBatch> out;
    for (const Batch& batch : tr.batches) {
        FlatBatch fb;
        fb.num_bags = B * Mr;
        fb.num_lookups = 0;
        for (int t : ts) fb.num_lookups += (int)batch.tables[t].indices.size();

        fb.offsets = (int*)malloc((fb.num_bags + 1) * sizeof(int));
        fb.rows = (int*)malloc(fb.num_lookups * sizeof(int));

        int pos = 0;
        for (int b = 0; b < B; b++) {
            for (int j = 0; j < Mr; j++) {
                const TableBatch& tb = batch.tables[ts[j]];
                fb.offsets[b * Mr + j] = pos;
                for (int i = tb.offsets[b]; i < tb.offsets[b + 1]; i++) {
                    fb.rows[pos++] = (int)(base[j] + tb.indices[i]);
                }
            }
        }
        fb.offsets[fb.num_bags] = pos;
        out.push_back(fb);
    }
    return out;
}

vector<long long> row_shard_base(const Config& cfg, int K, int r) {
    vector<long long> base(cfg.num_tables + 1, 0);
    for (int t = 0; t < cfg.num_tables; t++) {
        int r0, r1;
        split_range((int)cfg.rows[t], K, r, r0, r1);
        base[t + 1] = base[t] + (r1 - r0);
    }
    return base;
}

vector<FlatBatch> flatten_rows(const Trace& tr, const Config& cfg, int K, int r) {
    int M = cfg.num_tables;
    int B = tr.batch_size;
    vector<long long> base = row_shard_base(cfg, K, r);
    vector<int> r0(M), r1(M);
    for (int t = 0; t < M; t++) split_range((int)cfg.rows[t], K, r, r0[t], r1[t]);

    vector<FlatBatch> out;
    for (const Batch& batch : tr.batches) {
        FlatBatch fb;
        fb.num_bags = B * M;
        fb.num_lookups = 0;
        for (int t = 0; t < M; t++)
            for (int idx : batch.tables[t].indices)
                if (idx >= r0[t] && idx < r1[t]) fb.num_lookups++;

        fb.offsets = (int*)malloc((fb.num_bags + 1) * sizeof(int));
        fb.rows = (int*)malloc(max(fb.num_lookups, 1) * sizeof(int));

        int pos = 0;
        for (int b = 0; b < B; b++) {
            for (int t = 0; t < M; t++) {
                const TableBatch& tb = batch.tables[t];
                fb.offsets[b * M + t] = pos;
                for (int i = tb.offsets[b]; i < tb.offsets[b + 1]; i++) {
                    int idx = tb.indices[i];
                    if (idx >= r0[t] && idx < r1[t]) fb.rows[pos++] = (int)(base[t] + idx - r0[t]);
                }
            }
        }
        fb.offsets[fb.num_bags] = pos;
        out.push_back(fb);
    }
    return out;
}

vector<vector<float>> slice_dense(const Trace& tr, int b0, int Br) {
    int nd = tr.num_dense;
    vector<vector<float>> out;
    for (const Batch& batch : tr.batches) {
        auto first = batch.dense.begin() + (size_t)b0 * nd;
        out.emplace_back(first, first + (size_t)Br * nd);
    }
    return out;
}
