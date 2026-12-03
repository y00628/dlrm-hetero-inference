#!/usr/bin/env python3
"""Convert a Meta dlrm_datasets embedding-bag trace (facebookresearch/dlrm_datasets) to our trace format.

    python3 tools/convert_meta.py fbgemm_t856_bs65536_0.pt.gz --name meta --tables 8 --batch-size 2048 --batches 30

Input: a (possibly gzipped) torch file holding a tuple (indices, offsets, lengths): one batch of
`bs` samples for `T` tables (both numbers are in the file name). We assume the FBGEMM layout, where the
bags are ordered table by table: bag (t, b) is bag number t*bs + b, so table t owns
offsets[t*bs .. (t+1)*bs]. The script checks this is consistent with the file (offsets are monotone,
lengths agree with offsets, number of bags is a multiple of bs) and stops if it is not.

What the conversion does:
  - Keeps the first --tables tables.
  - Splits the single batch of `bs` samples into batches of --batch-size (up to --batches of them).
  - Renumbers the row IDs of each table to 0..U-1 (U = distinct IDs used), keeping the exact reuse pattern
    but shrinking the tables. With --max-rows, IDs are folded with a modulo instead.
  - With --keep-ids the original row IDs are kept instead. A table then has (largest ID in the file) + 1 rows, so
    the tables are as large as the original ones and most rows are never touched. The access pattern is
    real; the table sizes are those implied by the IDs in this file, not Meta's production sizes.
  - The Meta files have no dense features and no table sizes, so dense features are random
    (seeded) and `rows` in the config is the number of distinct IDs seen.

The files are large (the 2021 batch has ~0.9 billion indices). Loading needs several GB of RAM.
torch.load is called with its default weights_only=True, so the pickle cannot run code.
"""

import argparse
import gzip
import re

import numpy as np

from trace_writer import write_config, write_trace


def load_meta(path):
    import torch

    if path.endswith(".gz"):
        with gzip.open(path) as f:
            obj = torch.load(f)
    else:
        try:
            obj = torch.load(path, mmap=True)
        except Exception:
            obj = torch.load(path)
    indices, offsets, lengths = obj
    return indices.numpy(), offsets.numpy(), (lengths.numpy() if lengths is not None else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", help="fbgemm_t*_bs*.pt or .pt.gz")
    ap.add_argument("--name", default="meta")
    ap.add_argument("--tables", type=int, default=8, help="keep the first N non-empty tables")
    ap.add_argument("--table-ids", help="comma-separated table numbers to keep (overrides --tables)")
    ap.add_argument("--batch-size", type=int, default=2048)
    ap.add_argument("--batches", type=int, default=30)
    ap.add_argument("--file-batch-size", type=int, help="samples in the file (default: from the file name)")
    ap.add_argument("--emb-dim", type=int, default=64)
    ap.add_argument("--max-rows", type=int, default=0, help="fold IDs modulo this many rows (0 = keep all)")
    ap.add_argument("--keep-ids", action="store_true",
                    help="keep the original row IDs; rows = largest ID in the file + 1 (cannot combine with --max-rows)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", help="trace path (default data/<name>.trace)")
    ap.add_argument("--config-out", help="config path (default configs/<name>.cfg)")
    args = ap.parse_args()
    if args.keep_ids and args.max_rows:
        raise SystemExit("--keep-ids and --max-rows cannot be combined")

    bs = args.file_batch_size
    if bs is None:
        m = re.search(r"bs(\d+)", args.input)
        if not m:
            raise SystemExit("cannot read the batch size from the file name; pass --file-batch-size")
        bs = int(m.group(1))

    indices, offsets, lengths = load_meta(args.input)
    if indices.dtype.kind == "f":
        # The real files store the indices as float32. That is only exact for integers below 2^24.
        step = 1 << 26
        for s in range(0, len(indices), step):
            chunk = indices[s : s + step]
            if not np.array_equal(chunk, np.floor(chunk)) or chunk.min() < 0:
                raise SystemExit("float indices that are not non-negative integers")
        mx = float(indices.max())
        print(f"indices are {indices.dtype}; max value {mx:.0f}")
        if mx >= 2**24:
            print("WARNING: values above 2^24 are not exact in float32, so distinct IDs may have been merged in the file")
    nbags = len(offsets) - 1
    print(f"indices {indices.dtype}{indices.shape}, offsets {offsets.dtype}{offsets.shape}, bags {nbags}")

    # Check the layout assumption
    if nbags % bs != 0:
        raise SystemExit(f"{nbags} bags is not a multiple of the batch size {bs}: layout assumption is wrong")
    T = nbags // bs
    diffs = np.diff(offsets)
    if offsets[0] != 0 or offsets[-1] != len(indices) or (diffs < 0).any():
        raise SystemExit("offsets are not a valid CSR offset array for these indices")
    if lengths is not None and lengths.size == nbags and not np.array_equal(lengths.reshape(-1), diffs):
        raise SystemExit("lengths disagree with offsets")
    print(f"{T} tables x {bs} samples; mean pooling per table: "
          f"min {diffs.reshape(T, bs).mean(1).min():.1f}, max {diffs.reshape(T, bs).mean(1).max():.1f}")

    B = args.batch_size
    nb = min(args.batches, bs // B)
    if nb == 0:
        raise SystemExit(f"batch size {B} is larger than the {bs} samples in the file")

    def used_ids(t):  # number of IDs table t contributes to the batches we keep
        return int(offsets[t * bs + nb * B] - offsets[t * bs])

    if args.table_ids:
        tables = [int(x) for x in args.table_ids.split(",")]
        for t in tables:
            if t < 0 or t >= T:
                raise SystemExit(f"table {t} does not exist (file has {T})")
            if used_ids(t) == 0:
                raise SystemExit(f"table {t} is empty in the first {nb * B} samples")
    else:
        tables = []
        for t in range(T):  # first N tables that are not empty
            if used_ids(t) > 0:
                tables.append(t)
            if len(tables) == args.tables:
                break
        skipped = [t for t in range(max(tables) + 1) if t not in tables] if tables else []
        if skipped:
            print(f"skipping empty tables {skipped}")
    M = len(tables)
    print(f"using tables {tables}, {nb} batches of {B}")

    rng = np.random.default_rng(args.seed)
    dense = rng.random((nb, B, 13), dtype=np.float32)

    out_offsets, out_indices, rows, pooling = [], [], [], []
    for t in tables:
        first = t * bs  # first bag of table t
        lo, hi = int(offsets[first]), int(offsets[first + nb * B])
        used = indices[lo:hi].astype(np.int64)
        if args.keep_ids:
            # Table size = largest ID anywhere in this table's part of the file (all bs samples), plus one
            whole = indices[int(offsets[first]) : int(offsets[first + bs])]
            u = int(whole.max()) + 1
            if u >= 2**31:
                raise SystemExit(f"table {t} would have {u} rows, which does not fit in int32")
            ids = used
        else:
            uniq, ids = np.unique(used, return_inverse=True)
            u = len(uniq)
            if args.max_rows and u > args.max_rows:
                ids = ids % args.max_rows
                u = args.max_rows
        ids = ids.astype(np.int32)
        offs, idxs = [], []
        for k in range(nb):
            b0 = first + k * B
            o = offsets[b0 : b0 + B + 1].astype(np.int64) - offsets[b0]
            s = int(offsets[b0]) - lo
            offs.append(o.astype(np.int32))
            idxs.append(ids[s : s + int(o[-1])])
        out_offsets.append(np.stack(offs))
        out_indices.append(idxs)
        rows.append(u)
        pooling.append(max(1, int(round((hi - lo) / (nb * B)))))

    total_rows = sum(rows)
    total_gb = total_rows * args.emb_dim * 4 / 1e9
    print(f"{M} tables, {total_rows} rows in total, {total_gb:.2f} GB at D={args.emb_dim}")
    if total_rows >= 2**31:
        raise SystemExit("total rows do not fit in int32 (global row ids are int32); use fewer tables")
    if total_gb > 10:
        print("WARNING: over 10 GB. cpu_ref and gpu_tier_pool hold all tables in host memory (GHC machines have 15 GB); "
              "use fewer tables (--tables, --table-ids) or a smaller --emb-dim")

    out = args.out or f"data/{args.name}.trace"
    write_trace(out, dense, out_offsets, out_indices)
    write_config(args.config_out or f"configs/{args.name}.cfg", args.name, rows, pooling, args.emb_dim, B, nb,
                 args.seed, out,
                 f"Meta dlrm_datasets {args.input.split('/')[-1]}, tables {tables}"
                 f"{', original row IDs kept (--keep-ids)' if args.keep_ids else ''} (generated by "
                 f"tools/convert_meta.py); pooling = rounded mean, bag sizes in the trace vary; dense is random")
    print("rows per table:", rows)
    print("mean pooling per table:", pooling)


if __name__ == "__main__":
    main()
