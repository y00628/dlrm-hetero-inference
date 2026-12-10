#!/usr/bin/env bash
# One-shot status of your Delta jobs. Run from the repo root on a Delta login node:
#   scripts/ncsa/status.sh            # queue, start estimates, today's finished jobs, GPU-hour balance, result counts
#   SINCE=2026-12-08 scripts/ncsa/status.sh
# Read-only: it never submits or cancels anything.

SINCE=${SINCE:-today}
ACCOUNT=${ACCOUNT:-bjou-delta-gpu}

echo "== queue (running and pending)"
squeue -u "$USER" -o "%.10i %.22j %.20P %.8T %.10M %.10l %.5D %.20S %R"

echo
echo "== priority of pending jobs (compare with the partition's pending count below)"
sprio -u "$USER" -h -o "%.10i %.10Y %.10A %.10F" 2> /dev/null | head -20
for p in $(squeue -u "$USER" -t PD -h -o "%P" | sort -u); do
    echo "pending in $p: $(squeue -p "$p" -t PD -h | wc -l)"
done

echo
echo "== jobs since $SINCE (finished, failed, cancelled, timed out)"
sacct -u "$USER" -S "$SINCE" -X -o JobID%10,JobName%22,Partition%20,State%12,Elapsed%9,Timelimit%9,AllocTRES%34 2> /dev/null | head -40

echo
echo "== GPU-hour balance"
accounts 2> /dev/null | grep -E "Account|$ACCOUNT" || echo "(accounts not available here)"

echo
echo "== results written so far (rows per CSV; empty means the job has not produced data)"
for d in results/delta/q3_tier results/delta/q3_tier_a40 results/delta/q3_mgpu results/delta/q3_mgpu_a40 results/delta/q2; do
    [ -d "$d" ] || continue
    echo "$d"
    find "$d" -name "*.csv" -print0 2> /dev/null | xargs -0 -r wc -l | sed 's/^/   /'
done

echo
echo "== newest slurm logs (last line of each)"
for f in $(ls -t slurm-*.out 2> /dev/null | head -6); do
    echo "$f: $(tail -n 1 "$f" | cut -c1-150)"
done
