#!/bin/bash
#SBATCH -J dlrm-large-tier
#SBATCH -p gpuA100x4
#SBATCH -N 1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128g
#SBATCH -t 03:00:00
#SBATCH -o slurm-%x-%j.out
#
# Q1 on a real oversubscribed model: configs/large.cfg (26 tables x 7.5M rows x 64 x 4 B = 49.9 GB) on ONE A100-40GB.
# The tables cannot fit, so gpu_single / gpu_e2e are not run (they would run out of memory); the tiered paths are:
#   pool      gpu_tier_pool            CPU pools the cold rows, GPU adds the hot rows
#   overlap   gpu_tier_pool --overlap  same, batches pipelined
#   zcw       gpu_tier_zerocopy --wide GPU reads cold rows from mapped host memory (float4 loads)
#   zc        gpu_tier_zerocopy        scalar kernel (not in the default list)
# at each GPU cache fraction. A cache of 35% is 17.5 GB, the most that fits next to the working buffers.
# The same job also measures the PCIe link (bench_pcie) and random-row gathers from host memory (bench_gather), the two
# numbers that explain where pool and zero-copy cross over on this machine.
#
# Submit from the repo root:
#   sbatch -A <account> scripts/ncsa/large_tier.sbatch
#   REPS=1 FRACS="0 0.35" sbatch -A <account> scripts/ncsa/large_tier.sbatch      # first, to see how long one run takes
#
#   CFG      config (default large)
#   FRACS    GPU cache fractions (default "0 0.05 0.1 0.2 0.35")
#   METHODS  subset of "pool overlap zcw zc" (default "pool overlap zcw")
#   REPS     repeats (default 3)
#   FIRST_REP  number of the first repeat (default 1). To spread repeats over several jobs that fit a short time limit,
#            give them one shared OUT and different FIRST_REP, e.g. REPS=1 FIRST_REP=2 OUT=results/delta/large_tier/main
#   OUT      output directory (default results/delta/large_tier/job_<id>)
#
# Every run builds the 50 GB host table first, so the time per run is mostly set-up. Check the "took" lines in the
# slurm log after the first runs and set REPS, FRACS and -t accordingly.
#
# Output (layout read by tools/plot_results.py and tools/plot_final.py q3):
#   $OUT/wide/runs/sweep_<cfg>_r<n>.csv   one CSV per repeat; $OUT/sweep_<cfg>.csv is a copy of repeat 1
#   $OUT/hot_profile_<cfg>.txt            hold-out hit rate for each cache fraction
#   $OUT/bench_pcie.txt, bench_gather.txt, machine.txt, logs/
# Plots: python3 tools/plot_results.py $OUT $OUT/plots    (latency vs cache; there is no all-GPU reference line)
set -u
cd "${SLURM_SUBMIT_DIR:-.}"
. scripts/ncsa/env.sh

CFG=${CFG:-large}
FRACS=${FRACS:-"0 0.05 0.1 0.2 0.35"}
METHODS=${METHODS:-"pool overlap zcw"}
REPS=${REPS:-3}
FIRST_REP=${FIRST_REP:-1}
OUT=${OUT:-results/delta/large_tier/job_${SLURM_JOB_ID:-local}}
cfgfile=configs/$CFG.cfg
mkdir -p "$OUT/wide/runs" "$OUT/logs"
[ -f "$cfgfile" ] || { echo "no $cfgfile"; exit 1; }

{
    echo "node: $(hostname), job ${SLURM_JOB_ID:-none}"
    nvidia-smi --query-gpu=name,memory.total,pcie.link.gen.max,pcie.link.width.max --format=csv
    free -g | sed -n 1,2p
    echo "ulimit -l: $(ulimit -l)"
    echo "OMP_NUM_THREADS=${OMP_NUM_THREADS:-unset} (the CPU gather of the pool path uses these threads)"
    lscpu | grep -E "Model name|^CPU\(s\)|Thread|NUMA node\(s\)"
    echo "cfg=$CFG FRACS=$FRACS METHODS=$METHODS REPS=$REPS"
} > "$OUT/machine.txt" 2>&1
cat "$OUT/machine.txt"

echo "== build"
if ! make bin/hot_profile bin/gpu_tier_pool bin/gpu_tier_zerocopy bin/bench_pcie bin/bench_gather bin/trace_info \
    > "$OUT/logs/build.log" 2>&1; then
    echo "build FAILED (ARCH=$ARCH), see $OUT/logs/build.log"; tail -15 "$OUT/logs/build.log"; exit 1
fi
if ! trace_ok "$cfgfile"; then
    echo "== generating the trace for $CFG"
    "$PY" tools/gen_trace.py "$cfgfile" || { echo "trace generation FAILED"; exit 1; }
fi
trace_ok "$cfgfile" || { echo "trace for $CFG does not load"; exit 1; }

echo "== bench_pcie, bench_gather"
# the idle link drops to a low generation to save power, so sample the generation while bench_pcie runs
./bin/bench_pcie 256 > "$OUT/bench_pcie.txt" 2>&1 &
bpid=$!
maxgen=0; width=0
while kill -0 "$bpid" 2> /dev/null; do
    read -r g w < <(nvidia-smi --query-gpu=pcie.link.gen.current,pcie.link.width.current --format=csv,noheader,nounits 2> /dev/null | tr -d ',')
    [ "${g:-0}" -gt "$maxgen" ] 2> /dev/null && maxgen=$g
    width=${w:-$width}
    sleep 0.2
done
wait "$bpid"
echo "link generation seen during bench_pcie: $maxgen (x$width)" | tee -a "$OUT/bench_pcie.txt"
grep '^|' "$OUT/bench_pcie.txt" || echo "  bench_pcie failed, see $OUT/bench_pcie.txt"
./bin/bench_gather > "$OUT/bench_gather.txt" 2>&1 || echo "  bench_gather failed, see $OUT/bench_gather.txt"

echo "== hot-row profile (first half of the trace ranks the rows; timing uses the second half)"
export HOLDOUT_FRAC=${HOLDOUT_FRAC:-0.5}
hot=$WORK/hot_$CFG.bin
fr_csv=$(echo "$FRACS" | tr ' ' ',')
if ! ./bin/hot_profile "$cfgfile" "$hot" --fractions "$fr_csv" --pad 1.0 > "$OUT/hot_profile_$CFG.txt" 2>&1; then
    echo "hot_profile FAILED"; tail -5 "$OUT/hot_profile_$CFG.txt"; exit 1
fi
sed -n '/cache/,$p' "$OUT/hot_profile_$CFG.txt"

run_one() {  # run_one <method> <frac> <csv> <log>
    case $1 in
        pool) ./bin/gpu_tier_pool "$cfgfile" "$2" "$hot" "$3" > "$4" 2>&1 ;;
        overlap) ./bin/gpu_tier_pool "$cfgfile" "$2" "$hot" "$3" --overlap > "$4" 2>&1 ;;
        zcw) ./bin/gpu_tier_zerocopy "$cfgfile" "$2" "$hot" "$3" --wide > "$4" 2>&1 ;;
        zc) ./bin/gpu_tier_zerocopy "$cfgfile" "$2" "$hot" "$3" > "$4" 2>&1 ;;
        *) echo "unknown method $1"; return 1 ;;
    esac
}
echo "== sweep"
for rep in $(seq "$FIRST_REP" $((FIRST_REP + REPS - 1))); do
    csv=$OUT/wide/runs/sweep_${CFG}_r$rep.csv
    for f in $FRACS; do
        for m in $METHODS; do
            t0=$(date +%s)
            log=$OUT/logs/${m}_f${f}_r$rep.log
            if run_one "$m" "$f" "$csv" "$log"; then
                echo "rep $rep cache=$f $m: $(grep -o 'median [0-9.]* ms' "$log" | head -1) (took $(($(date +%s) - t0)) s)"
            else
                echo "FAILED rep $rep cache=$f $m (see $log)"; tail -3 "$log" | sed 's/^/      /'
            fi
            rm -f tier_b*_pooled.bin tierov_b*_pooled.bin zc_b*_pooled.bin zcw_b*_pooled.bin
        done
    done
done
first=$(ls "$OUT"/wide/runs/sweep_${CFG}_r*.csv 2> /dev/null | head -1)
[ -n "$first" ] && cp "$first" "$OUT/sweep_$CFG.csv"
if "$PY" -c "import matplotlib" 2> /dev/null; then
    "$PY" tools/plot_results.py "$OUT" "$OUT/plots" || echo "plot_results.py failed; run it on a machine with matplotlib"
else
    echo "no matplotlib in $PY; run: python3 tools/plot_results.py $OUT $OUT/plots"
fi
echo "DONE -> $OUT (commit it from the login node)"
