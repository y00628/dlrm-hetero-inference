#!/bin/bash
#SBATCH -J dlrm-final
#SBATCH -p gpuA100x8
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus-per-node=8
#SBATCH --gpu-bind=none
#SBATCH --mem=128g
#SBATCH -t 01:30:00
#SBATCH -o slurm-%x-%j.out
#
# The remaining multi-GPU runs in one 8-GPU job:
#   1. correctness of --rowwise and --serial against cpu_ref                    -> correctness.txt
#   2. pooling sweep: small with L = 1..64, table-wise at K = 1 4 8              -> lsweep_r<n>.csv
#   3. table-wise (overlap), table-wise --serial and row-wise at K = 1 2 4 8;
#      large (49.9 GB, does not fit one GPU) at K = 2 4 8                        -> scaling_r<n>.csv
#   4. (only if asked, PARTS=4) waiting vs transfer: small at L = 32 64, K = 4 8,
#      without and with --split-exchange                                        -> split_r<n>.csv
#
# The job does not build (other jobs may be using bin/). On a login node, first:
#   make ARCH=sm_80 && make ARCH=sm_80 bin/mgpu_table_nccl
#   GEN_ONLY=1 bash scripts/ncsa/mgpu_final.sbatch        # writes the configs and generates missing traces
# then submit from the repo root:
#   sbatch -A <account> scripts/ncsa/mgpu_final.sbatch
#
#   CFGS  configs for part 3 (default "small criteo medium meta", large is added); meta.trace and criteo.trace
#         must be copied into $WORK/traces, or they are skipped
#   LS    pooling factors for part 2 (default "1 2 4 8 16 32 64")
#   REPS  repeats (default 3)
#   NOSERIAL=1 skips the --serial runs in part 3 (they are only an ablation; not needed for the Q3 runs)
#   PARTS which parts to run (default "1 2 3"). All three need roughly 240 mgpu runs at REPS=3, so if one job does not
#         fit the time limit, split it: PARTS="1 2" for correctness and the pooling sweep, PARTS=3 for scaling. To
#         split part 3 further, use CFGS (large is added to it unless it is already listed; NOLARGE=1 leaves it out).
#         The large runs (the Q3 data) alone: PARTS=3 CFGS=large. NOLARGE=1 also skips large in the part 1 check.
#         Give every job its own OUT (the default is per job) and merge afterwards: two jobs that run at the same time
#         and append to one CSV can write its header twice. A job that starts after another has finished may reuse its
#         OUT, but do not repeat a config that is already complete.
#         Raise the limit on the command line if needed: sbatch -t 03:00:00 ...
#   OUT   output directory (default results/ncsa/final/job_<id>)
#
# Plot part 3 with: python3 tools/plot_scaling.py $OUT (skips the --serial rows)

set -u
cd "${SLURM_SUBMIT_DIR:-.}"
. scripts/ncsa/env.sh

CFGS=${CFGS:-"small criteo medium meta"}
LS=${LS:-"1 2 4 8 16 32 64"}
REPS=${REPS:-3}
PARTS=${PARTS:-"1 2 3"}
want() { case " $PARTS " in *" $1 "*) return 0 ;; esac; return 1; }
OUT=${OUT:-results/ncsa/final/job_${SLURM_JOB_ID:-local}}
CFGDIR=$WORK/cfg
mkdir -p "$CFGDIR"

# small_L<L>.cfg: small with pooling factor L and its own trace
for L in $LS; do
    sed -e "s|^pooling[[:space:]]*=.*|pooling     = $L|" -e "s|^trace_file[[:space:]]*=.*|trace_file  = data/small_L$L.trace|" \
        configs/small.cfg > "$CFGDIR/small_L$L.cfg"
done

if [ "${GEN_ONLY:-0}" = 1 ]; then
    for cfgfile in configs/tiny.cfg configs/small.cfg configs/medium.cfg configs/large.cfg; do
        trace_ok "$cfgfile" || "$PY" tools/gen_trace.py "$cfgfile"
    done
    for L in $LS; do trace_ok "$CFGDIR/small_L$L.cfg" || "$PY" tools/gen_trace.py "$CFGDIR/small_L$L.cfg"; done
    echo "configs in $CFGDIR, traces in $DATA_DIR"
    exit 0
fi

for b in cpu_ref check gpu_e2e mgpu_table_nccl; do
    [ -x bin/$b ] || { echo "missing bin/$b, build it on the login node first"; exit 1; }
done
mkdir -p "$OUT"
{
    echo "node: $(hostname), job ${SLURM_JOB_ID:-none}"
    nvidia-smi --query-gpu=index,name,memory.total --format=csv
    nvidia-smi topo -m
} > "$OUT/machine.txt"

# run <cfgfile> <csv> <K> [flags]: one mgpu run, output to run.log, summary line to the slurm log
run() {
    # shellcheck disable=SC2086
    ./bin/mgpu_table_nccl "$1" "$2" --gpus "$3" ${4:-} >> "$OUT/run.log" 2>&1 || echo "FAILED: $1 K=$3 ${4:-}"
    grep -E "^mgpu_(table|row)_nccl" "$OUT/run.log" | tail -1
}

pass=0
fail=0
chk() {  # chk <label> <ref> <other>
    if ./bin/check "$2" "$3" > "$OUT/check.out" 2>&1; then
        echo "PASS: $1" | tee -a "$OUT/correctness.txt"; pass=$((pass + 1))
    else
        echo "FAIL: $1" | tee -a "$OUT/correctness.txt"; fail=$((fail + 1))
    fi
}
# check_run <cfg> <K> [flags]: run once and compare the dumps with ref_b*.bin
check_run() {
    local impl=mgpu_table_nccl
    case ${3:-} in *--rowwise*) impl=mgpu_row_nccl ;; esac
    rm -f data/${impl}_$1_b*.bin
    run "configs/$1.cfg" "$OUT/check.csv" "$2" "${3:-}"
    for b in 0 1; do
        for kind in pooled ctr; do
            chk "$1 K=$2 ${3:-table} $kind b$b" "ref_b${b}_${kind}.bin" "data/${impl}_$1_b${b}_${kind}.bin"
        done
    done
}

echo "== 1. correctness"
if want 1; then
for c in "tiny:2 4" "small:2 4 8" "criteo:4 8" "large:8"; do
    name=${c%%:*}
    [ "$name" = large ] && [ "${NOLARGE:-0}" = 1 ] && continue  # large needs cpu_ref on 50 GB: leave it to the large job
    Ks=${c#*:}
    kmax=${Ks##* }
    trace_ok "configs/$name.cfg" || { echo "skip $name: no trace"; continue; }
    rm -f ref_b*.bin
    ./bin/cpu_ref "configs/$name.cfg" "$OUT/ref.csv" > /dev/null || { echo "FAIL: cpu_ref $name"; fail=$((fail + 1)); continue; }
    for K in $Ks; do check_run "$name" "$K" --rowwise; done
    check_run "$name" "$kmax" --serial
    check_run "$name" "$kmax"
done
rm -f ref_b*.bin
echo "correctness: $pass passed, $fail failed" | tee -a "$OUT/correctness.txt"
fi

echo "== 2. pooling sweep"
if want 2; then
for rep in $(seq 1 "$REPS"); do
    for L in $LS; do
        cfgfile=$CFGDIR/small_L$L.cfg
        trace_ok "$cfgfile" || { echo "skip small_L$L: no trace"; continue; }
        for K in 1 4 8; do run "$cfgfile" "$OUT/lsweep_r$rep.csv" "$K"; done
    done
done
fi

echo "== 3. scaling: overlap, serial, row-wise"
LARGE=large
[ "${NOLARGE:-0}" = 1 ] && LARGE=""
case " $CFGS " in *" large "*) LARGE="" ;; esac  # large named in CFGS: do not run it twice
if want 3; then
for CFG in $CFGS $LARGE; do
    cfgfile=configs/$CFG.cfg
    trace_ok "$cfgfile" || { echo "skip $CFG: no trace"; continue; }
    KS="1 2 4 8"
    case $CFG in large*) KS="2 4 8" ;; esac  # large and its alpha variants do not fit one GPU
    for rep in $(seq 1 "$REPS"); do
        csv=$OUT/scaling_r$rep.csv
        case $CFG in large*) ;; *) ./bin/gpu_e2e "$cfgfile" "$csv" >> "$OUT/run.log" 2>&1 ;; esac
        for K in $KS; do
            for flags in "" --serial --rowwise; do
                [ "$flags" = --serial ] && [ "${NOSERIAL:-0}" = 1 ] && continue
                run "$cfgfile" "$csv" "$K" "$flags"
            done
        done
    done
done
fi
if want 4; then
echo "== 4. exchange split: peer wait vs transfer"
for rep in $(seq 1 "$REPS"); do
    for L in 32 64; do
        cfgfile=$CFGDIR/small_L$L.cfg
        # LS may not include these, so write the config here as well
        sed -e "s|^pooling[[:space:]]*=.*|pooling     = $L|" -e "s|^trace_file[[:space:]]*=.*|trace_file  = data/small_L$L.trace|" \
            configs/small.cfg > "$cfgfile"
        trace_ok "$cfgfile" || { echo "skip small_L$L: no trace"; continue; }
        for K in 4 8; do
            for flags in "" --split-exchange; do run "$cfgfile" "$OUT/split_r$rep.csv" "$K" "$flags"; done
        done
    done
done
fi
echo "DONE -> $OUT (correctness: $pass passed, $fail failed)"
