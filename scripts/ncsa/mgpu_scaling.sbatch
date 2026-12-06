#!/bin/bash
#SBATCH -J dlrm-scaling
#SBATCH -p gpuA100x8
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus-per-node=8
#SBATCH --gpu-bind=none
#SBATCH --mem=128g
#SBATCH -t 01:00:00
#SBATCH -o slurm-%x-%j.out
#
# Strong scaling of the table-wise NCCL engine on one node: K = 1, 2, 4, 8 GPUs, global batch fixed by the config.
# gpu_e2e (single GPU, one stream) runs too, as a reference.
#
# Submit from the repo root:
#   sbatch -A <account> scripts/ncsa/mgpu_scaling.sbatch
#
#   CFGS  configs (default "small criteo medium meta"). tiny, small and medium traces are generated if missing;
#         copy meta.trace and criteo.trace into $WORK/traces first, or they are skipped
#   KS    GPU counts (default "1 2 4 8")
#   REPS  repeats (default 3)
#   OUT   output directory (default results/ncsa/mgpu/job_<id>)
#
# Repeat <n> appends to $OUT/scaling_r<n>.csv; full program output is in $OUT/run.log.
# Plot with: python3 tools/plot_scaling.py $OUT

set -u
cd "${SLURM_SUBMIT_DIR:-.}"
. scripts/ncsa/env.sh

CFGS=${CFGS:-"small criteo medium meta"}
KS=${KS:-"1 2 4 8"}
REPS=${REPS:-3}
OUT=${OUT:-results/ncsa/mgpu/job_${SLURM_JOB_ID:-local}}
mkdir -p "$OUT"

{
    echo "node: $(hostname), job ${SLURM_JOB_ID:-none}"
    nvidia-smi --query-gpu=index,name,memory.total --format=csv
    nvidia-smi topo -m
} > "$OUT/machine.txt"

make clean > /dev/null
if ! make bin/gpu_e2e bin/mgpu_table_nccl; then echo "build FAILED (NCCL_HOME=${NCCL_HOME:-none})"; exit 1; fi

for CFG in $CFGS; do
    cfgfile=configs/$CFG.cfg
    if ! trace_ok "$cfgfile"; then
        case $CFG in tiny | small | medium | large) "$PY" tools/gen_trace.py "$cfgfile" ;; esac
    fi
    trace_ok "$cfgfile" || { echo "skip $CFG: no trace, copy it into $DATA_DIR"; continue; }

    for rep in $(seq 1 "$REPS"); do
        csv=$OUT/scaling_r$rep.csv
        echo "== $CFG rep $rep" | tee -a "$OUT/run.log"
        ./bin/gpu_e2e "$cfgfile" "$csv" >> "$OUT/run.log" 2>&1
        tail -1 "$OUT/run.log"
        for K in $KS; do
            ./bin/mgpu_table_nccl "$cfgfile" "$csv" --gpus "$K" >> "$OUT/run.log" 2>&1 || echo "FAILED: $CFG K=$K"
            grep "mgpu_table_nccl $CFG K=$K:" "$OUT/run.log" | tail -1
        done
    done
done
echo "results in $OUT (commit it from the login node)"
