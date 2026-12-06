#!/bin/bash
#SBATCH -J dlrm-a2a
#SBATCH -p GPU
#SBATCH -N 1
#SBATCH --gpus=v100-32:8
#SBATCH -t 00:20:00
#SBATCH -o slurm-%x-%j.out
#
# NCCL all-to-all bandwidth for K = 2, 4, 8 and the V100 embedding gather bandwidth, for r = gather / all-to-all.
#
# Submit from the repo root:
#   sbatch -A <account> scripts/psc/bench_alltoall.sbatch                                      # whole node, K = 2 4 8
#   KS="2 4" sbatch -A <account> -p GPU-shared --gpus=v100-32:4 scripts/psc/bench_alltoall.sbatch
#
#   KS    GPU counts (default "2 4 8")
#   CFGS  configs for the gather bandwidth with gpu_single (default "small")
#
# Output also goes to $WORK/bench_alltoall_<job>.txt.

set -u
cd "${SLURM_SUBMIT_DIR:-.}"
. scripts/psc/env.sh

KS=${KS:-"2 4 8"}
CFGS=${CFGS:-small}
out=$WORK/bench_alltoall_${SLURM_JOB_ID:-local}.txt

make clean > /dev/null
if ! make bin/gpu_single bin/bench_alltoall; then echo "build FAILED (NCCL_HOME=${NCCL_HOME:-none})"; exit 1; fi

{
    echo "== node: $(hostname), job ${SLURM_JOB_ID:-none}"
    nvidia-smi --query-gpu=index,name,memory.total --format=csv
    nvidia-smi topo -m

    for K in $KS; do
        echo "== all-to-all K=$K"
        ./bin/bench_alltoall "$K"
    done

    for CFG in $CFGS; do
        cfgfile=configs/$CFG.cfg
        trace_ok "$cfgfile" || "$PY" tools/gen_trace.py "$cfgfile"
        echo "== gather bandwidth: gpu_single $CFG"
        ./bin/gpu_single "$cfgfile" data/bench_gather_v100.csv | grep -E "gather bandwidth|median"
    done
} 2>&1 | tee "$out"

# r at the peak all-to-all bandwidth; for r at the engine's real message size, read the tables above
gather=$(awk '/gather bandwidth/ {print $3; exit}' "$out")
awk -v g="$gather" '/peak busbw/ {printf "r (gather %s GB/s / all-to-all) at %s: %.1f\n", g, $1, g / $4}' "$out" | tee -a "$out"
