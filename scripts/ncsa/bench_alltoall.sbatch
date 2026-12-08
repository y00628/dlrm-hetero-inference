#!/bin/bash
#SBATCH -J dlrm-a2a
#SBATCH -p gpuA100x8
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus-per-node=8
#SBATCH --gpu-bind=none
#SBATCH --mem=128g
#SBATCH -t 00:20:00
#SBATCH -o slurm-%x-%j.out
#
# NCCL all-to-all bandwidth for K = 2, 4, 8 and the A100 embedding gather bandwidth, for r = gather / all-to-all.
#
# Submit from the repo root:
#   sbatch -A <account> scripts/ncsa/bench_alltoall.sbatch                                              # 8 GPUs, K = 2 4 8
#   KS="2 4" sbatch -A <account> -p gpuA100x4 --gpus-per-node=4 scripts/ncsa/bench_alltoall.sbatch      # 4 GPUs, K = 2 4
#
#   KS    GPU counts (default "2 4 8")
#   CFGS  configs for the gather bandwidth with gpu_single (default "small")
#
# Output also goes to $WORK/bench_alltoall_<job>.txt.

set -u
cd "${SLURM_SUBMIT_DIR:-.}"
. scripts/ncsa/env.sh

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
        ./bin/gpu_single "$cfgfile" data/bench_gather_a100.csv | grep -E "gather bandwidth|median"
    done
} 2>&1 | tee "$out"

# r at the peak all-to-all bandwidth; for r at the engine's real message size, read the tables above
# (anchored: the "== gather bandwidth: gpu_single small" header line also contains the words, and its $3 is not a number)
gather=$(awk '/^gather bandwidth:/ {print $3; exit}' "$out")
awk -v g="$gather" '/peak busbw/ {printf "r (gather %s GB/s / all-to-all) at %s: %.1f\n", g, $1, g / $4}' "$out" | tee -a "$out"
