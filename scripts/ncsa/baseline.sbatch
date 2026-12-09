#!/bin/bash
#SBATCH -J dlrm-baseline
#SBATCH -p gpuA100x4
#SBATCH -N 1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128g
#SBATCH -t 01:00:00
#SBATCH -o slurm-%x-%j.out
#
# PyTorch DLRM baseline (tools/pytorch_dlrm.py) on NCSA Delta, same configs and CSV schema as our implementations.
# Submit from the repo root:
#   sbatch -A <account> scripts/ncsa/baseline.sbatch
#   CFGS="small" sbatch -A <account> scripts/ncsa/baseline.sbatch
#   GPU_TYPE=a40 sbatch -A <account> -p gpuA40x4 scripts/ncsa/baseline.sbatch
#
# CFGS     configs to run                          (default: small medium meta large; the same configs as the multi-GPU
#          scaling runs, so the baseline sits next to them. meta and criteo traces must already be in $WORK/traces)
# MODES    table placement per config: gpu cpu     (default: gpu cpu). gpu on a config that does not fit exits with
#          "OOM" and is logged, not retried: that is the result. large with gpu is expected to OOM on a 40 GB A100.
# STAGES   1 = also record per-stage times         (default: 1)
# OUT      CSV to append to                        (default: $WORK/baseline_out/baseline.csv)
# SIF      optional Apptainer image with PyTorch (e.g. an NGC pytorch image); if set the script runs inside it with
#          --nv. Otherwise it uses $PY, so run once on a login node:
#            source scripts/ncsa/env.sh && $PY -m pip install torch      (a CUDA 12 wheel; needs internet)
#
# Table placement "cpu" needs the whole table in host RAM (large: about 55 GB), hence --mem=128g.
# Missing traces are generated here with tools/gen_trace.py (needs numpy, which env.sh installs into the venv).

set -u
cd "${SLURM_SUBMIT_DIR:-.}"
. scripts/ncsa/env.sh

CFGS=${CFGS:-"small medium meta large"}
MODES=${MODES:-"gpu cpu"}
STAGES=${STAGES:-1}
OUT=${OUT:-$WORK/baseline_out/baseline.csv}
mkdir -p "$(dirname "$OUT")"

echo "== node: $(hostname), job ${SLURM_JOB_ID:-none}"
nvidia-smi --query-gpu=name,memory.total --format=csv
free -g | sed -n 1,2p

if [ -n "${SIF:-}" ]; then
    RUN="apptainer exec --nv $SIF python3"
else
    RUN="$PY"
    if ! $PY -c "import torch" 2> /dev/null; then
        echo "FAILED: torch is not installed in $PY. On a login node: source scripts/ncsa/env.sh && $PY -m pip install torch"
        exit 1
    fi
fi
$RUN -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.is_available())"

for cfg in $CFGS; do
    conf=configs/$cfg.cfg
    trace=$(sed -n 's/^trace_file *= *\([^ #]*\).*/\1/p' "$conf")
    if [ ! -s "$trace" ]; then
        case $cfg in meta | criteo) echo "== skip $cfg: copy the real trace into $DATA_DIR (gen_trace.py would replace it with synthetic data)"; continue ;; esac
        echo "== generating trace $trace"
        $PY tools/gen_trace.py "$conf" || { echo "trace for $cfg FAILED"; continue; }
    fi
    for mode in $MODES; do
        echo "== $cfg tables=$mode"
        extra=""
        [ "$STAGES" = 1 ] && extra="--stages"
        $RUN tools/pytorch_dlrm.py "$conf" --tables "$mode" --csv "$OUT" $extra
        rc=$?
        if [ $rc -eq 3 ]; then
            echo "== $cfg tables=$mode: out of GPU memory (expected for configs larger than the GPU)"
            echo "$cfg tables=$mode OOM $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1)" >> "${OUT%.csv}_oom.txt"
        fi
        [ $rc -ne 0 ] && [ $rc -ne 3 ] && echo "== $cfg tables=$mode FAILED rc=$rc"
    done
done
echo "results in $OUT (OOM runs are listed in ${OUT%.csv}_oom.txt); copy into results/ncsa/ and commit from the login node"
