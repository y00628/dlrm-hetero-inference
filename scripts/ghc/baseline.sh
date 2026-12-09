#!/usr/bin/env bash
# PyTorch DLRM baseline (tools/pytorch_dlrm.py) on GHC: the same configs and CSV schema as our implementations, so the
# external reference sits next to the pool / zero-copy sweeps.
#
#   scripts/ghc/baseline.sh
#
#   CFGS    configs (default "small medium_fit meta"). A trace that does not load is skipped; meta is never regenerated.
#   MODES   table placement: gpu = tables on the GPU, cpu = tables in host memory with the pooled result copied over
#           (default "gpu cpu"). A config that does not fit on the 8 GB GPU exits with "OOM" (recorded in the .oom file).
#   REPS    runs (default 3; one CSV append each)
#   OUT     CSV to append to (default results/gpu_e2e/pytorch_ghc.csv)
#
# torch is not installed by this script: `$PY -m pip install torch` once. GHC caps the address space of a process at
# 16 GiB (ulimit -v) and a CUDA PyTorch process can map more than that, so this script raises the soft limit to the
# hard limit first. If torch still fails to start on GHC, run the baseline on Delta (scripts/ncsa/baseline.sbatch) only.
set -u
cd "$(dirname "$0")/../.."
WORK=${WORK:-/tmp/$USER-data}
PY=${PY:-/tmp/$USER-venv/bin/python}
. scripts/ghc/env.sh
CFGS=${CFGS:-"small medium_fit meta"}
MODES=${MODES:-"gpu cpu"}
REPS=${REPS:-3}
OUT=${OUT:-results/gpu_e2e/pytorch_ghc.csv}
mkdir -p "$(dirname "$OUT")"
ulimit -v "$(ulimit -Hv)" 2> /dev/null || true
make bin/trace_info > /dev/null 2>&1
if ! "$PY" -c "import torch" 2> /dev/null; then
    echo "torch is not installed in $PY: run '$PY -m pip install torch' first"; exit 1
fi
"$PY" -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.is_available())"
for cfg in $CFGS; do
    conf=configs/$cfg.cfg
    if ! trace_ok "$conf"; then
        case $cfg in
            tiny | small | medium | medium_fit) "$PY" tools/gen_trace.py "$conf" > /dev/null 2>&1 ;;
        esac
        trace_ok "$conf" || { echo "skip $cfg: no trace"; continue; }
    fi
    for mode in $MODES; do
        for r in $(seq 1 "$REPS"); do
            echo "== $cfg tables=$mode run $r"
            "$PY" tools/pytorch_dlrm.py "$conf" --tables "$mode" --csv "$OUT" --stages
            rc=$?
            if [ $rc -eq 3 ]; then
                echo "$cfg tables=$mode OOM" >> "${OUT%.csv}.oom"
                break
            fi
            [ $rc -ne 0 ] && echo "FAILED rc=$rc"
        done
    done
done
echo "results in $OUT"
