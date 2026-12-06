#!/bin/bash
#SBATCH -J dlrm-mgpu
#SBATCH -p GPU-shared
#SBATCH -N 1
#SBATCH --gpus=v100-32:4
#SBATCH -t 00:30:00
#SBATCH -o slurm-%x-%j.out
#
# Multi-GPU correctness: run a multi-GPU binary and compare its output with the CPU reference.
#
# Submit from the repo root:
#   sbatch -A <account> scripts/psc/mgpu_check.sbatch                                   # 4 GPUs, K = 2 and 4
#   CFGS="tiny small" KS=2 sbatch -A <account> --gpus=v100-32:2 scripts/psc/mgpu_check.sbatch
#   KS=8 sbatch -A <account> -p GPU --gpus=v100-32:8 scripts/psc/mgpu_check.sbatch     # 8 GPUs: whole node, GPU partition
#
#   BIN          binary to run (default bin/mgpu_table_nccl), built with `make $BIN`; NCCL comes from scripts/psc/env.sh
#   CFGS         configs under configs/ (default "tiny small meta criteo"). tiny, small and medium traces are
#                generated if missing; copy meta.trace and criteo.trace into $WORK/traces first, or they are skipped
#   KS           GPU counts to run, passed as --gpus K (default "2 4"; "all" = every GPU of the job)
#   BIN_ARGS     extra arguments for the binary (default none)
#   DUMP_PREFIX  the binary writes data/<DUMP_PREFIX>_<cfg>_b{0,1}_{pooled,ctr}.bin (default: the binary's name)
#
# Exit code is 0 only if every comparison passed. Jobs with fewer than 8 GPUs go to GPU-shared (charged per GPU);
# the GPU partition always gives, and charges for, a whole 8-GPU node.

set -u
cd "${SLURM_SUBMIT_DIR:-.}"
. scripts/psc/env.sh

BIN=${BIN:-bin/mgpu_table_nccl}
CFGS=${CFGS:-${CFG:-"tiny small meta criteo"}}
KS=${KS:-"2 4"}
BIN_ARGS=${BIN_ARGS:-}
DUMP_PREFIX=${DUMP_PREFIX:-$(basename "$BIN")}

echo "== node: $(hostname), job ${SLURM_JOB_ID:-none}, GPUs: ${SLURM_GPUS:-${SLURM_GPUS_ON_NODE:-?}}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv
nvidia-smi topo -m
free -g | sed -n 1,2p

make clean > /dev/null
if ! make -j"$(nproc)" || ! make "$BIN"; then echo "build FAILED (ARCH=$ARCH, BIN=$BIN, NCCL_HOME=${NCCL_HOME:-none})"; exit 1; fi

pass=0
fail=0
chk() {  # chk <label> <ref> <other>
    if ./bin/check "$2" "$3" > check.out 2>&1; then echo "PASS: $1"; pass=$((pass + 1)); else echo "FAIL: $1"; tail -2 check.out | sed 's/^/      /'; fail=$((fail + 1)); fi
}

for CFG in $CFGS; do
    cfgfile=configs/$CFG.cfg
    if ! trace_ok "$cfgfile"; then
        case $CFG in tiny | small | medium) "$PY" tools/gen_trace.py "$cfgfile" ;; esac
    fi
    trace_ok "$cfgfile" || { echo "skip $CFG: no trace, copy it into $DATA_DIR"; continue; }

    rm -f ref_b*.bin
    echo "== reference: cpu_ref $CFG"
    ./bin/cpu_ref "$cfgfile" data/mgpu_ref.csv > /dev/null || { echo "FAIL: cpu_ref $CFG"; fail=$((fail + 1)); continue; }

    for K in $KS; do
        args=$BIN_ARGS
        [ "$K" != all ] && args="--gpus $K $args"
        echo "== run: $BIN $CFG $args"
        rm -f data/${DUMP_PREFIX}_${CFG}_b*.bin
        # shellcheck disable=SC2086
        if ! "$BIN" "$cfgfile" data/mgpu_check.csv $args; then echo "FAIL: $BIN $CFG $args"; fail=$((fail + 1)); continue; fi
        for b in 0 1; do
            for kind in pooled ctr; do
                chk "$CFG K=$K $kind batch $b == reference" "ref_b${b}_${kind}.bin" "data/${DUMP_PREFIX}_${CFG}_b${b}_${kind}.bin"
            done
        done
    done
done
rm -f ref_b*.bin check.out
echo "multi-GPU correctness: $pass passed, $fail failed"
[ "$fail" -eq 0 ]
