#!/bin/bash
#SBATCH -J dlrm-mgpu
#SBATCH -p gpuA100x4
#SBATCH -N 1
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=16
#SBATCH --mem=64g
#SBATCH -t 00:30:00
#SBATCH -o slurm-%x-%j.out
#
# Multi-GPU correctness: run one multi-GPU binary and compare its output with the CPU reference.
#
# Submit from the repo root:
#   BIN=bin/mgpu_table_nccl CFG=tiny sbatch -A <account> scripts/ncsa/mgpu_check.sbatch
#   BIN=bin/mgpu_table_nccl CFG=small BIN_ARGS="0.25" sbatch -A <account> --gpus-per-node=4 scripts/ncsa/mgpu_check.sbatch
#
#   BIN          the binary to run (default bin/mgpu_table_nccl). Built with `make $BIN`, so it needs a Makefile target.
#   CFG          config name under configs/ (default tiny). tiny, small and medium traces are generated if missing.
#   BIN_ARGS     extra arguments after the config, split on spaces (default none), e.g. a cache fraction
#   DUMP_PREFIX  the binary writes data/<DUMP_PREFIX>_<CFG>_b{0,1}_{pooled,ctr}.bin like the single-GPU binaries
#                (default: the binary's file name). Set it if the multi-GPU code names its dumps differently.
#
# Exit code is 0 only if every comparison passed. The binary decides how many of the allocated GPUs it uses; this
# script only prints the allocation and the GPU topology (NVLink or PCIe), which the report needs anyway.

set -u
cd "${SLURM_SUBMIT_DIR:-.}"
. scripts/ncsa/env.sh

BIN=${BIN:-bin/mgpu_table_nccl}
CFG=${CFG:-tiny}
BIN_ARGS=${BIN_ARGS:-}
DUMP_PREFIX=${DUMP_PREFIX:-$(basename "$BIN")}
cfgfile=configs/$CFG.cfg
[ -f "$cfgfile" ] || { echo "no $cfgfile"; exit 1; }

echo "== node: $(hostname), job ${SLURM_JOB_ID:-none}, GPUs: ${SLURM_GPUS:-${SLURM_GPUS_ON_NODE:-?}}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv
nvidia-smi topo -m
free -g | sed -n 1,2p

make clean > /dev/null
if ! make -j"$(nproc)" || ! make "$BIN"; then echo "build FAILED (ARCH=$ARCH, BIN=$BIN)"; exit 1; fi

if ! trace_ok "$cfgfile"; then
    case $CFG in
        tiny | small | medium) "$PY" tools/gen_trace.py "$cfgfile" ;;
        *) echo "trace for $CFG is missing; copy it into data/ first"; exit 1 ;;
    esac
fi

rm -f ref_b*.bin
echo "== reference: cpu_ref $CFG"
./bin/cpu_ref "$cfgfile" "data/mgpu_ref.csv" || { echo "cpu_ref failed"; exit 1; }

echo "== run: $BIN $CFG $BIN_ARGS"
# shellcheck disable=SC2086
"$BIN" "$cfgfile" $BIN_ARGS || { echo "$BIN failed"; exit 1; }

pass=0
fail=0
chk() {  # chk <label> <ref> <other>
    if ./bin/check "$2" "$3" > check.out 2>&1; then echo "PASS: $1"; pass=$((pass + 1)); else echo "FAIL: $1"; tail -2 check.out | sed 's/^/      /'; fail=$((fail + 1)); fi
}
for b in 0 1; do
    for kind in pooled ctr; do
        dump=data/${DUMP_PREFIX}_${CFG}_b${b}_${kind}.bin
        if [ -f "$dump" ]; then
            chk "$BIN $CFG $kind batch $b == reference" "ref_b${b}_${kind}.bin" "$dump"
        else
            echo "FAIL: missing $dump (set DUMP_PREFIX if the binary names its dumps differently)"; fail=$((fail + 1))
        fi
    done
done
rm -f ref_b*.bin check.out
echo "multi-GPU correctness: $pass passed, $fail failed"
[ "$fail" -eq 0 ]
