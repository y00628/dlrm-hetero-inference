#!/usr/bin/env bash
# Correctness of the emulated multi-GPU engine (bin/mgpu_table_emul) against cpu_ref, on GHC:
#   scripts/ghc/mgpu_eval.sh
# Compares pooled and CTR dumps of batches 0 and 1 for every config and K, then times gpu_e2e vs K=1.
#
#   CASES  "config:K,K,..." list (default below). Configs without a trace are skipped.
#   MODES  "table serial rowwise" (default): default table-wise, --serial, --rowwise
#   WORK   scratch directory (default /tmp/$USER-data); traces go to $WORK/traces
#   OUT    output directory (default $WORK/mgpu)
#


set -u
cd "$(dirname "$0")/../.."

WORK=${WORK:-/tmp/$USER-data}
DATA_DIR=${DATA_DIR:-$WORK/traces}
PY=${PY:-/tmp/$USER-venv/bin/python}
. scripts/ghc/env.sh
OUT=${OUT:-$WORK/mgpu}
CASES=${CASES:-"tiny:1,2,3,4 small:1,2,4,8 meta:2,4 criteo:1,4,8 medium_fit:2"}
MODES=${MODES:-"table serial rowwise"}
mkdir -p "$OUT"

echo "== build"
if ! make bin/cpu_ref bin/check bin/gpu_e2e bin/mgpu_table_emul > "$OUT/build.log" 2>&1; then
    echo "build FAILED, see $OUT/build.log"
    tail -15 "$OUT/build.log"
    exit 1
fi

pass=0
fail=0
chk() {  # chk <label> <ref> <other>
    if ./bin/check "$2" "$3" > "$OUT/check.out" 2>&1; then
        echo "PASS: $1"; pass=$((pass + 1))
    else
        echo "FAIL: $1"; tail -1 "$OUT/check.out" | sed 's/^/      /'; fail=$((fail + 1))
    fi
}
median_of() { grep -o 'median [0-9.]* ms' "$1" | head -1; }

for c in $CASES; do
    cfg=${c%%:*}
    Ks=$(echo "${c#*:}" | tr , ' ')
    cfgfile=configs/$cfg.cfg
    if ! trace_ok "$cfgfile"; then
        case $cfg in tiny | small | medium_fit) "$PY" tools/gen_trace.py "$cfgfile" > /dev/null ;; esac
        trace_ok "$cfgfile" || { echo "skip $cfg: no trace"; continue; }
    fi
    echo "-- $cfg"
    d=$OUT/$cfg
    mkdir -p "$d"

    rm -f ref_b*.bin
    if ! ./bin/cpu_ref "$cfgfile" "$d/ref.csv" > "$d/ref.log" 2>&1; then
        echo "FAIL: $cfg cpu_ref (see $d/ref.log)"; fail=$((fail + 1)); continue
    fi
    mv ref_b*.bin "$d/"

    for K in $Ks; do
        for mode in $MODES; do
            flag=""; impl=mgpu_table_emul
            case $mode in
                serial) flag=--serial ;;
                rowwise) flag=--rowwise; impl=mgpu_row_emul ;;
            esac
            log=$d/emul_K${K}_$mode.log
            rm -f data/${impl}_${cfg}_b*.bin
            # shellcheck disable=SC2086
            if ! ./bin/mgpu_table_emul "$cfgfile" "$d/emul.csv" --gpus "$K" $flag > "$log" 2>&1; then
                if grep -q "out of memory" "$log"; then echo "SKIP: $cfg K=$K $mode out of GPU memory"; continue; fi
                if grep -q "row-wise needs" "$log"; then echo "SKIP: $cfg K=$K $mode (B % K != 0)"; continue; fi
                echo "FAIL: $cfg K=$K $mode run (see $log)"; tail -2 "$log" | sed 's/^/      /'; fail=$((fail + 1)); continue
            fi
            for b in 0 1; do
                for kind in pooled ctr; do
                    chk "$cfg K=$K $mode $kind batch $b" "$d/ref_b${b}_${kind}.bin" "data/${impl}_${cfg}_b${b}_${kind}.bin"
                done
            done
        done
    done

    # K=1 should take about as long as gpu_e2e
    if ./bin/gpu_e2e "$cfgfile" "$d/e2e.csv" > "$d/e2e.log" 2>&1 &&
        ./bin/mgpu_table_emul "$cfgfile" "$d/k1.csv" --gpus 1 > "$d/k1.log" 2>&1; then
        echo "   time: gpu_e2e $(median_of "$d/e2e.log"), mgpu K=1 $(median_of "$d/k1.log")"
    fi
done

echo "mgpu correctness: $pass passed, $fail failed (logs in $OUT)"
[ "$fail" -eq 0 ]
