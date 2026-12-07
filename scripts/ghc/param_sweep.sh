#!/usr/bin/env bash
# Parameter sweeps on GHC: how the pool vs zero-copy crossover moves with skew, pooling factor, batch size and MLP
# width. Each variant is a copy of a base config with one knob changed; it gets its own synthetic trace, its own hot
# list, and runs gpu_e2e (all on GPU), gpu_tier_pool, gpu_tier_pool --overlap, gpu_tier_zerocopy and
# gpu_tier_zerocopy --wide at a few cache fractions, timing only batches that were not used to rank the hot list (HOLDOUT_FRAC=0.5).
#
#   scripts/ghc/param_sweep.sh
#
# Environment variables (all optional):
#   BASE         base config tag (default small: 8 tables x 1M rows, fits on the GPU)
#   SWEEPS       which axes to run, space separated (default "skew pooling batch mlp")
#   FRACS        cache fractions (default "0.05 0.25 0.5")
#   SKEW         zipf_alpha values        (default "0 0.5 1.0 1.2")
#   POOLING      pooling factors          (default "8 16 32 64 128")
#   BATCH        batch sizes              (default "512 1024 2048 4096 8192")
#   MLP          MLP widths W: bot 13-W-W/2-64, top 100-W-W/2-1 (default "128 256 512 1024")
#   WORK         scratch directory, off AFS (default /tmp/yosenl-data)
#   OUT          output directory (default $WORK/params)
#   REPO_OUT     where the per-variant CSVs and the summary are copied (default results/gpu_e2e/params)
#   KEEP_TRACES  1 to keep each variant's trace (default 0: deleted after the variant, they are 0.1 to 0.5 GB each)
#   WIDE         1 to also run gpu_tier_zerocopy --wide (default 1; impl gpu_tier_zerocopy_wide in the CSV)
#
# Repeats: one invocation is one run. For three runs give each its own directories, for example
#   for r in 1 2 3; do OUT=/tmp/yosenl-data/params_wide_r$r REPO_OUT=results/gpu_e2e/params_wide/r$r scripts/ghc/param_sweep.sh; done
# then summarise with scripts/ghc/param_summary.py --runs results/gpu_e2e/params_wide and plot with tools/plot_params.py
# results/gpu_e2e/params_wide.
#
# Variants run one at a time and a failure in one is reported and skipped. Nothing is overwritten in results/gpu_e2e
# outside REPO_OUT. Needs the base config's own trace NOT to exist: every variant generates its own.

set -u
cd "$(dirname "$0")/../.."

WORK=${WORK:-/tmp/yosenl-data}
. scripts/ghc/env.sh
BASE=${BASE:-small}
SWEEPS=${SWEEPS:-"skew pooling batch mlp"}
FRACS=${FRACS:-"0.05 0.25 0.5"}
SKEW=${SKEW:-"0 0.5 1.0 1.2"}
POOLING=${POOLING:-"8 16 32 64 128"}
BATCH=${BATCH:-"512 1024 2048 4096 8192"}
MLP=${MLP:-"128 256 512 1024"}
OUT=${OUT:-$WORK/params}
REPO_OUT=${REPO_OUT:-results/gpu_e2e/params}
KEEP_TRACES=${KEEP_TRACES:-0}
CFGDIR=$OUT/cfg
mkdir -p "$OUT" "$CFGDIR" "$REPO_OUT"
export HOLDOUT_FRAC=${HOLDOUT_FRAC:-0.5}

BASE_CFG=configs/$BASE.cfg
[ -f "$BASE_CFG" ] || { echo "no $BASE_CFG"; exit 1; }

echo "== build"
if make > "$OUT/build.log" 2>&1; then echo "  make ok"; else echo "  make FAILED, see $OUT/build.log"; tail -15 "$OUT/build.log"; exit 1; fi
for b in hot_profile gpu_e2e gpu_tier_pool gpu_tier_zerocopy trace_info; do
    [ -x bin/$b ] || { echo "  missing bin/$b (is nvcc on the PATH?)"; exit 1; }
done

# set_key <cfg> <key> <value>: replace "key = value" (a comment on the line is dropped)
set_key() {
    sed -i.bak "s|^$2[[:space:]]*=.*|$2 = $3|" "$1" && rm -f "$1.bak"
    grep -q "^$2 = $3\$" "$1" || { echo "  could not set $2 in $1"; return 1; }
}

# run_variant <name> <key=value ...>: make configs/variant, run everything, copy the CSV
run_variant() {
    local name=$1
    shift
    local cfg=$CFGDIR/$name.cfg d=$OUT/$name trace=$WORK/params_traces/$name.trace kv
    rm -rf "$d"; mkdir -p "$d" "$WORK/params_traces"
    cp "$BASE_CFG" "$cfg"
    for kv in "$@"; do set_key "$cfg" "${kv%%=*}" "${kv#*=}" || return 1; done
    set_key "$cfg" trace_file "$trace" || return 1
    echo "-- $name ($*)"
    if ! "$PY" tools/gen_trace.py "$cfg" > "$d/gen.log" 2>&1; then
        echo "  trace generation FAILED"; tail -3 "$d/gen.log" | sed 's/^/      /'; return 1
    fi
    trace_ok "$cfg" || { echo "  trace does not load (disk? df -h $WORK)"; rm -f "$trace"; return 1; }
    local fr_csv
    fr_csv=$(echo "$FRACS" | tr ' ' ',')
    ./bin/hot_profile "$cfg" "$d/hot" --fractions "$fr_csv" --pad 1.0 > "$d/hot_profile.txt" 2>&1 \
        || { echo "  hot_profile FAILED"; tail -3 "$d/hot_profile.txt" | sed 's/^/      /'; rm -f "$trace"; return 1; }
    ./bin/gpu_e2e "$cfg" "$d/results.csv" > "$d/e2e.log" 2>&1 || { echo "  gpu_e2e FAILED"; tail -3 "$d/e2e.log" | sed 's/^/      /'; }
    local f
    for f in $FRACS; do
        printf "   cache=%-5s " "$f"
        ./bin/gpu_tier_pool "$cfg" "$f" "$d/hot" "$d/results.csv" > "$d/pool_$f.log" 2>&1 \
            && printf "pool %s  " "$(grep -o 'hit rate [0-9.]*' "$d/pool_$f.log" | head -1)" || printf "pool FAILED  "
        ./bin/gpu_tier_pool "$cfg" "$f" "$d/hot" "$d/results.csv" --overlap > "$d/poolov_$f.log" 2>&1 && printf "overlap ok  " || printf "overlap FAILED  "
        ./bin/gpu_tier_zerocopy "$cfg" "$f" "$d/hot" "$d/results.csv" > "$d/zc_$f.log" 2>&1 && printf "zerocopy ok  " || printf "zerocopy FAILED  "
        if [ "${WIDE:-1}" = 1 ]; then
            ./bin/gpu_tier_zerocopy "$cfg" "$f" "$d/hot" "$d/results.csv" --wide > "$d/zcw_$f.log" 2>&1 && echo "wide ok" || echo "wide FAILED"
        else
            echo
        fi
    done
    rm -f tier_b*_pooled.bin tierov_b*_pooled.bin zc_b*_pooled.bin zcw_b*_pooled.bin gpu_b*_pooled.bin
    [ "$KEEP_TRACES" = 1 ] || rm -f "$trace"
    [ -f "$d/results.csv" ] && cp "$d/results.csv" "$REPO_OUT/sweep_$name.csv"
    cp "$d/hot_profile.txt" "$REPO_OUT/hot_profile_$name.txt" 2> /dev/null
}

for axis in $SWEEPS; do
    echo
    echo "== axis: $axis"
    case $axis in
        skew)    for a in $SKEW; do run_variant "skew_a$a" "zipf_alpha=$a"; done ;;
        pooling) for p in $POOLING; do run_variant "pool_L$p" "pooling=$p"; done ;;
        batch)   for b in $BATCH; do run_variant "batch_B$b" "batch_size=$b"; done ;;
        mlp)     for w in $MLP; do
                     run_variant "mlp_W$w" "mlp_bot=13-$w-$((w / 2))-64" "mlp_top=100-$w-$((w / 2))-1"
                 done ;;
        *)       echo "unknown axis $axis" ;;
    esac
done

echo
python3 scripts/ghc/param_summary.py "$OUT" "$FRACS" | tee "$OUT/param_summary.txt"
cp "$OUT/param_summary.txt" "$REPO_OUT/" 2> /dev/null
echo
echo "copied to $REPO_OUT/ (in the repo; commit it yourself). Per-variant logs stay in $OUT."
