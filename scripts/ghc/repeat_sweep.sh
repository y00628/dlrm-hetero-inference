#!/usr/bin/env bash
# Repeat the cache-size sweep (pool, pool --overlap, zero-copy scalar and wide, plus the all-GPU reference) on GHC so a
# config has three runs, like small and medium_fit already do. Each run is scripts/ghc/phase1_eval.sh with PART=2;
# its results.csv is copied to results/gpu_e2e/wide/runs/sweep_<config>_r<n>.csv, the layout tools/plot_results.py reads.
#
#   scripts/ghc/repeat_sweep.sh                       # meta, 3 runs
#   CFGS="meta" REPS=3 scripts/ghc/repeat_sweep.sh
#
#   CFGS     configs (default meta). The trace must already exist: meta and criteo traces are never regenerated here
#            (scripts/ghc/prepare_data.sh builds them from the raw files). tiny, small, medium_fit are generated if missing.
#   REPS     runs (default 3)
#   FRACS    cache fractions (default "0 0.01 0.05 0.1 0.25 0.5 1.0")
#   FORCE    1 to overwrite an existing results/gpu_e2e/wide/runs/sweep_<config>_r<n>.csv (default: skip it)
#   WORK     scratch directory (default /tmp/$USER-data)
set -u
cd "$(dirname "$0")/../.."
WORK=${WORK:-/tmp/$USER-data}
CFGS=${CFGS:-meta}
REPS=${REPS:-3}
FRACS=${FRACS:-"0 0.01 0.05 0.1 0.25 0.5 1.0"}
DEST=results/gpu_e2e/wide/runs
mkdir -p "$DEST" "$WORK/repeat"
for cfg in $CFGS; do
    for r in $(seq 1 "$REPS"); do
        dest=$DEST/sweep_${cfg}_r$r.csv
        if [ -e "$dest" ] && [ "${FORCE:-0}" != 1 ]; then
            echo "skip $cfg run $r: $dest exists (FORCE=1 to overwrite)"
            continue
        fi
        out=$WORK/repeat/${cfg}_r$r
        rm -rf "$out"
        echo "== $cfg run $r of $REPS"
        if ! WORK=$WORK PART=2 PREPARE=0 SWEEP_CFGS=$cfg SWEEP_FRACS="$FRACS" OUT=$out REPO_OUT=$out/repo \
            scripts/ghc/phase1_eval.sh > "$out.log" 2>&1; then
            echo "  phase1_eval FAILED, see $out.log"; tail -5 "$out.log" | sed 's/^/      /'; continue
        fi
        if [ -s "$out/sweep/$cfg/results.csv" ]; then
            cp "$out/sweep/$cfg/results.csv" "$dest"
            echo "  wrote $dest"
        else
            echo "  no results.csv for $cfg (is its trace present?), see $out.log"
        fi
    done
done
echo "plot with: python3 tools/plot_results.py"
