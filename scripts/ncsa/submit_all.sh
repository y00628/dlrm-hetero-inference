#!/usr/bin/env bash
# Submit the whole NCSA Delta job list in priority order, so one command queues everything and a failure of one job
# does not cancel the rest. Run from the repo root on a Delta login node:
#   ACCOUNT=<project>-delta-gpu scripts/ncsa/submit_all.sh            # submit
#   DRY=1 ACCOUNT=x scripts/ncsa/submit_all.sh                        # print the sbatch commands only
#   ONLY="phase1 mgpu_check" ACCOUNT=<acct> scripts/ncsa/submit_all.sh
#
# Jobs, in order (name: what it produces):
#   phase1       correctness of all single-GPU paths on tiny and small (phase1.sbatch PART=1, 1 GPU)
#   mgpu_check   multi-GPU correctness vs cpu_ref, K = 2 and 4 (4 GPUs)
#   large        real oversubscription: cache-fraction sweep on large (49.9 GB), pool vs zero-copy (1 GPU, 128 GB RAM)
#   baseline     PyTorch DLRM on small, medium_fit and large, GPU and CPU tables (1 GPU, 128 GB RAM)
#   alltoall     NCCL all-to-all bandwidth and gather bandwidth, K = 2 4 8 (8 GPUs)
#   scaling      strong scaling of the NCCL engine, K = 1 2 4 8 (8 GPUs)
#
# Variables:
#   ACCOUNT   Delta allocation, required (an sbatch -A argument)
#   ONLY      space-separated subset of the names above (default: all, in the order above)
#   CHAIN     1 (default): each job starts after the previous one ends, pass or fail (--dependency=afterany).
#             The jobs share one checkout, and so one data/ directory (traces, dumps, results.csv), so running them at
#             the same time can overwrite each other's files. Set CHAIN=0 only if you use one checkout per job.
#   DRY       1: only print the commands
#   EXTRA     extra arguments for every sbatch call, e.g. EXTRA="--reservation=foo"
#   JOBLOG    file that gets one "name jobid" line per submission (default submitted_jobs.txt, not tracked)
#
# The partition, GPU type and time limits are the defaults in each .sbatch header, which are guesses for Delta: check them
# with `sinfo -s` once and override per job with EXTRA, or edit the headers. Queue state: `squeue -u $USER`; cancel
# everything: `scancel -u $USER`.

set -u
cd "$(dirname "$0")/../.."

ACCOUNT=${ACCOUNT:-}
ONLY=${ONLY:-"phase1 mgpu_check large baseline alltoall scaling"}
CHAIN=${CHAIN:-1}
DRY=${DRY:-0}
EXTRA=${EXTRA:-}
JOBLOG=${JOBLOG:-submitted_jobs.txt}

if [ -z "$ACCOUNT" ]; then
    echo "ACCOUNT is not set (your Delta allocation, as in sbatch -A). Example: ACCOUNT=abcd-delta-gpu $0" >&2
    exit 2
fi
if [ "$DRY" != 1 ] && ! command -v sbatch > /dev/null 2>&1; then
    echo "sbatch not found: run this on a Delta login node (or DRY=1 to print the commands)" >&2
    exit 2
fi

prev=""
n=0
# submit <name> <env assignments, or "-"> <sbatch args and script...>
submit() {
    local name=$1 envs=$2
    shift 2
    case " $ONLY " in *" $name "*) ;; *) return 0 ;; esac
    local dep=""
    [ "$CHAIN" = 1 ] && [ -n "$prev" ] && dep="--dependency=afterany:$prev"
    [ "$envs" = "-" ] && envs=""
    local cmd="env $envs sbatch --parsable -A $ACCOUNT $dep $EXTRA $*"
    if [ "$DRY" = 1 ]; then
        echo "[$name] $cmd"
        prev="DRYJOB$n"
    else
        local id
        id=$(eval "$cmd") || { echo "[$name] sbatch FAILED: $cmd" >&2; return 1; }
        id=${id%%;*}
        echo "[$name] submitted job $id"
        echo "$name $id" >> "$JOBLOG"
        prev=$id
    fi
    n=$((n + 1))
}

submit phase1 "PART=1 CORR_CFGS='tiny small'" scripts/ncsa/phase1.sbatch
submit mgpu_check "CFGS='tiny small' KS='2 4'" scripts/ncsa/mgpu_check.sbatch
# large: the zero-copy table and cpu_ref need ~55 GB of host memory, and the trace is generated if missing
submit large "PART=2 PREPARE=0 CORR_CFGS='' SWEEP_CFGS=large SWEEP_FRACS='0 0.01 0.05 0.1 0.25'" \
    --mem=128g -t 03:00:00 scripts/ncsa/phase1.sbatch
submit baseline "CFGS='small medium_fit large' MODES='gpu cpu'" --mem=128g -t 02:00:00 scripts/ncsa/baseline.sbatch
submit alltoall "-" scripts/ncsa/bench_alltoall.sbatch
submit scaling "CFGS='small medium'" scripts/ncsa/mgpu_scaling.sbatch

echo
if [ "$DRY" = 1 ]; then
    echo "dry run: $n job(s) would be submitted"
else
    echo "$n job(s) submitted, ids in $JOBLOG. Check: squeue -u \$USER"
    echo "When done, copy results into results/ncsa/ (phase1: \$WORK/phase1_out, baseline: \$WORK/baseline_out, scaling: results/ncsa/mgpu/job_<id>)."
fi
