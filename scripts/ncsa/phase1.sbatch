#!/bin/bash
#SBATCH -J dlrm-phase1
#SBATCH -p gpuA100x4
#SBATCH -N 1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64g
#SBATCH -t 01:00:00
#SBATCH -o slurm-%x-%j.out
#
# Single-GPU correctness and sweep on NCSA Delta: the same checks as scripts/ghc/phase1_eval.sh, built for the Delta GPU.
#
# Submit from the repo root (the account is your Delta allocation, something like <project>-delta-gpu; the partition,
# GPU count, memory and time limit below are defaults that the sbatch command line overrides):
#   sbatch -A <account> scripts/ncsa/phase1.sbatch                   # part 1: correctness on tiny and small
#   PART=all sbatch -A <account> scripts/ncsa/phase1.sbatch          # correctness and the sweep
#   GPU_TYPE=a40 sbatch -A <account> -p gpuA40x4 scripts/ncsa/phase1.sbatch        # another GPU type
#   GPU_TYPE=h200 sbatch -A <account> -p gpuH200x8 scripts/ncsa/phase1.sbatch
# Add --export=ALL,... or set the variables below in the environment (sbatch passes it on).
#
# Variables passed through to phase1_eval.sh (see its header): CORR_CFGS, SWEEP_CFGS, CORR_FRACS, SWEEP_FRACS, PART.
# meta and criteo traces are not built here (no prepare_data on compute nodes): copy data/meta.trace over yourself
# and add meta to CORR_CFGS / SWEEP_CFGS.
#
# Slurm gives a job only the memory it asks for (--mem above). Configs whose tables live in host memory need more:
# medium_fit about 8 GB, medium about 11 GB, large about 55 GB for cpu_ref or the zero-copy table, so submit those
# with --mem=128g (check the "Mem:" line in the log) and keep correctness runs on the smaller configs.

set -u
cd "${SLURM_SUBMIT_DIR:-.}"
. scripts/ncsa/env.sh

echo "== node: $(hostname), job ${SLURM_JOB_ID:-none}"
nvidia-smi --query-gpu=name,memory.total,pcie.link.gen.max,pcie.link.width.max --format=csv
free -g | sed -n 1,2p
ulimit -l

make clean > /dev/null
if ! make -j"$(nproc)"; then echo "build FAILED (ARCH=$ARCH)"; exit 1; fi

export PREPARE=0
export CORR_CFGS=${CORR_CFGS:-"tiny small"}
export SWEEP_CFGS=${SWEEP_CFGS:-"small"}
export PART=${PART:-1}
export REPO_OUT=${REPO_OUT:-$WORK/phase1_out}
scripts/ghc/phase1_eval.sh
rc=$?
echo "results in $REPO_OUT (copy what you want into results/ncsa/ and commit it from the login node)"
exit $rc
