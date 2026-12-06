#!/bin/bash
#SBATCH -J dlrm-phase1
#SBATCH -p GPU
#SBATCH -N 1
#SBATCH --gpus=v100-32:1
#SBATCH -t 01:00:00
#SBATCH -o slurm-%x-%j.out
#
# Single-GPU correctness and sweep on PSC: the same checks as scripts/ghc/phase1_eval.sh, built for the PSC GPU.
#
# Submit from the repo root (the account is the Bridges-2 allocation id, e.g. abc123p):
#   sbatch -A <account> scripts/psc/phase1.sbatch                    # part 1: correctness on tiny and small
#   PART=all sbatch -A <account> scripts/psc/phase1.sbatch           # correctness and the sweep
#   GPU_TYPE=h100-80 sbatch -A <account> --gpus=h100-80:1 scripts/psc/phase1.sbatch    # another GPU type
#
# Variables passed through to phase1_eval.sh (see its header): CORR_CFGS, SWEEP_CFGS, CORR_FRACS, SWEEP_FRACS, PART.
# meta and criteo traces are not built here (no prepare_data on compute nodes): copy data/meta.trace over yourself
# and add meta to CORR_CFGS / SWEEP_CFGS.
#
# Slurm never gives a job more memory than its GPUs entitle it to; check the log line "Mem:" below before running a
# config whose tables are held in host memory (medium needs about 11 GB).

set -u
cd "${SLURM_SUBMIT_DIR:-.}"
. scripts/psc/env.sh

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
echo "results in $REPO_OUT (copy what you want into results/psc/ and commit it from the login node)"
exit $rc
