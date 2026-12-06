# Shared setup for scripts/psc/*.sbatch (PSC Bridges-2). Source it from the repo root; do not run it directly.
#
# The module names and the GPU types below are assumptions, not checked on PSC: run `module avail cuda` and
# `sinfo -p GPU -o "%G"` once and override the variables if they differ.
#   CUDA_MODULE  module that provides nvcc, cuBLAS and (later) NCCL    (default: cuda)
#   GCC_MODULE   optional compiler module if the default g++ is too old for -std=c++17  (default: none)
#   GPU_TYPE     GPU type of the job, used to pick the nvcc arch        (default: v100-32)
#   ARCH         nvcc arch, overrides the GPU_TYPE guess (V100 sm_70, A100 sm_80, L40S sm_89, H100 sm_90)
#   WORK         scratch directory for the python venv, traces and results (default: $PROJECT or $HOME)/dlrm-work
#
# Create the python venv (needs internet) once on a login node: `source scripts/psc/env.sh`. Compute nodes may
# not reach the internet, so the batch scripts only use what already exists.

if ! type module > /dev/null 2>&1; then
    for f in /etc/profile.d/modules.sh /usr/share/lmod/lmod/init/bash; do [ -f "$f" ] && . "$f" && break; done
fi
if type module > /dev/null 2>&1; then
    [ -n "${GCC_MODULE:-}" ] && module load "$GCC_MODULE"
    module load "${CUDA_MODULE:-cuda}" || echo "env: WARNING could not load module ${CUDA_MODULE:-cuda} (try: module avail cuda)"
else
    echo "env: WARNING no module command; assuming nvcc is already on the PATH"
fi

GPU_TYPE=${GPU_TYPE:-v100-32}
case $GPU_TYPE in
    v100*) ARCH_GUESS=sm_70 ;;
    a100*) ARCH_GUESS=sm_80 ;;
    l40s*) ARCH_GUESS=sm_89 ;;
    h100*) ARCH_GUESS=sm_90 ;;
    *) ARCH_GUESS=sm_70 ;;
esac
export ARCH=${ARCH:-$ARCH_GUESS}

export WORK=${WORK:-${PROJECT:-$HOME}/dlrm-work}
export PY=${PY:-$WORK/venv/bin/python}
export DATA_DIR=${DATA_DIR:-$WORK/traces}
mkdir -p "$WORK"

# Same venv and data/ symlink handling as on GHC (data/ becomes a symlink to $DATA_DIR, off the home quota)
. scripts/ghc/env.sh

# One OpenMP thread per CPU core of the job; cpu_ref and the CPU gather in gpu_tier_pool use them
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-${SLURM_CPUS_ON_NODE:-$(nproc)}}
echo "env: ARCH=$ARCH GPU_TYPE=$GPU_TYPE WORK=$WORK OMP_NUM_THREADS=$OMP_NUM_THREADS nvcc=$(command -v nvcc || echo none)"
