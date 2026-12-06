# Shared setup for scripts/ncsa/*.sbatch (NCSA Delta, x86 nodes). Source it from the repo root; do not run it directly.
#
# The module names, partition names and GPU types below are for NCSA Delta: on a login node run
# `module avail cuda`, `sinfo -s` and `sinfo -o "%P %G %m"` once and override the variables if they differ.
#   CUDA_MODULE  module that provides nvcc and cuBLAS                  (default: use existing nvcc, else cudatoolkit)
#   GCC_MODULE   optional compiler module if the default g++ is too old for -std=c++17  (default: none)
#   GPU_TYPE     GPU type of the job, used to pick the nvcc arch        (default: a100; a40 and h200 also known)
#   ARCH         nvcc arch, overrides the GPU_TYPE guess (A100 sm_80, A40 sm_86, H100 or H200 sm_90)
#   WORK         scratch directory for the python venv, traces and results (default: $SCRATCH, else $HOME)/dlrm-work.
#                Delta's home directory or shared project area: e.g. /work/hdd/<project>/$USER/dlrm-work
#   NCCL_MODULE  module that provides NCCL, if loaded separately (default: none)
#   NCCL_HOME    NCCL directory with include/ and lib/. Default: matching NVHPC comm_libs/<cuda_ver>/nccl if
#                present, otherwise the pip package in $WORK/venv (`pip install nvidia-nccl-cu12`)
#
# Create the python venv (needs internet) once on a login node: `source scripts/ncsa/env.sh`. Compute nodes may
# not reach the internet, so the batch scripts only use what already exists.

if ! type module > /dev/null 2>&1; then
    for f in /etc/profile.d/modules.sh /usr/share/lmod/lmod/init/bash; do [ -f "$f" ] && . "$f" && break; done
fi
if type module > /dev/null 2>&1; then
    [ -n "${GCC_MODULE:-}" ] && module load "$GCC_MODULE"
    if [ -n "${CUDA_MODULE:-}" ]; then
        module load "$CUDA_MODULE" || echo "env: WARNING could not load module $CUDA_MODULE"
    elif ! command -v nvcc > /dev/null 2>&1; then
        module load cudatoolkit || module load cuda || echo "env: WARNING no nvcc and could not load cudatoolkit/cuda"
    fi
else
    echo "env: WARNING no module command; assuming nvcc is already on the PATH"
fi

GPU_TYPE=${GPU_TYPE:-a100}
case $GPU_TYPE in
    a100*) ARCH_GUESS=sm_80 ;;
    a40*) ARCH_GUESS=sm_86 ;;
    h100* | h200*) ARCH_GUESS=sm_90 ;;
    *) ARCH_GUESS=sm_80 ;;
esac
export ARCH=${ARCH:-$ARCH_GUESS}

export WORK=${WORK:-${SCRATCH:-$HOME}/dlrm-work}
export PY=${PY:-$WORK/venv/bin/python}
export DATA_DIR=${DATA_DIR:-$WORK/traces}
mkdir -p "$WORK" "$DATA_DIR"

# data/ is tracked as a symlink to a GHC /tmp path; point it at $DATA_DIR (do not commit this change)
if [ -L data ] && [ "$(readlink data)" != "$DATA_DIR" ]; then ln -sfn "$DATA_DIR" data; fi

# Cray cudatoolkit / NVHPC places cuBLAS in math_libs/<ver>/lib64 (not cuda/<ver>/lib64)
if [ -n "${CUDA_HOME:-}" ] && [ -z "${CUBLAS:-}" ]; then
    cuda_ver=$(basename "$CUDA_HOME")
    nvhpc_root=$(dirname "$(dirname "$CUDA_HOME")")
    if [ -d "$nvhpc_root/math_libs/$cuda_ver/lib64" ]; then
        export CUBLAS="-L$nvhpc_root/math_libs/$cuda_ver/lib64 -Xlinker -rpath,$nvhpc_root/math_libs/$cuda_ver/lib64 -lcublas"
    fi
fi

# NCCL for bin/mgpu_table_nccl
[ -n "${NCCL_MODULE:-}" ] && module load "$NCCL_MODULE"
if [ -z "${NCCL_HOME:-}" ] && [ -n "${CUDA_HOME:-}" ]; then
    cuda_ver=$(basename "$CUDA_HOME")
    nvhpc_root=$(dirname "$(dirname "$CUDA_HOME")")
    [ -d "$nvhpc_root/comm_libs/$cuda_ver/nccl/include" ] && NCCL_HOME="$nvhpc_root/comm_libs/$cuda_ver/nccl"
fi
if [ -z "${NCCL_HOME:-}" ]; then
    for d in "$WORK"/venv/lib/python3*/site-packages/nvidia/nccl; do [ -d "$d" ] && NCCL_HOME=$d; done
fi
if [ -n "${NCCL_HOME:-}" ]; then
    export NCCL_HOME
    export LD_LIBRARY_PATH=$NCCL_HOME/lib:${LD_LIBRARY_PATH:-}
    # the pip package only has libnccl.so.2; -lnccl needs libnccl.so
    [ -e "$NCCL_HOME/lib/libnccl.so" ] || ln -s libnccl.so.2 "$NCCL_HOME/lib/libnccl.so"
fi

# Same venv and data/ symlink handling as on GHC (data/ becomes a symlink to $DATA_DIR, off the home quota)
. scripts/ghc/env.sh

# One OpenMP thread per CPU core of the job; cpu_ref and the CPU gather in gpu_tier_pool use them
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-${SLURM_CPUS_ON_NODE:-$(nproc)}}
echo "env: ARCH=$ARCH GPU_TYPE=$GPU_TYPE WORK=$WORK OMP_NUM_THREADS=$OMP_NUM_THREADS nvcc=$(command -v nvcc || echo none)"
echo "env: NCCL_HOME=${NCCL_HOME:-none} data -> $(readlink data)"
