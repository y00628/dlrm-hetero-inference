"""Modal smoke test: can this project build and run on a Modal GPU, and does pinned mapped host memory work?

Run from the repo root (needs `modal` logged in):
    modal run scripts/modal/smoke.py
    MODAL_GPU=A100-80GB modal run scripts/modal/smoke.py --probe-gb 60

Checks, in order (a few minutes, a few cents):
  1. machine facts: GPU, driver, nvcc, host RAM, ulimit -l / -v
  2. build: bench_pcie bench_gather hot_profile gpu_tier_pool gpu_tier_zerocopy for the GPU's arch
  3. pinned-memory probe: cudaHostAlloc(cudaHostAllocMapped) of 1, 8, 32 and --probe-gb GB, touched and read by a kernel.
     This is the question that matters: zero-copy on `large` (49.9 GB) needs the big sizes to work.
  4. bench_pcie: H2D, pinned H2D and zero-copy read bandwidth of the Modal host
  5. small config: trace, hot list, then gpu_tier_pool, gpu_tier_zerocopy and gpu_tier_zerocopy --wide at 1% cache

Nothing is written back to the repo. The summary at the end lists PASS/FAIL per check; copy it into your notes.
Env: MODAL_GPU (default A100-40GB), MODAL_MEM_GB (host RAM to request, default 96).
"""
import os
import re
import shutil
import subprocess
import time

import modal

GPU = os.environ.get("MODAL_GPU", "A100-40GB")
MEM_GB = int(os.environ.get("MODAL_MEM_GB", "96"))
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("build-essential", "make")
    .pip_install("numpy")
    .add_local_dir(
        REPO,
        "/src",
        ignore=modal.FilePatternMatcher("**/.git", "**/__pycache__", "data", "bin", "results", "docs", "website"),
    )
)
app = modal.App("dlrm-smoke", image=image)

PROBE_CU = r"""
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <cuda_runtime.h>
__global__ void sum_kernel(const float* p, size_t n, float* out) {
    float s = 0;
    for (size_t i = threadIdx.x; i < n; i += blockDim.x) s += p[i];
    atomicAdd(out, s);
}
int main(int argc, char** argv) {
    double gb = atof(argv[1]);
    size_t bytes = (size_t)(gb * 1e9);
    cudaSetDeviceFlags(cudaDeviceMapHost);
    cudaGetLastError();
    float* h = nullptr;
    auto t0 = std::chrono::steady_clock::now();
    cudaError_t e = cudaHostAlloc((void**)&h, bytes, cudaHostAllocMapped);
    if (e != cudaSuccess) { printf("alloc %.1f GB FAILED: %s\n", gb, cudaGetErrorString(e)); return 2; }
    double ta = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    size_t n = bytes / sizeof(float);
    for (size_t i = 0; i < n; i += 1024) h[i] = 1.0f;          // touch every 4 KB page
    float* d = nullptr;
    e = cudaHostGetDevicePointer((void**)&d, h, 0);
    if (e != cudaSuccess) { printf("devptr %.1f GB FAILED: %s\n", gb, cudaGetErrorString(e)); return 3; }
    float* out; cudaMalloc(&out, 4); cudaMemset(out, 0, 4);
    size_t probe = (1u << 20);                                  // read first and last 1M floats
    sum_kernel<<<1, 256>>>(d, probe, out);
    sum_kernel<<<1, 256>>>(d + (n - probe) / 1024 * 1024, probe, out);
    e = cudaDeviceSynchronize();
    if (e != cudaSuccess) { printf("kernel read %.1f GB FAILED: %s\n", gb, cudaGetErrorString(e)); return 4; }
    float r; cudaMemcpy(&r, out, 4, cudaMemcpyDeviceToHost);
    printf("pinned+mapped %.1f GB ok (alloc %.1f s, GPU read sum=%.0f)\n", gb, ta, r);
    cudaFreeHost(h);
    return 0;
}
"""


def total_median(path):
    """Median 'total' stage time from a results CSV (columns: impl,variant,config,gpus,B,alpha,L,D,mlp_top,stage,median_ms,..."""
    try:
        for line in open(path):
            f = line.rstrip("\n").split(",")
            if len(f) > 10 and f[9] == "total":
                return f"total median {f[10]} ms"
    except OSError:
        pass
    return "no csv"


def sh(cmd, cwd=None, env=None):
    """Run a shell command, stream its output, return (rc, tail of output)."""
    print(f"\n$ {cmd}", flush=True)
    t0 = time.time()
    p = subprocess.Popen(cmd, shell=True, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    lines = []
    for line in p.stdout:
        print(line, end="", flush=True)
        lines.append(line)
    rc = p.wait()
    print(f"  [rc={rc}, {time.time() - t0:.1f}s]", flush=True)
    return rc, "".join(lines)


@app.function(gpu=GPU, memory=MEM_GB * 1024, cpu=8, timeout=40 * 60)
def smoke(probe_gb: float = 52.0):
    results = []  # (name, ok, note)

    def record(name, ok, note=""):
        results.append((name, ok, note))

    work = "/tmp/dlrm"
    shutil.rmtree(work, ignore_errors=True)
    shutil.copytree("/src", work)
    os.makedirs(f"{work}/data", exist_ok=True)
    os.makedirs(f"{work}/bin", exist_ok=True)

    print("== 1. machine facts")
    sh("nvidia-smi --query-gpu=name,memory.total,driver_version,pcie.link.gen.max,pcie.link.width.max,compute_cap --format=csv")
    sh("nvcc --version | tail -2; free -g | head -2; echo ulimit -l: $(ulimit -l) -v: $(ulimit -v); nproc")
    _, cc = sh("nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1")
    arch = "sm_" + cc.strip().replace(".", "")
    print(f"arch = {arch}")

    print("\n== 2. build")
    rc, _ = sh(
        f"make -j8 ARCH={arch} bin/bench_pcie bin/bench_gather bin/hot_profile bin/gpu_tier_pool bin/gpu_tier_zerocopy",
        cwd=work,
    )
    record("build", rc == 0)
    if rc != 0:
        return summarize(results)

    print("\n== 3. pinned mapped memory probe")
    with open("/tmp/probe.cu", "w") as f:
        f.write(PROBE_CU)
    rc, _ = sh(f"nvcc -O2 -arch={arch} /tmp/probe.cu -o /tmp/probe")
    if rc == 0:
        for gb in (1, 8, 32, probe_gb):
            rc, out = sh(f"/tmp/probe {gb}")
            record(f"pinned mapped {gb:g} GB", rc == 0, out.strip().splitlines()[-1] if out.strip() else "")
            if rc != 0:
                break
    else:
        record("probe build", False)

    print("\n== 4. bench_pcie")
    rc, out = sh("./bin/bench_pcie 256", cwd=work)
    record("bench_pcie", rc == 0, " | ".join(" ".join(l.split()) for l in out.splitlines() if "GB/s" in l)[:400])

    print("\n== 5. small config, 1% cache")
    env = dict(os.environ, PYTHONHASHSEED="0")
    rc, _ = sh("python tools/gen_trace.py configs/small.cfg", cwd=work, env=env)
    record("gen_trace small", rc == 0)
    if rc != 0:
        return summarize(results)
    rc, _ = sh("./bin/hot_profile configs/small.cfg data/hot --fractions 0.01 --pad 1.0", cwd=work)
    record("hot_profile small", rc == 0)
    for name, csv, cmd in (
        ("gpu_tier_pool", "pool", "./bin/gpu_tier_pool configs/small.cfg 0.01 data/hot data/pool.csv"),
        ("gpu_tier_zerocopy (scalar)", "zc", "./bin/gpu_tier_zerocopy configs/small.cfg 0.01 data/hot data/zc.csv"),
        ("gpu_tier_zerocopy --wide", "zcw", "./bin/gpu_tier_zerocopy configs/small.cfg 0.01 data/hot data/zcw.csv --wide"),
    ):
        rc, out = sh(cmd, cwd=work)
        note = total_median(f"{work}/data/{csv}.csv")
        m = re.search(r"effective rate [0-9.]+ GB/s", out)
        record(name, rc == 0, note + (", " + m.group(0) if m else ""))

    return summarize(results)


def summarize(results):
    print("\n==================== SUMMARY ====================")
    lines = []
    for name, ok, note in results:
        lines.append(f"{'PASS' if ok else 'FAIL'}: {name}" + (f"  ({note})" if note else ""))
    print("\n".join(lines))
    return "\n".join(lines)


@app.local_entrypoint()
def main(probe_gb: float = 52.0):
    print(f"GPU={GPU} host RAM request={MEM_GB} GB probe={probe_gb} GB")
    print(smoke.remote(probe_gb))
