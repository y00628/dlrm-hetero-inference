"""Multi-GPU (NCCL) scaling runs on a Modal A100:K node: the backup for scripts/ncsa/mgpu_final.sbatch part 3.

Run from the repo root (needs `modal` logged in):
    modal run --detach scripts/modal/mgpu.py::main --cfgs "medium_fit_b16384" --reps 1 --gpus 4   # quick check
    modal run --detach scripts/modal/mgpu.py::main                                                # Q2 + Q3 defaults below
    modal run scripts/modal/mgpu.py::fetch --call-id <id printed above>                           # later: collect and save
    MODAL_GPU=A100-80GB ...   (do not: on 80 GB GPUs `large` fits on one GPU and the Q3 comparison disappears)
The job keeps running on Modal if this laptop sleeps (spawn + `--detach`); fetch can be repeated until it is done.

What it runs, for each config and each repetition (same loop and CSV layout as mgpu_final.sbatch part 3, so
tools/plot_scaling.py and tools/plot_final.py read the result):
    ./bin/mgpu_table_nccl <cfg> scaling_r<n>.csv --gpus K [--rowwise]     K in 1 2 4 8 (2 4 8 for large*, which does not
                                                                           fit one GPU; K above --gpus is skipped)
    ./bin/gpu_e2e <cfg> scaling_r<n>.csv                                   single-GPU reference, not for large*
and, before that, a correctness check of the NCCL engine (table-wise and --rowwise) against bin/cpu_ref on `--check-cfgs`,
plus bin/bench_alltoall (the all-to-all bandwidth that explains the scaling) and bin/bench_pcie (host-to-device speed of this
host: it varies about 2x between Modal hosts, so keep it with the results).

Configs must be synthetic (generated here with tools/gen_trace.py into the container; criteo and meta need raw data).
Q2 (the model fits one GPU):  medium_fit_b16384 medium_fit_a0.5_b16384 medium_fit_a1.2_b16384  (default --cfgs)
Q3 (it does not):             large_b16384 large_a0.5_b16384 large_a1.2_b16384   -> --cfgs "large_b16384 ..." --ks "2 4 8"
Run all of one question on one platform: do not combine these numbers with Delta numbers in one figure.

Saved to results/modal/mgpu/<tag>/: scaling_r<n>.csv, run.log, correctness.txt, bench_alltoall.txt, bench_pcie.txt, machine.txt (GPU list and
`nvidia-smi topo -m`: check it shows NVLink), notes.txt. Nothing else is written into the repo.
Option --require-mem-gb 40 aborts at once if Modal serves other GPU memory than 40 GB (it has served 80 GB for A100-40GB:8);
MODAL_GPU (default A100-40GB), MODAL_MEM_GB (host RAM, default 160; `large` needs about 50 GB per process image of the
tables plus the CPU reference), MODAL_GPUS (GPUs per node, default 8; keep it equal to --gpus).
"""
import glob
import os
import re
import shutil
import subprocess
import time

import modal

GPU = os.environ.get("MODAL_GPU", "A100-40GB")
NGPU = int(os.environ.get("MODAL_GPUS", "8"))
MEM_GB = int(os.environ.get("MODAL_MEM_GB", "160"))
TIMEOUT = 6 * 3600
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
IGNORE = modal.FilePatternMatcher("**/.git", "**/__pycache__", "data", "bin", "results", "docs", "website")

image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("build-essential", "make")
    .pip_install("numpy", "pyarrow", "nvidia-nccl-cu12")  # NCCL from pip, the same route as scripts/ncsa/env.sh
    .add_local_dir(REPO, "/src", ignore=IGNORE)
)
app = modal.App("dlrm-mgpu", image=image)


def stream(cmd, cwd, env, log=None):
    """Run a shell command, print its output as it comes, append it to `log` (a list) if given, return (rc, output)."""
    print(f"\n$ {cmd}", flush=True)
    t0 = time.time()
    p = subprocess.Popen(cmd, shell=True, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    lines = []
    for line in p.stdout:
        print(line, end="", flush=True)
        lines.append(line)
    rc = p.wait()
    print(f"  [rc={rc}, {time.time() - t0:.0f}s]", flush=True)
    out = "".join(lines)
    if log is not None:
        log.append(f"$ {cmd}\n{out}[rc={rc}]\n")
    return rc, out


def read(path):
    try:
        return open(path).read()
    except OSError:
        return None


def nccl_home():
    import nvidia.nccl

    home = os.path.dirname(nvidia.nccl.__file__) if getattr(nvidia.nccl, "__file__", None) else list(nvidia.nccl.__path__)[0]
    lib = os.path.join(home, "lib")
    if not os.path.exists(os.path.join(lib, "libnccl.so")):  # the pip package only ships libnccl.so.2
        os.symlink("libnccl.so.2", os.path.join(lib, "libnccl.so"))
    return home


class HostRejected(Exception):
    """The node failed the --require-mem-gb / --min-pinned-gbps check; the function retries (see retries=) on a new node."""


@app.function(gpu=f"{GPU}:{NGPU}", memory=MEM_GB * 1024, cpu=32, timeout=TIMEOUT, retries=modal.Retries(max_retries=5, initial_delay=0.0, backoff_coefficient=1.0))
def run(
    cfgs: str = "medium_fit_b16384 medium_fit_a0.5_b16384 medium_fit_a1.2_b16384",
    ks: str = "1 2 4 8",
    modes: str = "table rowwise",
    reps: int = 3,
    check_cfgs: str = "small",
    budget_min: int = 330,
    require_mem_gb: int = 0,
    min_pinned_gbps: float = 0.0,
):
    t_start = time.time()
    work = "/tmp/dlrm"
    shutil.rmtree(work, ignore_errors=True)
    shutil.copytree("/src", work)
    data = "/tmp/yosenl-data/traces"
    os.makedirs(data, exist_ok=True)
    os.symlink(data, f"{work}/data")
    _, cc = subprocess.getstatusoutput("nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1")
    arch = "sm_" + cc.strip().replace(".", "")
    nh = nccl_home()
    env = dict(
        os.environ,
        ARCH=arch,
        NCCL_HOME=nh,
        LD_LIBRARY_PATH=f"{nh}/lib:" + os.environ.get("LD_LIBRARY_PATH", ""),
        OMP_NUM_THREADS="32",
    )
    log, notes, files = [], [], {}
    ngpu_seen = int(subprocess.getoutput("nvidia-smi -L | wc -l").strip() or 0)

    # Modal sometimes serves an A100-80GB for an A100-40GB request (seen on the 8-GPU node). Refuse to run on the wrong
    # memory size, so a result is never filed under the wrong GPU: --require-mem-gb 40 (default 0 = no check).
    want_gb = require_mem_gb
    mem_mib = [int(x) for x in subprocess.getoutput("nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits").split()]
    if want_gb and any(abs(m / 1024 - want_gb) > 4 for m in mem_mib):
        msg = f"wrong GPU: wanted {want_gb} GB, got memory.total MiB = {mem_mib}"
        print(msg, flush=True)
        raise HostRejected(msg)  # Modal retries on a new container

    stream("nvidia-smi -L; nvidia-smi topo -m; nvidia-smi nvlink -s | head -12; free -g | head -2; nproc", work, env, log)
    files["machine.txt"] = f"{GPU} x{ngpu_seen} {arch}\n" + "".join(log)
    log.clear()

    rc, _ = stream("make bin/mgpu_table_nccl bin/gpu_e2e bin/cpu_ref bin/check bin/bench_alltoall bin/bench_pcie bin/trace_info", work, env, log)
    if rc != 0:
        files["notes.txt"] = "build FAILED\n"
        files["run.log"] = "".join(log)
        return files

    def trace(cfg):  # make sure the trace exists, generate it if not
        conf = f"configs/{cfg}.cfg"
        if not os.path.exists(f"{work}/{conf}"):
            notes.append(f"{cfg}: no such config")
            return False
        rc, out = stream(f"./bin/trace_info {conf}", work, env)
        if rc == 0 and out.strip().splitlines()[-1:] == ["OK"]:  # same test as trace_ok in scripts/ghc/env.sh
            return True
        rc, _ = stream(f"python tools/gen_trace.py {conf}", work, env, log)
        if rc != 0:
            notes.append(f"{cfg}: trace generation FAILED")
            return False
        return True

    def impl_flags(mode):
        return ("mgpu_row_nccl", "--rowwise") if mode == "rowwise" else ("mgpu_table_nccl", "")

    # 0. host fingerprint: host-to-device speed differs 2x between Modal hosts, which moves the h2d stage of every run
    pcie = []
    stream("./bin/bench_pcie 256", work, env, pcie)
    files["bench_pcie.txt"] = "".join(pcie)
    if min_pinned_gbps:  # refuse a slow host before the long run (default 0 = no check)
        m = re.search(r"Pinned Host-to-Device \(H2D\)\s*\|\s*([0-9.]+) GB/s", files["bench_pcie.txt"])
        pinned = float(m.group(1)) if m else 0.0
        if pinned < min_pinned_gbps:
            msg = f"slow host: pinned H2D {pinned} GB/s < {min_pinned_gbps}"
            print(msg, flush=True)
            raise HostRejected(msg)  # Modal retries on a new container

    # 1. all-to-all bandwidth
    bench = []
    for k in (2, 4, 8):
        if k <= ngpu_seen:
            stream(f"./bin/bench_alltoall {k}", work, env, bench)
    files["bench_alltoall.txt"] = "".join(bench)

    # 2. correctness against cpu_ref (dumps of batches 0 and 1)
    corr, npass, nfail = [], 0, 0
    for cfg in check_cfgs.split():
        if not trace(cfg):
            continue
        for f in glob.glob(f"{work}/ref_b*.bin"):
            os.remove(f)
        rc, _ = stream(f"./bin/cpu_ref configs/{cfg}.cfg /tmp/ref.csv > /dev/null", work, env, log)
        if rc != 0:
            corr.append(f"FAIL: cpu_ref {cfg}")
            nfail += 1
            continue
        # gpu_e2e (pinned-H2D path) against the same reference
        for f in glob.glob(f"{data}/gpu_e2e_{cfg}_b*.bin"):
            os.remove(f)
        stream(f"./bin/gpu_e2e configs/{cfg}.cfg /tmp/check_e2e.csv", work, env, log)
        for b in (0, 1):
            for kind in ("pooled", "ctr"):
                rc, _ = stream(f"./bin/check ref_b{b}_{kind}.bin data/gpu_e2e_{cfg}_b{b}_{kind}.bin", work, env)
                corr.append(("PASS: " if rc == 0 else "FAIL: ") + f"{cfg} gpu_e2e {kind} b{b}")
                npass, nfail = npass + (rc == 0), nfail + (rc != 0)
        for k in [int(x) for x in ks.split() if int(x) >= 2 and int(x) <= ngpu_seen]:
            for mode in modes.split():
                impl, flag = impl_flags(mode)
                for f in glob.glob(f"{data}/{impl}_{cfg}_b*.bin"):
                    os.remove(f)
                stream(f"./bin/mgpu_table_nccl configs/{cfg}.cfg /tmp/check.csv --gpus {k} {flag}", work, env, log)
                for b in (0, 1):
                    for kind in ("pooled", "ctr"):
                        rc, _ = stream(f"./bin/check ref_b{b}_{kind}.bin data/{impl}_{cfg}_b{b}_{kind}.bin", work, env)
                        label = f"{cfg} K={k} {mode} {kind} b{b}"
                        corr.append(("PASS: " if rc == 0 else "FAIL: ") + label)
                        npass, nfail = npass + (rc == 0), nfail + (rc != 0)
    corr.append(f"correctness: {npass} passed, {nfail} failed")
    files["correctness.txt"] = "\n".join(corr) + "\n"

    # 3. scaling loop, the same order as mgpu_final.sbatch part 3
    stopped = False
    for cfg in cfgs.split():
        if not trace(cfg):
            continue
        big = cfg.startswith("large")
        klist = [int(k) for k in ks.split() if int(k) <= ngpu_seen and not (big and int(k) < 2)]
        for rep in range(1, reps + 1):
            csv = f"/tmp/scaling_r{rep}.csv"
            if not big:
                stream(f"./bin/gpu_e2e configs/{cfg}.cfg {csv}", work, env, log)
            for k in klist:
                for mode in modes.split():
                    if time.time() - t_start > budget_min * 60:
                        stopped = True
                        break
                    _, flag = impl_flags(mode)
                    rc, _ = stream(f"./bin/mgpu_table_nccl configs/{cfg}.cfg {csv} --gpus {k} {flag}", work, env, log)
                    if rc != 0:
                        notes.append(f"FAILED {cfg} rep {rep} K={k} {mode} (rc={rc}; see run.log)")
        if stopped:
            notes.append(f"stopped starting new runs after {budget_min} min; configs after {cfg} (and its later reps) are missing")
            break
    for rep in range(1, reps + 1):
        text = read(f"/tmp/scaling_r{rep}.csv")
        if text is not None:
            files[f"scaling_r{rep}.csv"] = text
    files["run.log"] = "".join(log)
    files["notes.txt"] = "\n".join(notes) + "\n" if notes else "no problems\n"
    files["machine.txt"] += f"cfgs='{cfgs}' ks='{ks}' modes='{modes}' reps={reps} elapsed={(time.time() - t_start) / 60:.0f} min\n"
    return files


def save(files, tag):
    out_dir = os.path.join(REPO, "results", "modal", "mgpu", tag)
    os.makedirs(out_dir, exist_ok=True)
    for name, text in files.items():
        with open(os.path.join(out_dir, name), "w") as f:
            f.write(text)
    print(f"saved {len(files)} files in {out_dir}:")
    for name in sorted(files):
        print("  ", name, f"({len(files[name])} bytes)")


@app.local_entrypoint()
def main(
    cfgs: str = "medium_fit_b16384 medium_fit_a0.5_b16384 medium_fit_a1.2_b16384",
    ks: str = "1 2 4 8",
    modes: str = "table rowwise",
    reps: int = 3,
    check_cfgs: str = "small",
    gpus: int = NGPU,
    tag: str = "q2",
    require_mem_gb: int = 0,
    min_pinned_gbps: float = 0.0,
):
    """Starts the job with spawn() so it keeps running if this laptop sleeps (use `modal run --detach`)."""
    if gpus != NGPU:
        print(f"note: the node size is fixed when this file loads; run with MODAL_GPUS={gpus} (now {NGPU})")
    c = run.spawn(cfgs, ks, modes, reps, check_cfgs, 330, require_mem_gb, min_pinned_gbps)
    print(f"started: modal run scripts/modal/mgpu.py::fetch --tag {tag} --call-id {c.object_id}")


@app.local_entrypoint()
def fetch(call_id: str, tag: str = "q2"):
    call = modal.FunctionCall.from_id(call_id)
    try:
        files = call.get(timeout=5)
    except TimeoutError:
        print("still running; try again later (live log: `modal app logs <app id>`, id from `modal app list`)")
        return
    save(files, tag)
