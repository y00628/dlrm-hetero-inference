"""The `large` (49.9 GB) oversubscription sweep and the PyTorch DLRM baseline on a Modal GPU.

Run from the repo root (needs `modal` logged in; scripts/modal/smoke.py passing first):
    modal run --detach scripts/modal/large.py::main                      # both jobs, defaults below
    modal run --detach scripts/modal/large.py::main --job sweep --reps 3
    modal run --detach scripts/modal/large.py::main --job baseline
    modal run scripts/modal/large.py::fetch --job sweep --call-id <id>   # later: collect and save the result
    MODAL_GPU=A100-80GB modal run --detach scripts/modal/large.py::main

Both jobs run on Modal (hours for `large`, whether or not this laptop stays online); fetch can be repeated until they are done.

sweep     scripts/ghc/phase1_eval.sh PART=2 on one config (default large): bench_pcie, hot-row profile, then for each cache
          fraction gpu_tier_pool, zero-copy (scalar and --wide) and pool --overlap, timed on hold-out batches. gpu_single
          and gpu_e2e fail on `large` (49.9 GB does not fit): expected, they show as failures in the log. `reps` repeats
          the whole sweep; saved as results/modal/<cfg>/sweep_<cfg>_r<N>.csv, so
          `python3 scripts/ghc/phase1_summary.py --runs results/modal/large` builds the table like on GHC.
baseline  tools/pytorch_dlrm.py on each config with the tables on the GPU and in host memory. Tables on the GPU run out
          of memory on `large` (exit 3, expected, logged). Saved as results/modal/baseline/baseline_<gpu>.csv.

Nothing is written into tracked files. Env: MODAL_GPU (default A100-40GB), MODAL_MEM_GB (host RAM, default 128).
"""
import os
import re
import shutil
import subprocess
import time

import modal

GPU = os.environ.get("MODAL_GPU", "A100-40GB")
MEM_GB = int(os.environ.get("MODAL_MEM_GB", "128"))
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
IGNORE = modal.FilePatternMatcher("**/.git", "**/__pycache__", "data", "bin", "results", "docs", "website")


def make_image(*pip):
    return (
        modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
        .apt_install("build-essential", "make")
        .pip_install("numpy", "pyarrow", *pip)
        .add_local_dir(REPO, "/src", ignore=IGNORE)
    )


app = modal.App("dlrm-large")
sweep_image = make_image()
baseline_image = make_image("torch")


def stream(cmd, cwd, env):
    """Run a shell command, print its output as it comes, return (rc, full output)."""
    print(f"\n$ {cmd}", flush=True)
    t0 = time.time()
    p = subprocess.Popen(cmd, shell=True, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    lines = []
    for line in p.stdout:
        print(line, end="", flush=True)
        lines.append(line)
    rc = p.wait()
    print(f"  [rc={rc}, {time.time() - t0:.0f}s]", flush=True)
    return rc, "".join(lines)


def setup():
    work = "/tmp/dlrm"
    shutil.rmtree(work, ignore_errors=True)
    shutil.copytree("/src", work)
    _, cc = subprocess.getstatusoutput("nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1")
    arch = "sm_" + cc.strip().replace(".", "")
    env = dict(os.environ, ARCH=arch, PREPARE="0", PY=shutil.which("python") or "python", WORK="/tmp/yosenl-data")
    stream("nvidia-smi --query-gpu=name,memory.total,pcie.link.gen.max --format=csv; free -g | head -2; nproc", work, env)
    return work, arch, env


def read(path):
    try:
        return open(path).read()
    except OSError:
        return None



class HostRejected(Exception):
    """The node failed the --require-mem-gb / --min-pinned-gbps check; the function retries (see retries=) on a new node."""


@app.function(image=sweep_image, gpu=GPU, memory=MEM_GB * 1024, cpu=16, timeout=6 * 3600, retries=modal.Retries(max_retries=5, initial_delay=0.0, backoff_coefficient=1.0))
def sweep(cfg: str = "large", fracs: str = "0 0.01 0.05 0.1 0.25", reps: int = 1, min_pinned_gbps: float = 0.0, require_mem_gb: int = 0):
    work, arch, env = setup()
    if require_mem_gb:  # Modal sometimes serves an 80 GB A100 for an A100-40GB request
        mem = [int(x) for x in subprocess.getoutput("nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits").split()]
        if any(abs(m / 1024 - require_mem_gb) > 4 for m in mem):
            raise HostRejected(f"wrong GPU: wanted {require_mem_gb} GB, got memory.total MiB = {mem}")  # Modal retries on a new container
    if min_pinned_gbps:  # Modal hosts differ 2x in PCIe speed (11 vs 26 GB/s): refuse a slow one before the long sweep
        stream("make bin/bench_pcie", work, env)
        _, out = stream("./bin/bench_pcie 256", work, env)
        m = re.search(r"Pinned Host-to-Device \(H2D\)\s*\|\s*([0-9.]+) GB/s", out)
        pinned = float(m.group(1)) if m else 0.0
        if pinned < min_pinned_gbps:
            raise HostRejected(f"slow host: pinned H2D {pinned} GB/s < {min_pinned_gbps}")  # Modal retries on a new container
    print(f"sweep: cfg={cfg} fracs='{fracs}' reps={reps} arch={arch}", flush=True)
    files = {}
    for r in range(1, reps + 1):
        out = f"/tmp/yosenl-data/phase1_r{r}"
        e = dict(env, PART="2", SWEEP_CFGS=cfg, SWEEP_FRACS=fracs, OUT=out, REPO_OUT=f"/tmp/repo_out_r{r}")
        print(f"\n######## repetition {r} of {reps}", flush=True)
        rc, log = stream("scripts/ghc/phase1_eval.sh", work, e)
        files[f"sweep_{cfg}_r{r}.log"] = log
        for name, path in (
            (f"sweep_{cfg}_r{r}.csv", f"{out}/sweep/{cfg}/results.csv"),
            (f"phase1_summary_r{r}.md", f"{out}/phase1_summary.md"),
            (f"hot_profile_{cfg}.txt", f"{out}/hot_profile_{cfg}.txt"),
            ("bench_pcie.txt", f"{out}/bench_pcie.txt"),
            ("pcie_link.txt", f"{out}/pcie_link.txt"),
        ):
            text = read(path)
            if text is not None and (r == 1 or name.startswith("sweep_")):
                files[name] = text
    files["gpu.txt"] = f"{GPU} {arch}\n"
    return files


@app.function(image=baseline_image, gpu=GPU, memory=MEM_GB * 1024, cpu=16, timeout=6 * 3600)
def baseline(cfgs: str = "small medium_fit large", modes: str = "gpu cpu", reps: int = 3, large_reps: int = 1):
    work, arch, env = setup()
    print(f"baseline: cfgs='{cfgs}' modes='{modes}' reps={reps}", flush=True)
    stream(
        "python -c \"import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.is_available())\"",
        work,
        env,
    )
    csv = "/tmp/yosenl-data/baseline.csv"
    os.makedirs("/tmp/yosenl-data/traces", exist_ok=True)
    os.symlink("/tmp/yosenl-data/traces", f"{work}/data")
    notes = []
    for cfg in cfgs.split():
        conf = f"configs/{cfg}.cfg"
        rc, _ = stream(f"python tools/gen_trace.py {conf}", work, env)
        if rc != 0:
            notes.append(f"{cfg}: trace generation FAILED")
            continue
        n = large_reps if cfg.startswith("large") else reps  # large (and its variants) take much longer per run
        for mode in modes.split():
            for r in range(1, n + 1):
                stages = "--stages" if r == 1 else ""
                rc, out = stream(f"python tools/pytorch_dlrm.py {conf} --tables {mode} {stages} --csv {csv}", work, env)
                if rc == 3:
                    notes.append(f"{cfg} tables={mode}: out of GPU memory (expected when the tables exceed the GPU)")
                    break
                if rc != 0:
                    notes.append(f"{cfg} tables={mode} rep {r}: FAILED rc={rc}")
    files = {f"baseline_{GPU.lower()}.csv": read(csv) or "", "baseline_notes.txt": "\n".join(notes) + "\n"}
    return files


@app.function(image=sweep_image, gpu=GPU, memory=MEM_GB * 1024, cpu=16, timeout=2 * 3600, retries=modal.Retries(max_retries=5, initial_delay=0.0, backoff_coefficient=1.0))
def gather(table_mbs: str = "2048 49000", d: int = 64, rows: int = 1048576, min_pinned_gbps: float = 0.0, require_mem_gb: int = 0):
    """bench_gather at a small and a `large`-sized host table: the cost of random row gathers over pinned host memory."""
    work, arch, env = setup()
    if require_mem_gb:  # Modal sometimes serves an 80 GB A100 for an A100-40GB request
        mem = [int(x) for x in subprocess.getoutput("nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits").split()]
        if any(abs(m / 1024 - require_mem_gb) > 4 for m in mem):
            raise HostRejected(f"wrong GPU: wanted {require_mem_gb} GB, got memory.total MiB = {mem}")
    rc, _ = stream("make bin/bench_gather bin/bench_pcie", work, env)
    files = {"gpu.txt": f"{GPU} {arch}\n"}
    if rc != 0:
        files["notes.txt"] = "build FAILED\n"
        return files
    _, out = stream("./bin/bench_pcie 256", work, env)
    files["bench_pcie.txt"] = out
    m = re.search(r"Pinned Host-to-Device \(H2D\)\s*\|\s*([0-9.]+) GB/s", out)
    pinned = float(m.group(1)) if m else 0.0
    if min_pinned_gbps and pinned < min_pinned_gbps:  # Modal hosts differ 2x in PCIe speed: stop at once on a slow one
        raise HostRejected(f"slow host: pinned H2D {pinned} GB/s < {min_pinned_gbps}")  # Modal retries on a new container
    for mb in table_mbs.split():
        _, out = stream(f"./bin/bench_gather {mb} {rows} 32 {d}", work, env)
        files[f"bench_gather_{mb}mb.txt"] = out
    return files


def save(files, subdir):
    out_dir = os.path.join(REPO, "results", "modal", subdir)
    os.makedirs(out_dir, exist_ok=True)
    for name, text in files.items():
        with open(os.path.join(out_dir, name), "w") as f:
            f.write(text)
    print(f"saved {len(files)} files in {out_dir}:")
    for name in sorted(files):
        print("  ", name, f"({len(files[name])} bytes)")


@app.local_entrypoint()
def main(
    job: str = "both",
    cfg: str = "large",
    fracs: str = "0 0.01 0.05 0.1 0.25",
    reps: int = 1,
    baseline_cfgs: str = "small medium_fit large",
    baseline_reps: int = 3,
    baseline_modes: str = "gpu cpu",
    large_reps: int = 1,
    table_mbs: str = "2048 49000",
    min_pinned_gbps: float = 0.0,
    require_mem_gb: int = 0,
):
    """Starts the job(s) with spawn() so they keep running on Modal if this laptop sleeps (use `modal run --detach`)."""
    if job in ("sweep", "both"):
        c = sweep.spawn(cfg, fracs, reps, min_pinned_gbps, require_mem_gb)
        print(f"sweep started: modal run scripts/modal/large.py::fetch --job sweep --cfg {cfg} --call-id {c.object_id}")
    if job in ("baseline", "both"):
        c = baseline.spawn(baseline_cfgs, baseline_modes, baseline_reps, large_reps)
        print(f"baseline started: modal run scripts/modal/large.py::fetch --job baseline --call-id {c.object_id}")
    if job == "gather":
        c = gather.spawn(table_mbs, 64, 1048576, min_pinned_gbps, require_mem_gb)
        print(f"gather started: modal run scripts/modal/large.py::fetch --job gather --call-id {c.object_id}")


@app.local_entrypoint()
def fetch(job: str, call_id: str, cfg: str = "large", tag: str = ""):
    call = modal.FunctionCall.from_id(call_id)
    try:
        files = call.get(timeout=5)
    except TimeoutError:
        print("still running; try again later (live log: `modal app logs <app id>`, id from `modal app list`)")
        return
    save(files, tag or (cfg if job == "sweep" else "baseline" if job == "baseline" else "gather"))


@app.local_entrypoint()
def gather_until_good(tries: int = 10, min_pinned_gbps: float = 22.0, require_mem_gb: int = 40, tag: str = "gather_fast40"):
    """Runs gather again on a new node until the node passes the host checks (spawn() calls did not retry on their own).
    Needs this laptop awake: the loop runs locally, each attempt runs on Modal."""
    for i in range(1, tries + 1):
        try:
            files = gather.remote("2048 49000", 64, 1048576, min_pinned_gbps, require_mem_gb)
        except HostRejected as e:
            print(f"attempt {i}/{tries} rejected: {e}", flush=True)
            continue
        save(files, tag)
        print(f"attempt {i}: saved to results/modal/{tag}", flush=True)
        return
    print(f"no good node in {tries} attempts")
