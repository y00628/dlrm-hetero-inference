"""Correctness of every GPU path against the CPU reference on a Modal GPU: runs scripts/ghc/phase1_eval.sh PART=1.

Run from the repo root (needs `modal` logged in; smoke.py passing first is a good idea):
    modal run --detach scripts/modal/correctness.py::main                      # tiny small medium_fit, A100-40GB
    modal run --detach scripts/modal/correctness.py::main --cfgs "tiny small"  # quicker
    modal run scripts/modal/correctness.py::fetch --call-id <id printed above> # later: collect and save the result
    MODAL_GPU=A100-80GB modal run --detach scripts/modal/correctness.py::main
The job runs on Modal (about 15-25 minutes) whether or not this laptop stays online; fetch can be repeated until done.

phase1_eval.sh compares pooled embeddings and CTR of gpu_single, gpu_e2e, gpu_tier_pool (serial and --overlap) and
gpu_tier_zerocopy (scalar and --wide=4/8/16) with bin/cpu_ref at cache fractions 0, 0.25 and 1.0, and the wide kernel
with the scalar kernel at tolerance 0. Same script, same checks as on GHC (182 on tiny+small, 91 on medium_fit there).

fetch saves the PASS/FAIL list locally to results/modal/correctness_<gpu>.txt (not committed). Nothing else is written
back to the repo. Env: MODAL_GPU (default A100-40GB), MODAL_MEM_GB (default 96).
"""
import os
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
    .pip_install("numpy", "pyarrow")
    .add_local_dir(
        REPO,
        "/src",
        ignore=modal.FilePatternMatcher("**/.git", "**/__pycache__", "data", "bin", "results", "docs", "website"),
    )
)
app = modal.App("dlrm-correctness", image=image)


@app.function(gpu=GPU, memory=MEM_GB * 1024, cpu=8, timeout=90 * 60)
def correctness(cfgs: str = "tiny small medium_fit", fracs: str = "0 0.25 1.0"):
    work = "/tmp/dlrm"
    shutil.rmtree(work, ignore_errors=True)
    shutil.copytree("/src", work)

    _, cc = subprocess.getstatusoutput("nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1")
    arch = "sm_" + cc.strip().replace(".", "")
    env = dict(
        os.environ,
        ARCH=arch,
        PART="1",
        PREPARE="0",
        CORR_CFGS=cfgs,
        CORR_FRACS=fracs,
        PY=shutil.which("python") or "python",
        WORK="/tmp/yosenl-data",
        REPO_OUT="/tmp/repo_out",
    )
    print(f"GPU={GPU} arch={arch} cfgs='{cfgs}' fracs='{fracs}'", flush=True)
    t0 = time.time()
    p = subprocess.Popen(
        "scripts/ghc/phase1_eval.sh", shell=True, cwd=work, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    for line in p.stdout:
        print(line, end="", flush=True)
    rc = p.wait()
    print(f"\nphase1_eval.sh rc={rc} after {time.time() - t0:.0f}s", flush=True)

    try:
        text = open("/tmp/yosenl-data/phase1/correctness.txt").read()
    except OSError:
        text = ""
    return rc, text


def save(rc, text, cfgs, fracs):
    lines = text.splitlines()
    n_pass = sum(1 for l in lines if l.startswith("PASS"))
    n_fail = sum(1 for l in lines if l.startswith("FAIL"))
    print(f"\n==== {n_pass} passed, {n_fail} failed (rc={rc}) on {GPU} ====")
    for l in lines:
        if l.startswith("FAIL"):
            print(l)
    out_dir = os.path.join(REPO, "results", "modal")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"correctness_{GPU.lower()}.txt")
    with open(path, "w") as f:
        f.write(f"# GPU={GPU} cfgs={cfgs} fracs={fracs} {n_pass} passed, {n_fail} failed, rc={rc}\n")
        f.write(text)
    print(f"saved {path}")


@app.local_entrypoint()
def main(cfgs: str = "tiny small medium_fit", fracs: str = "0 0.25 1.0", wait: bool = False):
    """Starts the job with spawn(), so it keeps running on Modal if this laptop sleeps or loses its network.
    Use `modal run --detach` and then `modal run scripts/modal/correctness.py::fetch --call-id <id>` to collect it.
    --wait blocks for the result instead (the run is lost if the connection drops)."""
    call = correctness.spawn(cfgs, fracs)
    print(f"started call {call.object_id}")
    print(f"collect with: modal run scripts/modal/correctness.py::fetch --call-id {call.object_id} --cfgs '{cfgs}'")
    if wait:
        rc, text = call.get()
        save(rc, text, cfgs, fracs)


@app.local_entrypoint()
def fetch(call_id: str, cfgs: str = "tiny small medium_fit", fracs: str = "0 0.25 1.0"):
    call = modal.FunctionCall.from_id(call_id)
    try:
        rc, text = call.get(timeout=5)
    except TimeoutError:
        print("still running; try again in a few minutes (live log: `modal app logs <app id>`, id from `modal app list`)")
        return
    save(rc, text, cfgs, fracs)
