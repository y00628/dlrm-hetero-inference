"""Print the hardware a Modal A100 container actually gets (CPU model, vCPU quota, memory limit, GPU, NVLink).
    modal run scripts/modal/spec.py
"""
import subprocess

import modal

app = modal.App("modal-spec")
image = modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")


@app.function(image=image, gpu="A100-40GB:4", memory=160 * 1024, timeout=300)
def spec():
    cmds = [
        "lscpu | grep -E 'Model name|^CPU\\(s\\)|Thread|Core|Socket'",
        "nproc",
        "cat /sys/fs/cgroup/cpu.max /sys/fs/cgroup/memory.max",
        "nvidia-smi --query-gpu=name,memory.total,pcie.link.gen.current,pcie.link.width.current --format=csv",
        "nvidia-smi nvlink -s | head -12",
        "nvidia-smi topo -m",
    ]
    for c in cmds:
        print("$", c)
        print(subprocess.run(c, shell=True, capture_output=True, text=True).stdout, flush=True)


@app.local_entrypoint()
def main():
    spec.remote()
