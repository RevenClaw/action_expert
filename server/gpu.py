"""Pick a GPU with enough free memory. The server is shared, so never start on a busy one."""
import os
import subprocess
import sys

NEED_MIB = 10000


def pick(need_mib=NEED_MIB):
    """Returns the index of the GPU to use. Exits with the list of current users if none has room."""
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,name,memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True
    ).stdout
    gpus = [(i.strip(), name.strip(), int(free)) for i, name, free in (line.split(",") for line in out.strip().splitlines())]
    allowed = os.environ.get("CUDA_VISIBLE_DEVICES")
    if allowed:
        gpus = [g for g in gpus if g[0] in allowed.split(",")]
    if not gpus:
        sys.exit(f"no GPU matches CUDA_VISIBLE_DEVICES={allowed!r}")
    index, name, free = max(gpus, key=lambda g: g[2])
    if free < need_mib:
        users = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv"], capture_output=True, text=True
        ).stdout
        sys.exit(f"GPU {index} ({name}) has only {free} MiB free, needs {need_mib}. In use by:\n{users}")
    print(f"using GPU {index} ({name}), {free} MiB free", flush=True)
    return index


if __name__ == "__main__":
    pick()
