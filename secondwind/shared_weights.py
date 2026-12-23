"""One float32 copy of the weights on disk, memory-mapped by every worker.

The checkpoint stores bf16. Converting it in each worker would cost about 2 GB of
private memory per worker. Mapping one converted file lets the kernel keep a single
copy in the page cache, and a replacement worker starts without converting anything.
"""
import os
import shutil

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from secondwind.weights import DEFAULT_MODEL_DIR, model_dir, require_checkpoint

SHARED_DIR = DEFAULT_MODEL_DIR.with_name(DEFAULT_MODEL_DIR.name + "-fp32")


def shared_weights_dir(target=SHARED_DIR):
    """Return a folder with float32 weights, converting the checkpoint on first use."""
    source = model_dir()
    require_checkpoint(source)
    stat = (source / "model.safetensors").stat()
    stamp = f"{stat.st_size}-{stat.st_mtime_ns}"
    weights = target / "model.safetensors"
    if weights.is_file():
        with safe_open(str(weights), framework="pt") as file:
            if (file.metadata() or {}).get("source") == stamp:
                return target
    target.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source / "config.json", target / "config.json")
    with safe_open(str(source / "model.safetensors"), framework="pt") as file:
        tensors = {name: file.get_tensor(name).to(torch.float32) for name in file.keys()}
    # Write aside, then rename: a crash here must not leave a half-written file behind,
    # and workers that still map an old file keep it intact.
    partial = target / f"partial-{os.getpid()}"
    save_file(tensors, str(partial), metadata={"source": stamp})
    partial.chmod(0o444)
    os.replace(partial, weights)
    return target
