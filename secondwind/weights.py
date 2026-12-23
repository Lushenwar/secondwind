"""Read a Qwen config and assign safetensors weights without HF model classes."""
import hashlib
import json
import os
from pathlib import Path

import torch
from safetensors import safe_open

from secondwind.model import QwenForCausalLM

DEFAULT_MODEL_DIR = Path(__file__).resolve().parents[1] / "models" / "Qwen2.5-0.5B"


def model_dir():
    """Folder with config.json and the weights; SECONDWIND_MODEL_DIR overrides the default."""
    return Path(os.environ.get("SECONDWIND_MODEL_DIR") or DEFAULT_MODEL_DIR)


def weight_files(path):
    """The checkpoint's safetensors files: one, or the shards named by its index."""
    index = path / "model.safetensors.index.json"
    names = ["model.safetensors"]
    if index.is_file():
        names = sorted(set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values()))
    for name in ["config.json", *names]:
        if not (path / name).is_file():
            raise FileNotFoundError(f"{path / name} is missing. Run: python -m secondwind.download_model")
    return [path / name for name in names]


def checksum(files):
    """SHA-256 over the contents of the weight files.

    Hashing gigabytes takes seconds, so the result is kept next to the weights, together
    with each file's size, inode and change times. If any of those differ, it is redone.
    """
    stats = [[file.name, *(getattr(file.stat(), key) for key in ("st_size", "st_ino", "st_mtime_ns", "st_ctime_ns"))]
             for file in files]
    saved = files[0].with_name("checksum.json")
    try:
        record = json.loads(saved.read_text(encoding="utf-8"))
        if record["files"] == stats:
            return record["sha256"]
    except (OSError, ValueError, KeyError):
        pass
    digest = hashlib.sha256()
    for file in files:
        with file.open("rb") as stream:
            digest.update(hashlib.file_digest(stream, "sha256").digest())
    try:
        partial = saved.with_name(f"checksum-{os.getpid()}")
        partial.write_text(json.dumps({"files": stats, "sha256": digest.hexdigest()}), encoding="utf-8")
        os.replace(partial, saved)
    except OSError:
        pass  # A read-only folder only costs the time to hash again.
    return digest.hexdigest()


def load_model(path=None, device="cpu", dtype=torch.float32):
    path = Path(path) if path is not None else model_dir()
    files = weight_files(path)
    if torch.device(device).type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"Device {device} was requested, but CUDA is not available")
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))

    # Meta construction avoids first allocating and initializing a full random model.
    with torch.device("meta"):
        model = QwenForCausalLM(config)
    # Convert one tensor at a time, so the stored bf16 copy never sits in memory whole.
    # A CPU tensor already in the right dtype stays memory-mapped, so processes share its pages.
    state = {}
    for file in files:
        with safe_open(str(file), framework="pt", device="cpu") as tensors:
            for name in tensors.keys():
                state[name] = tensors.get_tensor(name).to(device).to(dtype)
    model.load_state_dict(state, strict=True, assign=True)
    model.weights_checksum = checksum(files)
    return model.eval()
