"""Read a Qwen config and assign safetensors weights without HF model classes."""
import json
import os
from pathlib import Path

import torch
from safetensors import safe_open

from secondwind.model import QwenForCausalLM

DEFAULT_MODEL_DIR = Path(__file__).resolve().parents[1] / "models" / "Qwen2.5-0.5B"


def model_dir():
    """Folder with config.json and model.safetensors; SECONDWIND_MODEL_DIR overrides the default."""
    return Path(os.environ.get("SECONDWIND_MODEL_DIR") or DEFAULT_MODEL_DIR)


def require_checkpoint(path):
    for name in ("config.json", "model.safetensors"):
        if not (path / name).is_file():
            raise FileNotFoundError(f"{path / name} is missing. Run: python -m secondwind.download_model")


def load_model(path=None, device="cpu", dtype=torch.float32):
    path = Path(path) if path is not None else model_dir()
    require_checkpoint(path)
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))

    # Meta construction avoids first allocating and initializing a full random model.
    with torch.device("meta"):
        model = QwenForCausalLM(config)
    # Convert one tensor at a time, so the stored bf16 copy never sits in memory whole.
    # A tensor already in the right dtype stays memory-mapped, so processes share its pages.
    with safe_open(str(path / "model.safetensors"), framework="pt", device="cpu") as file:
        state = {name: file.get_tensor(name).to(device=device, dtype=dtype) for name in file.keys()}
    model.load_state_dict(state, strict=True, assign=True)
    return model.eval()
