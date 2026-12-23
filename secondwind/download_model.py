"""Download the pinned Qwen checkpoint into the default model folder.

SECONDWIND_MODEL_DIR is ignored on purpose: it may point at a folder that belongs
to something else, and a download must never write there.
"""
from huggingface_hub import snapshot_download

from secondwind.weights import DEFAULT_MODEL_DIR

MODEL_ID = "Qwen/Qwen2.5-0.5B"
REVISION = "060db6499f32faf8b98477b0a26969ef7d8b9987"
ALLOW_PATTERNS = ["config.json", "model.safetensors", "tokenizer.json",
                  "tokenizer_config.json", "vocab.json", "merges.txt"]

if __name__ == "__main__":
    path = snapshot_download(repo_id=MODEL_ID, revision=REVISION, local_dir=DEFAULT_MODEL_DIR,
                             allow_patterns=ALLOW_PATTERNS)
    print(f"Downloaded {MODEL_ID} at {REVISION} to {path}")
