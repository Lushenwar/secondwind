"""Download a pinned Qwen checkpoint into the models folder.

    python -m secondwind.download_model [0.5B | 1.5B | 3B]

SECONDWIND_MODEL_DIR is ignored on purpose: it may point at a folder that belongs
to something else, and a download must never write there.
"""
import sys

from huggingface_hub import snapshot_download

from secondwind.weights import DEFAULT_MODEL_DIR

REVISIONS = {"0.5B": "060db6499f32faf8b98477b0a26969ef7d8b9987",
             "1.5B": "8faed761d45a263340a0528343f099c05c9a4323",
             "3B": "3aab1f1954e9cc14eb9509a215f9e5ca08227a9b"}
MODEL_ID, REVISION = "Qwen/Qwen2.5-0.5B", REVISIONS["0.5B"]
ALLOW_PATTERNS = ["config.json", "*.safetensors", "*.safetensors.index.json", "tokenizer.json",
                  "tokenizer_config.json", "vocab.json", "merges.txt"]


def download(size="0.5B"):
    path = DEFAULT_MODEL_DIR.with_name(f"Qwen2.5-{size}")
    snapshot_download(repo_id=f"Qwen/Qwen2.5-{size}", revision=REVISIONS[size], local_dir=path,
                      allow_patterns=ALLOW_PATTERNS)
    return path


if __name__ == "__main__":
    size = sys.argv[1] if len(sys.argv) > 1 else "0.5B"
    if size not in REVISIONS:
        sys.exit(f"Unknown size {size}. Choose from: {', '.join(REVISIONS)}")
    print(f"Downloaded Qwen2.5-{size} at {REVISIONS[size]} to {download(size)}")
