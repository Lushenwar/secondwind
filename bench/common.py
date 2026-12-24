"""Pieces shared by the bench scripts."""
import json
import os
import platform
import random
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]


def add_common_arguments(parser):
    parser.add_argument("--device", default="cpu", help="cpu, cuda or cuda:N")
    parser.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32")
    parser.add_argument("--size", default="0.5B", help="Qwen2.5 size, for the default weights folder and the record")
    parser.add_argument("--weights", type=Path, help="folder with the checkpoint")
    parser.add_argument("--commit", help="recorded as is; default: ask git")
    parser.add_argument("--output", type=Path)


def weights_dir(args):
    if args.weights:
        return args.weights
    if args.device == "cpu" and args.size == "0.5B" and args.dtype == "float32":
        from secondwind.shared_weights import shared_weights_dir
        return shared_weights_dir()  # One copy for all workers: two private ones may not fit.
    return ROOT / "models" / f"Qwen2.5-{args.size}"


def describe(args):
    """What a result needs to be understood later."""
    cuda = args.device.startswith("cuda")
    if cuda and not torch.cuda.is_available():
        raise SystemExit("cuda is not available")
    driver = None
    if cuda:
        driver = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                capture_output=True, text=True).stdout.split("\n")[0]
    commit = args.commit
    if commit is None:
        commit = subprocess.run(["git", "describe", "--always", "--dirty", "--abbrev=12"], cwd=ROOT,
                                capture_output=True, text=True).stdout.strip() or None
    return {"model": f"Qwen2.5-{args.size}", "dtype": args.dtype,
            "device": torch.cuda.get_device_name(0) if cuda else f"{platform.machine()} CPU",
            "gpus": torch.cuda.device_count() if cuda else 0, "python": platform.python_version(),
            "container": os.environ.get("MODAL_TASK_ID"), "torch": torch.__version__, "cuda": torch.version.cuda, "driver": driver, "commit": commit}


def save(result, output):
    """Called after every step, so a run that is cut off still leaves its data."""
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=1), encoding="utf-8")


def gpu_memory():
    """Used MB of the first GPU, over all processes. PyTorch only counts its own process."""
    answer = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "--id=0"],
                            capture_output=True, text=True).stdout.split()
    return int(answer[0]) if answer else None


@torch.inference_mode()
def replay(model, prompt, tokens):
    """Run a finished reply through the model in one pass, to check every token at once.

    Returns [(how far the token is below the best one, gap between the two best), ...]. In a greedy
    reply the first number is 0, or tiny where two tokens were almost tied. After a lost or repeated
    token it is not.
    """
    weight = model.model.embed_tokens.weight
    ids = torch.tensor([[*prompt, *tokens[:-1]]], device=weight.device)
    logits = torch.nn.functional.linear(model.model(ids)[0, len(prompt) - 1:], weight).float()
    best = logits.topk(2).values
    chosen = logits.gather(1, torch.tensor(tokens, device=weight.device)[:, None])[:, 0]
    return list(zip((best[:, 0] - chosen).tolist(), (best[:, 0] - best[:, 1]).tolist()))


def long_text(tokenizer_file):
    """About 100,000 tokens of English that never repeats: the language reference that comes with Python."""
    from pydoc_data.topics import topics
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(tokenizer_file)).encode("\n\n".join(topics[name] for name in sorted(topics))).ids


def cut(text, length, *seed):
    """A piece of the text, from a place that depends only on the seed."""
    start = random.Random(repr(seed)).randrange(len(text) - length)
    return text[start:start + length]


def fixture_cases():
    return json.loads((ROOT / "tests" / "hf_greedy.json").read_text(encoding="utf-8"))["cases"]
