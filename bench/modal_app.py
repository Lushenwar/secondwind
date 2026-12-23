"""Run the check and the benchmark on one Modal L4. Each command costs money.

    modal run bench/modal_app.py --step prepare     weights into a volume, no GPU
    modal run bench/modal_app.py --step check       shared memory and pinned copies
    modal run bench/modal_app.py --step benchmark   backup against rereading

Limits: one container at a time, 10 minutes, no retries, nothing kept running.
"""
import json
import subprocess
import sys
from pathlib import Path

import modal

REMOTE = Path("/root/secondwind")
VOLUME = modal.Volume.from_name("secondwind-models", create_if_missing=True)
TIMEOUT = 600


def build_image():
    root = Path(__file__).resolve().parents[1]
    pins = dict(line.split("==") for line in (root / "requirements.txt").read_text().splitlines() if "==" in line)
    wanted = ["safetensors", "tokenizers", "huggingface-hub", "numpy"]
    return (modal.Image.debian_slim(python_version="3.14")
            .pip_install(f"torch=={pins['torch'].split('+')[0]}+cu132",
                         index_url="https://download.pytorch.org/whl/cu132",
                         extra_index_url="https://pypi.org/simple")
            .pip_install(*(f"{name}=={pins[name]}" for name in wanted))
            .add_local_dir(root / "secondwind", str(REMOTE / "secondwind"), ignore=["**/__pycache__"])
            .add_local_dir(root / "bench", str(REMOTE / "bench"), ignore=["**/__pycache__"])
            .add_local_file(root / "tests" / "hf_greedy.json", str(REMOTE / "tests" / "hf_greedy.json")))


# Containers import this file too, but only the local side has the project to build from.
image = build_image() if modal.is_local() else None
app = modal.App("secondwind", image=image)
limits = {"timeout": TIMEOUT, "max_containers": 1, "min_containers": 0, "scaledown_window": 2, "retries": 0,
          "volumes": {str(REMOTE / "models"): VOLUME}}


def project_root():
    return Path(__file__).resolve().parents[1] if modal.is_local() else REMOTE


def run_script(name, *arguments):
    """Run a project script in its own process and return the JSON it wrote."""
    root = project_root()
    output = root / "results" / f"modal-{name}.json"
    output.unlink(missing_ok=True)
    command = [sys.executable, "-u", f"bench/{name}.py", "--output", str(output), *arguments]
    status = subprocess.run(command, cwd=root, timeout=TIMEOUT - 30).returncode
    result = json.loads(output.read_text()) if output.exists() else {}
    return {"exit_code": status, **result}


@app.function(cpu=2, memory=8192, **limits)
def prepare():
    """Download the pinned checkpoint and convert it once, on cheap CPU time."""
    root = project_root()
    subprocess.run([sys.executable, "-m", "secondwind.download_model"], cwd=root, check=True)
    subprocess.run([sys.executable, "-c", "from secondwind.shared_weights import shared_weights_dir as d; print(d())"],
                   cwd=root, check=True)
    VOLUME.commit()
    return {"exit_code": 0}


@app.function(gpu="L4", cpu=4, memory=16384, **limits)
def check(device="cuda"):
    return run_script("check_shared", "--device", device)


@app.function(gpu="L4", cpu=4, memory=16384, **limits)
def benchmark(device="cuda", repeats=1, lengths="60 270 600 1500"):
    # The converted file is named directly, so GPU time is never spent converting it again.
    return run_script("benchmark", "--device", device, "--repeats", str(repeats), "--lengths", *lengths.split(),
                      "--weights", str(project_root() / "models" / "Qwen2.5-0.5B-fp32"))


@app.local_entrypoint()
def main(step: str, repeats: int = 1):
    if step == "prepare":
        result = prepare.remote()
    elif step == "check":
        result = check.remote()
    elif step == "benchmark":
        result = benchmark.remote(repeats=repeats)
    else:
        raise SystemExit("--step must be prepare, check or benchmark")
    output = project_root() / "results" / f"modal-{step}.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"exit code {result['exit_code']}, saved {output}")
    if result["exit_code"]:
        raise SystemExit(1)
