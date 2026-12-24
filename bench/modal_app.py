"""Run one project command on Modal. Every run costs money.

    modal run bench/modal_app.py --step prepare --size 0.5B
    modal run bench/modal_app.py --step check_shared
    modal run bench/modal_app.py --step tests
    modal run bench/modal_app.py --step gpu_kills --name kills-backup-1 --args "--mode backup --kills 100"
    modal run bench/modal_app.py --step benchmark --name l4-fp32-1 --args "--repeats 7 --lengths 60 250"
    modal run bench/modal_app.py --step detect --args "--dtype bfloat16"
    modal run bench/modal_app.py --step many_chats --name many-bf16-1 --args "--dtype bfloat16 --repeats 10 --seed 1"

SECONDWIND_GPU picks the hardware (default L4, for example L4:2 or A100-40GB).
Limits: one container at a time, 30 minutes, no retries, nothing deployed or kept running.
"""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import modal

REMOTE = Path("/root/secondwind")
STORE = Path("/models")
VOLUME = modal.Volume.from_name("secondwind-models", create_if_missing=True)
GPU = os.environ.get("SECONDWIND_GPU", "L4")
MINUTES = int(os.environ.get("SECONDWIND_MINUTES", "30"))
CORES, MEMORY = 4, 32


def build_image():
    root = Path(__file__).resolve().parents[1]
    pins = dict(line.split("==") for line in (root / "requirements.txt").read_text().splitlines() if "==" in line)
    wanted = ["safetensors", "tokenizers", "huggingface-hub", "numpy", "pytest", "transformers"]
    ignore = ["**/__pycache__"]
    return (modal.Image.debian_slim(python_version="3.14")
            .pip_install(f"torch=={pins['torch'].split('+')[0]}+cu132",
                         index_url="https://download.pytorch.org/whl/cu132",
                         extra_index_url="https://pypi.org/simple")
            .pip_install(*(f"{name}=={pins[name]}" for name in wanted))
            .add_local_dir(root / "secondwind", str(REMOTE / "secondwind"), ignore=ignore)
            .add_local_dir(root / "bench", str(REMOTE / "bench"), ignore=ignore)
            .add_local_dir(root / "tests", str(REMOTE / "tests"), ignore=ignore)
            .add_local_file(root / "pytest.ini", str(REMOTE / "pytest.ini")))


# Containers import this file too, but only the local side has the project to build from.
image = build_image() if modal.is_local() else None
app = modal.App("secondwind", image=image)
limits = {"timeout": 60 * MINUTES, "max_containers": 1, "min_containers": 0, "scaledown_window": 2, "retries": 0,
          "volumes": {str(STORE): VOLUME}}


@app.function(cpu=2, memory=8192, **limits)
def prepare(size):
    """Download a pinned checkpoint into the volume, on cheap CPU time."""
    started = time.monotonic()
    subprocess.run([sys.executable, "-m", "secondwind.download_model", size], cwd=REMOTE, check=True)
    source = REMOTE / "models" / f"Qwen2.5-{size}"
    shutil.copytree(source, STORE / source.name, dirs_exist_ok=True, ignore=shutil.ignore_patterns(".cache"))
    VOLUME.commit()
    return {"exit_code": 0, "container_s": time.monotonic() - started}


@app.function(gpu=GPU, cpu=CORES, memory=1024 * MEMORY, **limits)
def gpu(command, size):
    """Run a command with the weights on local disk and return its exit code and the JSON it wrote."""
    started = time.monotonic()
    models, output = REMOTE / "models", REMOTE / "output.json"
    shutil.copytree(STORE / f"Qwen2.5-{size}", models / f"Qwen2.5-{size}")
    print(f"weights copied in {time.monotonic() - started:.1f} s", flush=True)
    command = [sys.executable, "-u", *(str(output) if part == "OUTPUT" else part for part in command)]
    environment = {**os.environ, "SECONDWIND_TEST_DEVICE": "cuda"}
    try:
        status = subprocess.run(command, cwd=REMOTE, env=environment,
                                timeout=60 * MINUTES - 60 - (time.monotonic() - started)).returncode
    except subprocess.TimeoutExpired:
        status = "timeout"
    result = json.loads(output.read_text()) if output.exists() else {}
    return {"exit_code": status, "container_s": time.monotonic() - started, **result}


@app.local_entrypoint()
def main(step: str, name: str = "", size: str = "0.5B", args: str = ""):
    root = Path(__file__).resolve().parents[1]
    commit = subprocess.run(["git", "describe", "--always", "--dirty", "--abbrev=12"], cwd=root,
                            capture_output=True, text=True).stdout.strip()
    if step == "prepare":
        result = prepare.remote(size)
    elif step == "tests":
        result = gpu.remote(["-m", "pytest", "-v", "-rP", "--tb=short", *args.split()], size)
    elif step in ("check_shared", "detect", "gpu_kills", "hf_match", "benchmark", "many_chats"):
        result = gpu.remote([f"bench/{step}.py", "--device", "cuda", "--size", size, "--commit", commit,
                             "--output", "OUTPUT", *args.split()], size)
    else:
        raise SystemExit("--step must be prepare, check_shared, detect, tests, gpu_kills, hf_match, benchmark or many_chats")
    result = {"step": step, "gpu_request": None if step == "prepare" else GPU, "arguments": args, **result}
    output = root / "results" / "gpu" / f"{name or step}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(f"exit code {result['exit_code']}, {result['container_s']:.0f} s in the container, saved {output}")
    if result["exit_code"]:
        raise SystemExit(1)
