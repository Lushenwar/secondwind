"""Check that this machine can do what the KV backup needs, before paying for a benchmark.

    python bench/check_shared.py --device cuda

1. A process copies a tensor from the device to shared memory and is SIGKILLed right after.
   Another process restores it to the device and compares every byte.
2. Copy speed between the device and shared memory, as it is and pinned with cudaHostRegister.
"""
import argparse
import json
import multiprocessing
import os
import shutil
import signal
import statistics
import sys
import time
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from secondwind.backup import BackupProcess, Free, Layout, Open

SHAPE = [2, 24, 2, 64]  # One position of Qwen2.5-0.5B: key/value, layers, KV heads, head dim.
RECORD = 2 * 24 * 2 * 64 * 4
POSITIONS = 1500
SPEC = {"model_id": "check", "dtype": "float32", "record_shape": SHAPE, "record_bytes": RECORD,
        "max_positions": POSITIONS}


def pattern(device):
    values = torch.arange(POSITIONS * RECORD // 4, dtype=torch.float32, device=device)
    return values.view(POSITIONS, *SHAPE)


class Mapped:
    """The records of a segment as a tensor, optionally pinned for the GPU."""

    def __init__(self, name, pin):
        self.shm = SharedMemory(name, track=False)
        self.tensor = torch.frombuffer(self.shm.buf, dtype=torch.float32, count=POSITIONS * RECORD // 4,
                                       offset=Layout(SPEC, POSITIONS).records).view(POSITIONS, *SHAPE)
        self.pinned = pin
        if pin:
            # Pin the pages of the existing mapping; pin_memory() would make a private copy instead.
            error = torch.cuda.cudart().cudaHostRegister(self.tensor.data_ptr(), POSITIONS * RECORD, 0)
            if int(error) != 0 or not self.tensor.is_pinned():
                raise RuntimeError(f"cudaHostRegister failed: {error}")

    def close(self):
        if self.pinned:
            torch.cuda.cudart().cudaHostUnregister(self.tensor.data_ptr())
        self.tensor = None
        self.shm.close()


def writer(name, device, pin, events):
    mapped = Mapped(name, pin)
    mapped.tensor.copy_(pattern(device))
    events.send("copied")
    os.kill(os.getpid(), signal.SIGKILL)


def reader(name, device, pin, events):
    mapped = Mapped(name, pin)
    events.send(torch.equal(mapped.tensor.to(device), pattern(device)))
    mapped.close()


def run_child(target, *args):
    context = multiprocessing.get_context("spawn")
    events, child_events = context.Pipe(duplex=False)
    process = context.Process(target=target, args=(*args, child_events))
    process.start()
    child_events.close()
    try:
        message = events.recv()
    except EOFError:
        message = None
    process.join()
    return message, process.exitcode


def copy_speeds(name, device, pin):
    mapped, source, rows = Mapped(name, pin), pattern(device), {}
    try:
        for label, count in (("token", 1), ("prompt", POSITIONS)):
            for way in ("to_shared", "from_shared"):
                times = []
                for _ in range(20):
                    if device == "cuda":
                        torch.cuda.synchronize()
                    start = time.perf_counter()
                    if way == "to_shared":
                        mapped.tensor[:count].copy_(source[:count])
                    else:
                        source[:count].copy_(mapped.tensor[:count])
                    if device == "cuda":
                        torch.cuda.synchronize()
                    times.append(1000 * (time.perf_counter() - start))
                rows[f"{label}_{way}_ms"] = round(statistics.median(times), 4)
    finally:
        mapped.close()
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("cuda is not available")
    result = {"device": torch.cuda.get_device_name(0) if args.device == "cuda" else "cpu",
              "torch": torch.__version__, "shm_free_gb": round(shutil.disk_usage("/dev/shm").free / 1e9, 2)}
    failed = False
    owner = BackupProcess()
    try:
        # Pinning needs a GPU driver, so on a CPU machine that half is reported as not tested.
        for label, pin in (("pageable", False), ("pinned", True)):
            if pin and args.device == "cpu":
                result[label] = "not tested: needs cuda"
                continue
            opened = owner.call(Open(label, SPEC, POSITIONS))
            if opened.name is None:
                raise RuntimeError(f"No shared memory: {opened.reason}")
            try:
                message, exitcode = run_child(writer, opened.name, args.device, pin)
                intact, _ = run_child(reader, opened.name, args.device, pin)
                result[label] = {"writer_exit_code": exitcode, "intact_after_kill": intact is True}
                failed |= message != "copied" or exitcode != -signal.SIGKILL or intact is not True
                result[label].update(copy_speeds(opened.name, args.device, pin))
            except RuntimeError as error:
                result[label], failed = f"FAILED: {error}", True
            owner.call(Free(opened.name))
    finally:
        owner.stop()
    result["passed"] = not failed
    print(json.dumps(result, indent=1))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=1), encoding="utf-8")
    sys.exit(failed)


if __name__ == "__main__":
    main()
