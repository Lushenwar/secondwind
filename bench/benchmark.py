"""Compare recovery by rereading with recovery from the KV backup, on cpu or cuda.

    python bench/benchmark.py --device cpu --repeats 3 --output results/cpu.json

For every length it streams a reply without a crash (time per token), then the same reply
with the active worker SIGKILLed after 20 tokens (pause). `length` is the number of positions
the second worker needs: the prompt plus those 20 tokens. Every reply must equal the first
uninterrupted one, or the run fails.
"""
import argparse
import json
import os
import platform
import signal
import statistics
import sys
import time
from functools import partial
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from secondwind.backup import Open, create_segment
from secondwind.cpu import configure_cpu
from secondwind.kv_copy import KVBackup
from secondwind.router import Router
from secondwind.shared_weights import shared_weights_dir
from secondwind.weights import load_model

KILL_AFTER = 20
NEW_TOKENS = 40
MODES = {"reread": False, "backup": True}


def make_prompt(length):
    """The longest fixture prompt, repeated and cut to size."""
    cases = json.loads((ROOT / "tests" / "hf_greedy.json").read_text(encoding="utf-8"))["cases"]
    text = cases[-1]["prompt_ids"]
    return (text * (length // len(text) + 1))[:length - KILL_AFTER]


def timed_reply(router, prompt, kill):
    router.wait_ready()
    router.deaths.clear()
    tokens, times, start = [], [], time.monotonic()
    for token in router.stream(prompt, NEW_TOKENS):
        tokens.append(token)
        times.append(time.monotonic())
        if kill and len(tokens) == KILL_AFTER:
            os.kill(router.active_pid, signal.SIGKILL)
    return tokens, times[0] - start, [after - before for before, after in zip(times, times[1:])]


def measure_replies(load, lengths, repeats):
    rows, expected = [], {}
    for repeat in range(repeats):
        # Alternate which mode goes first, so slow drift does not favour one of them.
        for mode in sorted(MODES, reverse=bool(repeat % 2)):
            with Router(load, backup=MODES[mode]) as router:
                for length in lengths:
                    prompt = make_prompt(length)
                    tokens, first, gaps = timed_reply(router, prompt, kill=False)
                    if tokens != expected.setdefault(length, tokens):
                        raise SystemExit(f"Uninterrupted replies differ at length {length}, mode {mode}")
                    resumed, _, _ = timed_reply(router, prompt, kill=True)
                    if resumed != tokens:
                        raise SystemExit(f"Reply changed after a crash at length {length}, mode {mode}")
                    router.wait_ready()
                    death = router.deaths[0]
                    if len(router.deaths) != 1 or death.exitcode != -signal.SIGKILL:
                        raise SystemExit(f"Expected one SIGKILL, saw {router.deaths}")
                    rows.append({"repeat": repeat, "mode": mode, "length": length, "pause_s": death.pause,
                                 "restored": death.restored, "reread": death.reread, "note": death.note,
                                 "first_token_s": first, "token_ms": 1000 * statistics.median(gaps)})
                    print(json.dumps(rows[-1]), flush=True)
    return rows


def measure_copies(load, device, lengths, repeats=20):
    """Time the backup's own work, without a model running: one token, a whole prompt, a restore."""
    model = load()
    spec, rows = model.cache_spec(), []
    for length in lengths:
        capacity = length + repeats
        cache = model.create_cache(capacity)
        cache.keys.normal_()
        cache.values.normal_()
        ids = [index % 1000 for index in range(capacity)]
        segment = create_segment(Open("copy", spec, capacity))
        backup = KVBackup(segment.shm.name, "copy", spec, capacity)
        try:
            def timed(action):
                if device == "cuda":
                    torch.cuda.synchronize()
                start = time.perf_counter()
                action()
                if device == "cuda":
                    torch.cuda.synchronize()
                return 1000 * (time.perf_counter() - start)

            prompts, restores, tokens = [], [], []
            for _ in range(5):
                backup.publish(0)
                cache.length = length
                prompts.append(timed(lambda: backup.save(ids, cache)))
                target = model.create_cache(capacity)
                restores.append(timed(lambda: backup.restore(ids[:length + 1], target)))
                assert torch.equal(target.keys[:, :, :length], cache.keys[:, :, :length])
            for cache.length in range(length + 1, capacity + 1):
                tokens.append(timed(lambda: backup.save(ids, cache)))
        finally:
            backup.close()
            segment.close()
            segment.shm.unlink()
        rows.append({"length": length, "megabytes": length * spec["record_bytes"] / 1e6,
                     "save_prompt_ms": statistics.median(prompts), "restore_ms": statistics.median(restores),
                     "save_token_ms": statistics.median(tokens)})
        print(json.dumps(rows[-1]), flush=True)
    return rows


def summarize(replies, copies):
    lines = ["length  mode    pause s: median (min-max)  restored  reread  ms/token  first token s"]
    for length in sorted({row["length"] for row in replies}):
        for mode in MODES:
            rows = [row for row in replies if (row["length"], row["mode"]) == (length, mode)]
            pauses = [row["pause_s"] for row in rows]
            middle = {key: statistics.median(row[key] for row in rows)
                      for key in ("restored", "reread", "token_ms", "first_token_s")}
            lines.append(f"{length:6}  {mode}  {statistics.median(pauses):7.3f} ({min(pauses):.3f}-{max(pauses):.3f})"
                         f"{middle['restored']:14.0f}{middle['reread']:8.0f}{middle['token_ms']:10.1f}"
                         f"{middle['first_token_s']:15.3f}")
    lines.append("length       MB  save prompt ms  restore ms  save one token ms")
    for row in copies:
        lines.append(f"{row['length']:6}{row['megabytes']:9.1f}{row['save_prompt_ms']:16.2f}"
                     f"{row['restore_ms']:12.2f}{row['save_token_ms']:19.3f}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--lengths", type=int, nargs="+", default=[60, 270, 600, 1500])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--weights", type=Path, help="folder with float32 weights (default: made on first use)")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.lengths) <= KILL_AFTER or args.repeats < 1:
        parser.error(f"lengths must be above {KILL_AFTER} and repeats at least 1")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("cuda is not available")
    configure_cpu()
    started = time.monotonic()
    load = partial(load_model, args.weights or shared_weights_dir(), device=args.device)
    copies = measure_copies(load, args.device, args.lengths)
    replies = measure_replies(load, args.lengths, args.repeats)
    device = torch.cuda.get_device_name(0) if args.device == "cuda" else f"{platform.machine()} CPU"
    result = {"device": device, "torch": torch.__version__, "dtype": "float32", "kill_after": KILL_AFTER,
              "seconds": round(time.monotonic() - started, 1), "replies": replies, "copies": copies}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"\n{device}, torch {torch.__version__}, {args.repeats} repeats, {result['seconds']:.0f} s in total")
    print(summarize(replies, copies))
    return result


if __name__ == "__main__":
    main()
