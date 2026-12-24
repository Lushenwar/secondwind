"""Compare recovery by rereading with recovery from the KV backup, on cpu or cuda.

    python bench/benchmark.py --lengths 60 270 --repeats 2 --output results/cpu.json

A crash trial SIGKILLs the active worker right after the user gets token 8 and times the
gap until token 9. `length` is what the second worker needs: the prompt plus 8 tokens.
All trials, both modes and all lengths, run in one random order on the same two workers.
The gap is split into:
  detect   last token before the crash -> the router knows that the worker is dead
  recover  -> backup mode: the KV cache is restored. Reread mode: the new token has arrived,
           because one forward pass both rereads the chat and produces the next token
  first    backup mode only: -> the new token has arrived
Speed trials stream a longer reply without a crash, for tokens per second.
"""
import argparse
import os
import random
import signal
import statistics
import time
from functools import partial

import torch

from common import add_common_arguments, describe, fixture_cases, save, weights_dir
from resume_check import top2_gap
from secondwind.backup import Layout, Open, create_segment
from secondwind.cpu import configure_cpu
from secondwind.generate import generate
from secondwind.kv_copy import KVBackup
from secondwind.router import Router
from secondwind.weights import checksum, load_model, weight_files

KILL_AFTER = 8
CRASH_TOKENS = 16
MODES = {"reread": False, "backup": True}


def make_prompt(length):
    """The longest fixture prompt, repeated and cut to size."""
    text = fixture_cases()[-1]["prompt_ids"]
    return (text * (length // len(text) + 1))[:length - KILL_AFTER]


def timed_reply(router, length, mode, count, kill):
    router.wait_ready()
    router.deaths.clear()
    router.use_backup = MODES[mode]
    tokens, times, start = [], [], time.monotonic()
    for token in router.stream(make_prompt(length), count):
        times.append(time.monotonic())
        tokens.append(token)
        if kill and len(tokens) == KILL_AFTER:
            os.kill(router.active_pid, signal.SIGKILL)
    return tokens, start, times


def speed_trial(router, length, mode, count):
    tokens, start, times = timed_reply(router, length, mode, count, kill=False)
    return tokens, {"length": length, "mode": mode, "first_token_ms": 1000 * (times[0] - start),
                    "tokens_per_s": (count - 1) / (times[-1] - times[0])}


def crash_trial(router, length, mode, expected):
    tokens, _, _ = timed_reply(router, length, mode, CRASH_TOKENS, kill=True)
    router.wait_ready()  # The exit code may come later than the rest of the reply.
    death, = router.deaths  # Exactly one worker may have died.
    if death.exitcode != -signal.SIGKILL or death.logged != KILL_AFTER or len(tokens) != CRASH_TOKENS:
        raise SystemExit(f"Unexpected crash: {death}")
    if death.reread != (length if mode == "reread" else 1):
        raise SystemExit(f"Processed {death.reread} positions again in {mode} mode at {length}: {death.note}")
    recovered_at = death.resumed_at if mode == "reread" else death.started_at
    different = next((index for index, pair in enumerate(zip(tokens, expected)) if pair[0] != pair[1]), None)
    return {"length": length, "mode": mode, "pause_ms": 1000 * death.pause,
            "detect_ms": 1000 * (death.detected_at - death.last_token_at),
            "recover_ms": 1000 * (recovered_at - death.detected_at),
            "first_ms": 1000 * (death.resumed_at - recovered_at),
            "from_slot": death.slot, "different_from": different}


def measure_parts(load, lengths, repeats=5):
    """Time the backup's own work and a bare, warm first pass, in this process, with no workers."""
    model = load()
    spec, rows = model.cache_spec(), []

    def timed(action):
        if model.model.embed_tokens.weight.is_cuda:
            torch.cuda.synchronize()
        start = time.perf_counter()
        action()
        if model.model.embed_tokens.weight.is_cuda:
            torch.cuda.synchronize()
        return 1000 * (time.perf_counter() - start)

    for length in lengths:
        capacity = length + 20
        cache = model.create_cache(capacity)
        ids = (make_prompt(length + KILL_AFTER) + [0] * 20)[:capacity]
        prefills = []
        for _ in range(repeats + 1):
            cache.reset()
            prefills.append(timed(lambda: next(generate(model, ids[:length], 1, cache=cache))))
        segment = create_segment(Open("parts", spec, capacity))
        backup = KVBackup(segment.shm.name, "parts", spec, capacity, pin=cache.device.type == "cuda")
        try:
            saves, restores, tokens = [], [], []
            for _ in range(repeats):
                backup.publish(0)
                cache.length = length
                saves.append(timed(lambda: backup.save(ids, cache)))
                target = model.create_cache(capacity)
                restores.append(timed(lambda: backup.restore(ids[:length] + [0], target)))
                assert torch.equal(target.keys[:, :, :length], cache.keys[:, :, :length])
            for cache.length in range(length + 1, capacity + 1):
                tokens.append(timed(lambda: backup.save(ids, cache)))
        finally:
            backup.close()
            segment.close()
            segment.shm.unlink()
        rows.append({"length": length, "backup_mb": Layout(spec, length).size / 1e6,
                     "record_bytes": spec["record_bytes"], "prefill_ms": statistics.median(prefills[1:]),
                     "save_prompt_ms": statistics.median(saves), "restore_ms": statistics.median(restores),
                     "save_token_ms": statistics.median(tokens)})
        print(rows[-1], flush=True)
    return rows


def add_gaps(load, crashes, expected):
    """For every reply that changed, find how close the two best tokens were at that point."""
    changed = [row for row in crashes if row["different_from"] is not None]
    if changed:
        model = load()
        for row in changed:
            tokens = make_prompt(row["length"]) + expected[row["length"]][:row["different_from"]]
            row["top2_gap"] = top2_gap(next(generate(model, tokens, 1))[1].float())


def summarize(crashes, speeds, parts):
    lines = ["length mode      n  pause ms: median (min-max)      detect recover   first  tokens/s  first token ms  changed"]
    for length in sorted({row["length"] for row in crashes}):
        for mode in MODES:
            rows = [row for row in crashes if (row["length"], row["mode"]) == (length, mode)]
            fast = [row for row in speeds if (row["length"], row["mode"]) == (length, mode)]
            if not rows or not fast:
                continue
            middle = {key: statistics.median(row[key] for row in rows)
                      for key in ("pause_ms", "detect_ms", "recover_ms", "first_ms")}
            pauses = [row["pause_ms"] for row in rows]
            lines.append(f"{length:6} {mode} {len(rows):4} {middle['pause_ms']:9.1f} ({min(pauses):.1f}-{max(pauses):.1f})"
                         f"{middle['detect_ms']:14.1f}{middle['recover_ms']:8.1f}{middle['first_ms']:8.1f}"
                         f"{statistics.median(row['tokens_per_s'] for row in fast):10.1f}"
                         f"{statistics.median(row['first_token_ms'] for row in fast):16.1f}"
                         f"{sum(row['different_from'] is not None for row in rows):9}")
    lines.append("length  backup MB  bare first pass ms  save prompt ms  restore ms  save one token ms")
    for row in parts:
        lines.append(f"{row['length']:6}{row['backup_mb']:11.1f}{row['prefill_ms']:20.1f}{row['save_prompt_ms']:16.1f}"
                     f"{row['restore_ms']:12.1f}{row['save_token_ms']:19.3f}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_arguments(parser)
    parser.add_argument("--second-device", help="device of the second worker, for example cuda:1 (default: the same)")
    parser.add_argument("--lengths", type=int, nargs="+", default=[60, 270])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--speed-repeats", type=int, default=2)
    parser.add_argument("--speed-tokens", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if min(args.lengths) <= KILL_AFTER or args.repeats < 1 or args.speed_repeats < 1 or args.speed_tokens < CRASH_TOKENS:
        parser.error(f"need lengths above {KILL_AFTER}, repeats of at least 1, and {CRASH_TOKENS} or more speed tokens")
    configure_cpu()
    started = time.monotonic()
    result = {**describe(args), "devices": [args.device, args.second_device or args.device], "kill_after": KILL_AFTER,
              "seed": args.seed, "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    path = weights_dir(args)
    checksum(weight_files(path))  # Hash once here, so the workers only read the saved value.
    loads = [partial(load_model, path, device=device, dtype=getattr(torch, args.dtype)) for device in result["devices"]]
    result["parts"] = measure_parts(loads[0], args.lengths)
    if args.device != "cpu":
        torch.cuda.empty_cache()
    rng, expected = random.Random(args.seed), {}
    speeds, crashes = result.setdefault("speeds", []), result.setdefault("crashes", [])
    kinds = [(length, mode) for length in args.lengths for mode in MODES]
    with Router(loads, notify=lambda message: None) as router:
        trials = kinds * args.speed_repeats
        rng.shuffle(trials)
        for length, mode in trials:
            tokens, row = speed_trial(router, length, mode, args.speed_tokens)
            speeds.append(row)
            if tokens != expected.setdefault(length, tokens):
                raise SystemExit(f"Two uninterrupted replies differ at length {length}")
        save(result, args.output)
        trials = kinds * args.repeats
        rng.shuffle(trials)
        for number, (length, mode) in enumerate(trials, 1):
            crashes.append(crash_trial(router, length, mode, expected[length]))
            print(f"{number}/{len(trials)}", crashes[-1], flush=True)
            result["seconds"] = round(time.monotonic() - started, 1)
            save(result, args.output)
    add_gaps(loads[0], crashes, expected)
    result.update(seconds=round(time.monotonic() - started, 1), complete=True)
    save(result, args.output)
    print(f"\n{result['model']} {result['dtype']}, {result['device']}, torch {result['torch']}, {result['seconds']:.0f} s")
    print(summarize(crashes, speeds, result["parts"]))


if __name__ == "__main__":
    main()
