"""Crash a worker while it writes many chats, and measure the pause of every one of them.

    python bench/many_chats.py --device cuda --dtype bfloat16 --chats 1 4 8 16 --lengths 1000 \\
        --repeats 10 --seed 0 --output results/many.json

`--lengths` is what each chat holds at the kill, prompt plus tokens. One value gives every chat that
length; several are dealt out in turn, so `250 1000 4000` is a mix. All trials, both modes and all
numbers of chats, run in one random order on the same router.

A crash trial waits until every chat has at least 8 tokens and SIGKILLs the worker, so the kill always
comes just after a token of the last chat to get there. A chat's pause runs from its last token before
the crash to its first one after it:
  detect   its last token -> the router knows that the worker is dead
  recover  -> the next worker has loaded the chat's backup, or without one has made room for the chat
  first    -> the chat's first new token. This includes waiting for passes and backups of other chats
A chat that goes on early can stop again while others are still being read or loaded. So the longest
silence from the crash to the end of the reply is recorded too, and so is the time of every token.
A speed trial writes the same chats without a crash. Memory is read once per kind in a run of its own,
because asking the GPU driver takes long enough to disturb a measurement.

Replies are compared twice, because in bf16 rounding can turn a near-tie either way:
  batching  a chat among others, no crash, against the same chat alone
  recovery  a chat that went through a crash, against the same group of chats without one
  repeat    one uninterrupted group against another. This is how much differs without any cause.
All three look at the same number of tokens. Every --seed has its own prompts, cut from a text that does
not repeat itself: with a repeating prompt, a reply can survive a damaged cache.
Every changed reply is run through the model once more. If a token is further below the best one than
--near-tie, or if any reply has the wrong number of tokens, the run fails.

One run is limited to --minutes. For more repeats, start it again with another --seed; bench/report.py
puts the runs together.
"""
import argparse
import os
import random
import signal
import statistics
import time
from functools import partial
from pathlib import Path

import torch

from common import add_common_arguments, describe, cut, fixture_cases, gpu_memory, long_text, replay, save, weights_dir
from secondwind.cpu import configure_cpu
from secondwind.router import Router
from secondwind.weights import checksum, load_model, model_dir, weight_files

KILL_AFTER = 8
CRASH_TOKENS = 40  # Long enough that no chat is done before the slowest one has its 8 tokens.
MODES = {"reread": False, "backup": True}


def make_prompt(length, chat):
    """Fixture text of the right length, beginning somewhere else for each chat. For the tiny model."""
    text = [token for case in fixture_cases() for token in case["prompt_ids"]]
    start = 37 * chat % len(text)
    return (text[start:] + text * (length // len(text) + 1))[:length - KILL_AFTER]


def write(router, prompts, mode, count, on_token=lambda tokens: None):
    """Write all chats at once. Return their tokens, the time of each token, and the start."""
    router.wait_ready()
    router.deaths.clear()
    router.use_backup = MODES[mode]
    start = time.monotonic()
    chats = [router.submit(prompt, count) for prompt in prompts]
    number = {chat.request_id: n for n, chat in enumerate(chats)}
    tokens, times = [[] for _ in chats], [[] for _ in chats]
    for chat, token in router.interleave(chats):
        n = number[chat.request_id]
        times[n].append(time.monotonic())
        tokens[n].append(token)
        on_token(tokens)
    for n, chat in enumerate(chats):
        # The router numbers tokens and never skips one, so the count proves that none is lost or repeated.
        if chat.error is not None or len(tokens[n]) != count or tokens[n] != chat.tokens:
            raise SystemExit(f"Chat {n} of {len(chats)} in {mode} mode: {len(tokens[n])} of {count} tokens, {chat.error}")
    return tokens, times, start, [chat.request_id for chat in chats]


def speed_trial(router, prompts, mode, count):
    tokens, times, start, _ = write(router, prompts, mode, count)
    # Between the last chat's first token and the first chat's last one, everybody is being written.
    begin, end = max(row[0] for row in times), min(row[-1] for row in times)
    inside = sum(begin < at <= end for row in times for at in row)
    everything = max(row[-1] for row in times) - start
    return tokens, {"chats": len(prompts), "mode": mode, "tokens_per_s": inside / (end - begin) if end > begin else None,
                    "tokens_per_s_with_prompts": len(prompts) * count / everything,
                    "first_token_ms": [1000 * (row[0] - start) for row in times]}


def crash_trial(router, prompts, mode):
    killed_at = []

    def on_token(tokens):
        if not killed_at and min(map(len, tokens)) >= KILL_AFTER:
            os.kill(router.active_pid, signal.SIGKILL)
            killed_at.append(time.monotonic())

    tokens, times, _, names = write(router, prompts, mode, CRASH_TOKENS, on_token)
    router.wait_ready()
    death, = router.deaths  # Exactly one worker may have died.
    recoveries = {recovery.request_id: recovery for recovery in death.recoveries}
    if death.exitcode != -signal.SIGKILL or set(recoveries) != set(names):
        raise SystemExit(f"{len(recoveries)} of {len(names)} chats were interrupted: {death}")
    rows = []
    for n, name in enumerate(names):
        one = recoveries[name]
        length = len(prompts[n]) + one.logged
        if one.logged < KILL_AFTER or one.reread != (length if mode == "reread" else 1):
            raise SystemExit(f"Chat {n} processed {one.reread} of {length} positions again in {mode} mode: {one}")
        after = times[n][one.logged - 1:]  # From the last token before the crash on.
        rows.append({"chat": n, "length": length, "pause_ms": 1000 * one.pause,
                     "longest_gap_ms": 1000 * max(one.pause, *(b - a for a, b in zip(after, after[1:]))),
                     "logged": one.logged, "times_ms": [round(1000 * (at - killed_at[0]), 1) for at in times[n]],
                     "detect_ms": 1000 * (death.detected_at - one.last_token_at),
                     "recover_ms": 1000 * (one.started_at - death.detected_at),
                     "first_ms": 1000 * (one.resumed_at - one.started_at)})
    return tokens, {"chats": len(prompts), "mode": mode, "slot": death.slot,
                    "kill_to_detect_ms": 1000 * (death.detected_at - killed_at[0]), "recoveries": rows}


def memory_trial(router, prompts, mode, count, idle_mb):
    """Read what a group of chats takes while all of them are being written."""
    longest = max(map(len, prompts)) + count - 1
    row = {"chats": len(prompts), "mode": mode, "gpu_idle_mb": idle_mb,  # The pool has a row per chat, as long as the longest.
           "pool_mb_needed": router.workers[0].spec["record_bytes"] * len(prompts) * longest / 1e6}

    def on_token(tokens):
        if "backup_mb" not in row and min(map(len, tokens)) >= 1:
            row["backup_mb"] = backup_bytes(router) / 1e6
            row["gpu_mb"] = gpu_memory() if idle_mb is not None else None

    write(router, prompts, mode, count, on_token)
    return row


def backup_bytes(router):
    """Shared memory of the segments that this router's owner process has mapped, as reserved on /dev/shm."""
    if router.backup_pid is None:
        return 0
    maps = Path(f"/proc/{router.backup_pid}/maps").read_text().splitlines()
    names = {line.split("/dev/shm/")[1].split()[0] for line in maps if "/dev/shm/secondwind-" in line}
    return sum(Path("/dev/shm", name).stat().st_blocks * 512 for name in names)


class Comparer:
    """Notes every reply that differs from its reference, and why that is harmless, or that it is not."""

    def __init__(self, load, prompts, near_tie):
        self.load, self.prompts, self.near_tie, self.model = load, prompts, near_tie, None
        self.compared, self.changes = {}, []

    def compare(self, kind, chats, mode, replies, references):
        for n, (tokens, wanted) in enumerate(zip(replies, references)):
            key = f"{kind} {chats} {mode}"
            self.compared[key] = self.compared.get(key, 0) + 1
            count = CRASH_TOKENS  # The same for every kind, or their rates could not be compared.
            at = next((i for i in range(count) if tokens[i] != wanted[i]), None)
            if at is not None:
                self.changes.append({"kind": kind, "chats": chats, "mode": mode, "chat": n, "at": at, "tokens": tokens[:count],
                                     "wanted": wanted[:count]})

    def explain(self):
        """Loads the model in this process, so only at the end, when no worker needs the memory."""
        for change in self.changes:
            if self.model is None:
                self.model = self.load()
            prompt, at = self.prompts[change["chat"]], change["at"]
            steps = {name: replay(self.model, prompt, change.pop(name)) for name in ("tokens", "wanted")}
            change["top2_gap"] = steps["wanted"][at][1]
            change["furthest_below_best"] = max(below for reply in steps.values() for below, _ in reply)
            change["wrong"] = change["furthest_below_best"] > self.near_tie
        return [change for change in self.changes if change["wrong"]]


def summarize(result):
    lines = ["chats mode    crashes  pause ms: median  longest silence (median)  worst "
             "  detect recover   first"
             "  tokens/s  backup MB   GPU MB"]
    for chats in sorted({row["chats"] for row in result["crashes"]}):
        for mode in MODES:
            crashes = [row for row in result["crashes"] if (row["chats"], row["mode"]) == (chats, mode)]
            if not crashes:
                continue
            every = [one for row in crashes for one in row["recoveries"]]
            worst = [max(one["longest_gap_ms"] for one in row["recoveries"]) for row in crashes]
            stage = [statistics.median(one[key] for one in every) for key in ("pause_ms", "detect_ms", "recover_ms", "first_ms")]
            speeds = [row["tokens_per_s"] for row in result["speeds"] if (row["chats"], row["mode"]) == (chats, mode)
                      and row["tokens_per_s"]]
            memory = next((row for row in result["memory"] if (row["chats"], row["mode"]) == (chats, mode)), {})
            lines.append(f"{chats:5} {mode} {len(crashes):8}{stage[0]:18.1f}{statistics.median(worst):21.1f}{max(worst):12.1f}"
                         f"{stage[1]:9.1f}{stage[2]:8.1f}{stage[3]:8.1f}{statistics.median(speeds) if speeds else 0:10.1f}"
                         f"{memory.get('backup_mb') or 0:11.1f}{memory.get('gpu_mb') or 0:9}")
    lines.append(f"compared: {result['compared']}")
    for change in result["changes"]:
        lines.append(f"changed: {change}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_arguments(parser)
    parser.add_argument("--second-device", help="device of the second worker, for example cuda:1 (default: the same)")
    parser.add_argument("--chats", type=int, nargs="+", default=[1, 4, 8, 16])
    parser.add_argument("--lengths", type=int, nargs="+", default=[1000])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--speed-repeats", type=int, default=5)
    parser.add_argument("--speed-tokens", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--minutes", type=float, default=25, help="start no new trial after this time")
    parser.add_argument("--near-tie", type=float, help="default: 0.01 in float32, 0.5 in bfloat16")
    parser.add_argument("--tiny", action="store_true", help="a tiny random model, to try the script")
    args = parser.parse_args()
    if min(args.lengths) <= KILL_AFTER or min(args.chats) < 1 or args.repeats < 1 or args.speed_repeats < 1:
        parser.error(f"need lengths above {KILL_AFTER}, and at least one chat and repeat")
    if args.speed_tokens < CRASH_TOKENS:
        parser.error(f"need {CRASH_TOKENS} or more speed tokens, because crashed replies are compared with these")
    configure_cpu()
    near_tie = args.near_tie if args.near_tie is not None else {"float32": 0.01, "bfloat16": 0.5}[args.dtype]
    started = time.monotonic()
    kinds = [(chats, mode) for chats in sorted(set(args.chats)) for mode in MODES]
    speeds, crashes, memory = [], [], []
    result = {**describe(args), "devices": [args.device, args.second_device or args.device], "kill_after": KILL_AFTER,
              "lengths": args.lengths, "repeats": args.repeats, "speed_tokens": args.speed_tokens, "seed": args.seed,
              "near_tie": near_tie, "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "speeds": speeds, "crashes": crashes, "memory": memory}
    if args.tiny:
        from tiny import make_varied_model
        loads = [make_varied_model] * 2
        result["model"] = "tiny"
    else:
        path = weights_dir(args)
        checksum(weight_files(path))  # Hash once here, so the workers only read the saved value.
        loads = [partial(load_model, path, device=device, dtype=getattr(torch, args.dtype)) for device in result["devices"]]
    lengths = [args.lengths[n % len(args.lengths)] for n in range(max(args.chats))]
    if args.tiny:
        prompts = [[token % 256 for token in make_prompt(length, n)] for n, length in enumerate(lengths)]
    else:
        text = long_text(path / "tokenizer.json" if (path / "tokenizer.json").exists() else model_dir() / "tokenizer.json")
        prompts = [cut(text, length - KILL_AFTER, args.seed, n) for n, length in enumerate(lengths)]
    comparer = Comparer(loads[0], prompts, near_tie)
    rng = random.Random(args.seed)
    trials = [("crash", *kind) for kind in kinds * args.repeats] + [("speed", *kind) for kind in kinds * args.speed_repeats]
    rng.shuffle(trials)
    guess = 10 * len(kinds) * args.repeats + 5 * len(kinds) * args.speed_repeats + 60
    print(f"{len(trials)} trials. A first guess is {guess / 60:.0f} minutes: about 10 s per crash, most of it loading "
          f"the next worker. No new trial after {args.minutes:g} minutes.", flush=True)

    with Router(loads) as router:
        router.wait_ready()
        idle = gpu_memory() if args.device != "cpu" else None
        # First every chat alone and every kind of group once, without a crash. These are the references.
        alone = [write(router, [prompt], "reread", args.speed_tokens)[0][0] for prompt in prompts]
        together = {}
        for chats, mode in kinds:
            together[chats, mode] = write(router, prompts[:chats], mode, args.speed_tokens)[0]
            comparer.compare("batching", chats, mode, together[chats, mode], alone)
            memory.append(memory_trial(router, prompts[:chats], mode, args.speed_tokens, idle))
        begin = time.monotonic()
        for number, (what, chats, mode) in enumerate(trials, 1):
            if time.monotonic() - started > 60 * args.minutes:
                result["trials_left"] = len(trials) - number + 1
                break
            if what == "speed":
                replies, row = speed_trial(router, prompts[:chats], mode, args.speed_tokens)
                speeds.append(row)
                comparer.compare("repeat", chats, mode, replies, together[chats, mode])
            else:
                replies, row = crash_trial(router, prompts[:chats], mode)
                crashes.append(row)
                comparer.compare("recovery", chats, mode, replies, together[chats, mode])
            row["trial"] = number
            left = (time.monotonic() - begin) / number * (len(trials) - number)
            worst = f", worst pause {max(one['pause_ms'] for one in row['recoveries']):.0f} ms" if what == "crash" else ""
            print(f"{number}/{len(trials)} {what} {chats} {mode}{worst}, about {left / 60:.1f} minutes left", flush=True)
            result.update(seconds=round(time.monotonic() - started, 1), compared=comparer.compared, changes=comparer.changes)
            save(result, args.output)
    wrong = comparer.explain()
    result.update(seconds=round(time.monotonic() - started, 1), compared=comparer.compared, changes=comparer.changes,
                  wrong=len(wrong), complete=True)
    save(result, args.output)
    print(f"\n{result['model']} {result['dtype']}, {result['device']}, torch {result['torch']}, {result['seconds']:.0f} s")
    print(summarize(result))
    raise SystemExit(bool(wrong))


if __name__ == "__main__":
    main()
