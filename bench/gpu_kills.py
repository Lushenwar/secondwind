"""SIGKILL real-model workers at random moments and compare with uninterrupted replies.

    python bench/gpu_kills.py --device cuda --kills 100 --mode backup --output results/kills.json
    python bench/gpu_kills.py --device cuda --kills 100 --mode backup --chats 16 --output results/kills16.json

Rereading computes the KV cache in one pass instead of token by token. Rounding then differs
slightly, which can swap two tokens that were almost tied. Such a reply is counted as
`changed`, with the gap between its two best logits. A lost or repeated token, or a change
where the gap is larger than --near-tie, fails the run.

With --chats N, each kill hits a worker that writes 1 to N chats, and the replies are checked against
one chat alone. Batching rounds differently too, so a changed bf16 reply need not come from the kill;
bench/many_chats.py tells the two apart.
"""
import argparse
import random
import signal
import time
from functools import partial

import torch

from common import add_common_arguments, describe, fixture_cases, replay, save, weights_dir
from faulty_worker import faulty_serve
from random_kills import random_kills, random_kills_many
from resume_check import run, top2_gap
from secondwind.cpu import configure_cpu
from secondwind.router import Router
from secondwind.weights import checksum, load_model, weight_files


def uninterrupted(model, reply, near_tie):
    """Return the reply of one chat alone and the gap between the two best tokens at each step.

    Generating it again takes longer than the crash itself. With many chats, one pass over the whole
    reply settles it wherever no two tokens were nearly tied: then every way of computing it agrees.
    """
    if len(reply.tokens) == reply.limit:
        steps = replay(model, reply.prompt, reply.tokens)
        if all(below == 0 and gap > near_tie for below, gap in steps):
            return reply.tokens, [gap for _, gap in steps]
    expected, logits = run(model, reply.prompt, reply.limit)
    return expected, [top2_gap(step) for step in logits]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_arguments(parser)
    parser.add_argument("--mode", choices=["reread", "backup"], required=True)
    parser.add_argument("--kills", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--near-tie", type=float, default=0.01)
    parser.add_argument("--chats", type=int, default=1, help="up to this many chats at the same time")
    args = parser.parse_args()
    configure_cpu()
    started, backup = time.monotonic(), args.mode == "backup"
    path = weights_dir(args)
    checksum(weight_files(path))
    load = partial(load_model, path, device=args.device, dtype=getattr(torch, args.dtype))
    model = load()
    texts = [case["prompt_ids"] for case in fixture_cases()]

    def make_prompt(rng):
        text = rng.choice(texts)
        start = rng.randrange(len(text))
        return text[start:start + rng.randrange(1, 600)]

    replies, wrong, smallest = [], 0, float("inf")
    result = {**describe(args), "mode": args.mode, "seed": args.seed, "near_tie": args.near_tie, "replies": replies}
    if args.chats > 1:
        result["chats"] = args.chats
    with Router(load, target=faulty_serve, backup=backup) as router:
        rng = random.Random(args.seed)
        if args.chats > 1:
            rounds = random_kills_many(router, rng, args.kills, make_prompt, 40, backup, args.chats)
        else:
            rounds = ([reply] for reply in random_kills(router, rng, args.kills, make_prompt, 40, backup))
        for number, reply in ((number, reply) for number, chats in enumerate(rounds, 1) for reply in chats):
            if args.chats > 1:
                expected, gaps = uninterrupted(model, reply, args.near_tie)
            else:
                expected, logits = run(model, reply.prompt, reply.limit)
                gaps = [top2_gap(step) for step in logits]
            row = {"prompt": len(reply.prompt), "limit": reply.limit, "where": reply.where, "changed_at": None}
            smallest = min(smallest, *gaps)
            if reply.tokens != expected:
                at = next((i for i, pair in enumerate(zip(reply.tokens, expected)) if pair[0] != pair[1]), None)
                row.update(changed_at=at, top2_gap=None if at is None else gaps[at])
                if at is None or len(reply.tokens) != len(expected) or row["top2_gap"] > args.near_tie:
                    wrong += 1
                    row["wrong"] = True
            replies.append(row)
            print(f"{number}/{args.kills}", row, flush=True)
            result["seconds"] = round(time.monotonic() - started, 1)
            save(result, args.output)
        router.wait_ready()
        exits = [death.exitcode for death in router.deaths]
    result.update(sigkills=exits.count(-signal.SIGKILL), other_exits=len(exits) - exits.count(-signal.SIGKILL),
                  changed=sum(row["changed_at"] is not None for row in replies), wrong=wrong,
                  smallest_gap=smallest, seconds=round(time.monotonic() - started, 1), complete=True)
    save(result, args.output)
    print({key: value for key, value in result.items() if key != "replies"})
    raise SystemExit(bool(wrong) or exits != [-signal.SIGKILL] * args.kills)


if __name__ == "__main__":
    main()
