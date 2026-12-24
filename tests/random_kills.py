"""Random kills at random points, shared by the tiny-model tests and bench/gpu_kills.py."""
import os
import signal
import time
from typing import NamedTuple

from faulty_worker import fault

POINTS = ["start", "reread", "unsent", "half_header", "half_body", "sent", "no_done", "outside"]
BACKUP_POINTS = ["mid_copy", "unpublished"]
MANY_BACKUP_POINTS = [*BACKUP_POINTS, "saved"]


class Killed(NamedTuple):
    prompt: list
    limit: int
    tokens: list
    where: str


def random_kills(router, rng, count, make_prompt, max_new_tokens, backup):
    """Stream `count` replies and kill the active worker once in each."""
    points = POINTS + (BACKUP_POINTS if backup else [])
    for _ in range(count):
        prompt, limit = make_prompt(rng), rng.randrange(1, max_new_tokens)
        point, index = rng.choice(points), rng.randrange(limit)
        delay = rng.random() * 0.005
        name = fault((1, point, index)) if point != "outside" else None
        tokens, victim = [], None
        for token in router.stream(prompt, limit, request_id=name):
            tokens.append(token)
            if point == "outside" and len(tokens) == index + 1:
                time.sleep(delay)
                victim = next(worker for worker in router.workers if worker.pid == router.active_pid)
                os.kill(victim.pid, signal.SIGKILL)
        if victim is not None:
            victim.process.join()  # Do not let one kill overlap the next reply's kill.
        yield Killed(prompt, limit, tokens, f"{point} at {index}")


class Plan(NamedTuple):
    """One chat to write. Its name carries the kills it causes."""
    prompt: list
    limit: int
    name: str


def write_all(router, plans, on_token=lambda count: None, late=(), after=0):
    """Write all chats at once and return {name: tokens as the user got them}.

    `on_token` gets the number of tokens so far, over all chats. The `late` chats are submitted when
    that number reaches `after`, or once the others are done.
    """
    chats, seen, count = [], {}, 0
    for group in (plans, late):
        chats += [router.submit(plan.prompt, plan.limit, request_id=plan.name) for plan in group]
        for chat, token in router.interleave(chats):
            seen.setdefault(chat.request_id, []).append(token)
            count += 1
            on_token(count)
            if group is plans and late and count >= after:
                break
    for chat in chats:
        if chat.error is not None:
            raise AssertionError(f"{chat.request_id} failed: {chat.error}")
        if not chat.done or chat.tokens != seen.get(chat.request_id):
            raise AssertionError(f"{chat.request_id}: the log and the tokens that were shown differ")
    return seen


def random_kills_many(router, rng, count, make_prompt, max_new_tokens, backup, most=16, fewest=1):
    """`count` times, write a random number of chats at once and kill the active worker once.

    Yields a list with one Killed per chat each time. Some chats arrive only while others are being written.
    """
    points = POINTS + (MANY_BACKUP_POINTS if backup else [])
    for _ in range(count):
        chats = [(make_prompt(rng), rng.randrange(1, max_new_tokens)) for _ in range(rng.randint(fewest, most))]
        point, carrier = rng.choice(points), rng.randrange(len(chats))
        index = rng.randrange(chats[carrier][1])
        plans = [Plan(prompt, limit, fault((1, point, index)) if point != "outside" and number == carrier else fault())
                 for number, (prompt, limit) in enumerate(chats)]
        first = rng.randint(1, len(plans))
        kill_at, delay = rng.randint(1, sum(plan.limit for plan in plans)), rng.random() * 0.005
        victims = []

        def on_token(written):
            if point == "outside" and written == kill_at:
                time.sleep(delay)
                # After the very last token no worker is active any more. Then an idle one will do.
                victims.append(next((worker for worker in router.workers if worker.pid == router.active_pid),
                                    router.workers[0]))
                os.kill(victims[0].pid, signal.SIGKILL)

        seen = write_all(router, plans[:first], on_token, plans[first:], after=rng.randint(1, 40))
        for victim in victims:
            victim.process.join()
        where = f"{point} at {kill_at if point == 'outside' else index}, chat {carrier} of {len(plans)}, {first} at the start"
        yield [Killed(plan.prompt, plan.limit, seen[plan.name], f"{where}, this is chat {number}")
               for number, plan in enumerate(plans)]
