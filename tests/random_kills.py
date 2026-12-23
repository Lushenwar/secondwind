"""Random kills at random points, shared by the tiny-model test and bench/gpu_kills.py."""
import os
import signal
import time
from typing import NamedTuple

from faulty_worker import fault

POINTS = ["start", "reread", "unsent", "half_header", "half_body", "sent", "no_done", "outside"]
BACKUP_POINTS = ["mid_copy", "unpublished"]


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
