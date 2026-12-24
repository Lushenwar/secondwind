"""The router moves chats as soon as a worker is dead, not only when the kernel has cleaned up after it."""
import os
import signal
import time

import torch

from faulty_worker import fault, faulty_serve
from resume_check import run
from secondwind import worker as worker_module
from secondwind.engine import Engine
from secondwind.router import Router
from tiny import make_varied_model

PROMPT, LIMIT = [3, 1, 4, 1, 5], 40


def heavy_model():
    """A model with 400 MB beside it, so that taking the process apart takes a while."""
    model = make_varied_model()
    model.ballast = bytearray(b"x") * (400 << 20)
    return model


PIPE_STAYS_OPEN = 30.0  # seconds from the worker's start, so far longer than loading the tiny model takes


def serve_with_a_pipe_that_outlives_us(*arguments):
    """A child keeps the worker's end of the pipe open, like a kernel that takes very long to clean up."""
    if os.fork() == 0:
        time.sleep(PIPE_STAYS_OPEN)
        os._exit(0)
    faulty_serve(*arguments)


def test_chats_go_on_before_the_pipe_of_the_dead_worker_closes():
    """Without the lock, nothing would tell the router of the death until the pipe closes."""
    with Router(make_varied_model, target=serve_with_a_pipe_that_outlives_us, backup=True) as router:
        router.wait_ready()
        names = [fault((1, "sent", 12)), fault(), fault()]
        chats = [router.submit([*PROMPT, n], LIMIT, request_id=name) for n, name in enumerate(names)]
        for _ in router.interleave(chats):
            pass
        for n, chat in enumerate(chats):
            assert chat.tokens == run(make_varied_model(), [*PROMPT, n], LIMIT)[0]
        router.wait_ready()
        death, = router.deaths
        assert death.exitcode == -signal.SIGKILL and router._dying == []
        assert len(death.recoveries) == 3 and all(one.pause < 2 for one in death.recoveries)


def test_closing_while_a_worker_is_dying_reaps_it():
    router = Router(heavy_model, target=faulty_serve, backup=False)
    router.wait_ready()
    chat = router.submit(PROMPT, LIMIT)
    victim = None
    for number, _ in enumerate(chat):
        if number == 5:
            victim = router._active
            os.kill(victim.pid, signal.SIGKILL)
        if router.deaths:
            break
    router.close()
    assert router.deaths[0].exitcode == -signal.SIGKILL and not victim.process.is_alive()


def serve_short_of_memory(*arguments):
    """Like a standby whose GPU is still full: the first tries to open a row and to run a pass fail."""
    fails, opened, forward = {"open": 5, "forward": 5}, Engine.open, Engine.forward

    def failing(name, original):
        def call(*arguments):
            if fails[name]:
                fails[name] -= 1
                raise torch.OutOfMemoryError("test")
            return original(*arguments)
        return call

    Engine.open, Engine.forward = failing("open", opened), failing("forward", forward)
    worker_module.warm_up = lambda *_: None  # It would use up the failures.
    worker_module.serve(*arguments)


def test_memory_that_is_freed_a_moment_later_costs_no_reply():
    with Router(make_varied_model, target=serve_short_of_memory) as router:
        chats = [router.submit([*PROMPT, n], LIMIT) for n in range(3)]
        for _ in router.interleave(chats):
            pass
        for n, chat in enumerate(chats):
            assert chat.error is None and chat.tokens == run(make_varied_model(), [*PROMPT, n], LIMIT)[0]
