"""Workers that are alive but stuck: they must be noticed, killed and replaced, and slow ones left alone."""
import os
import random
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from faulty_worker import fault, faulty_serve
from resume_check import run
from secondwind import heartbeat
from secondwind.router import Router
from test_crash import LIMIT, PROMPT, assert_killed
from tiny import make_varied_model

FROZEN_AFTER = 1.5


@pytest.fixture(scope="module")
def model():
    return make_varied_model()


@pytest.fixture(scope="module")
def expected(model):
    return run(model, PROMPT, LIMIT)[0]


@pytest.fixture(scope="module", params=[False, True], ids=["reread", "backup"])
def shared_router(request):
    with Router(make_varied_model, target=faulty_serve, backup=request.param, frozen_after=FROZEN_AFTER) as router:
        yield router


@pytest.fixture
def router(shared_router):
    shared_router.wait_ready()
    shared_router.deaths.clear()
    shared_router.dropped = 0
    return shared_router


@pytest.mark.parametrize("kill, logged", [((1, "freeze", 12), 12), ((1, "freeze", 0), 0), ((1, "freeze_read", 0), 0)],
                         ids=["mid_reply", "before_first_token", "mid_prefill"])
def test_reply_survives_a_worker_that_freezes(router, expected, kill, logged):
    start = time.monotonic()
    assert list(router.stream(PROMPT, LIMIT, request_id=fault(kill))) == expected
    assert FROZEN_AFTER < time.monotonic() - start < FROZEN_AFTER + 5
    assert_killed(router, 1)
    assert router.deaths[0].logged == logged and "no sign of life" in router.deaths[0].stuck


def test_second_worker_freezes_while_recovering(router, expected):
    name = fault((1, "freeze", 9), (2, "freeze_read", 0))
    assert list(router.stream(PROMPT, LIMIT, request_id=name)) == expected
    assert_killed(router, 2)
    assert all(death.stuck for death in router.deaths)


def test_idle_worker_that_froze_is_replaced(router, expected):
    for worker in router.workers:
        os.kill(worker.pid, signal.SIGSTOP)
    assert list(router.stream(PROMPT, LIMIT)) == expected
    assert_killed(router, 2)


def test_long_chat_sent_to_a_frozen_worker_does_not_block_the_router(router):
    """Such a request is larger than a default pipe, so sending it could wait forever."""
    for worker in router.workers:
        os.kill(worker.pid, signal.SIGSTOP)
    with pytest.raises(Exception, match="context length"):  # The replacement's answer: this model is small.
        list(router.stream([100_000] * 131_072, 1))
    assert_killed(router, 2)


def test_late_messages_after_a_replacement_are_dropped(router, expected):
    name = fault((1, "freeze", 9), (2, "stale", 15))
    assert list(router.stream(PROMPT, LIMIT, request_id=name)) == expected
    assert router.dropped == 3
    assert_killed(router, 1)


def test_worker_that_wakes_up_again_is_not_killed(router, expected):
    tokens = []
    for token in router.stream(PROMPT, LIMIT):
        tokens.append(token)
        if len(tokens) == 5:
            os.kill(router.active_pid, signal.SIGSTOP)
            time.sleep(FROZEN_AFTER / 3)
            os.kill(router.active_pid, signal.SIGCONT)
    assert tokens == expected
    assert_killed(router, 0)


def test_slow_but_healthy_worker_is_left_alone(router, expected):
    """A first forward pass that takes twice the time after which a frozen worker is killed."""
    start = time.monotonic()
    assert list(router.stream(PROMPT, LIMIT, request_id=fault((1, "slow", 20 * FROZEN_AFTER)))) == expected
    assert time.monotonic() - start > 2 * FROZEN_AFTER
    assert_killed(router, 0)


def test_slow_reader_does_not_get_healthy_workers_killed(router, expected):
    stream = router.stream(PROMPT, LIMIT)
    tokens = [next(stream)]
    time.sleep(1.5 * FROZEN_AFTER)
    assert tokens + list(stream) == expected
    assert_killed(router, 0)


def test_program_that_was_paused_as_a_whole_does_not_kill_its_workers(router, expected):
    """Like Ctrl+Z and fg: router and workers stop, and all heartbeats are old when they go on."""
    stream = router.stream(PROMPT, LIMIT)
    tokens = [next(stream)]
    for worker in router.workers:
        os.kill(worker.pid, signal.SIGSTOP)
    time.sleep(1.5 * FROZEN_AFTER)
    for worker in router.workers:
        os.kill(worker.pid, signal.SIGCONT)
    assert tokens + list(stream) == expected
    assert_killed(router, 0)


def test_hanging_main_thread_is_noticed_although_the_process_runs(router, expected, monkeypatch):
    monkeypatch.setattr(heartbeat, "STALLED_AFTER", 2.0)
    assert list(router.stream(PROMPT, LIMIT, request_id=fault((1, "hang", 7)))) == expected
    assert_killed(router, 1)
    assert "no progress" in router.deaths[0].stuck


def test_when_a_worker_counts_as_stuck():
    def reason(alive=100.0, progress=100.0, ready=True, idle=False, busy_since=0.0, now=100.0, trusted_since=0.0):
        worker = SimpleNamespace(heartbeat=[alive, progress], ready=ready, idle=idle, busy_since=busy_since, started_at=0.0)
        return heartbeat.why_stuck(worker, now, trusted_since, frozen_after=3.0)

    assert reason() is None
    assert "no sign of life" in reason(alive=96.9)
    assert reason(alive=0.0, trusted_since=98.0) is None  # The router was not looking.
    assert reason(progress=41.0) is None                  # Slow, within the limit.
    assert "no progress" in reason(progress=39.0)
    assert reason(progress=0.0, idle=True) is None        # Nothing to do.
    assert reason(progress=0.0, busy_since=99.0) is None  # Only just asked.
    assert reason(alive=0.0, ready=False) is None         # Still loading.
    assert "start" in reason(ready=False, now=121.0)


@pytest.mark.parametrize("backup", [False, True], ids=["reread", "backup"])
@pytest.mark.parametrize("part", range(2))
def test_random_freezes(model, part, backup):
    """25 freezes per part, 50 in all for each mode."""
    rng = random.Random(5005 + part)
    with Router(make_varied_model, target=faulty_serve, backup=backup, frozen_after=FROZEN_AFTER) as router:
        for _ in range(25):
            prompt = [rng.randrange(256) for _ in range(rng.randrange(1, 40))]
            limit = rng.randrange(2, 60)
            point, index = rng.choice(["freeze", "freeze_read", "outside"]), rng.randrange(limit - 1)
            delay = rng.random() * 0.003
            name = fault((1, point, index)) if point != "outside" else None
            tokens, victim = [], None
            for token in router.stream(prompt, limit, request_id=name):
                tokens.append(token)
                if point == "outside" and len(tokens) == index + 1:
                    time.sleep(delay)
                    victim = next(worker for worker in router.workers if worker.pid == router.active_pid)
                    os.kill(victim.pid, signal.SIGSTOP)
            assert tokens == run(model, prompt, limit)[0], f"{point} at {index}, prompt {prompt}"
            while victim in router.workers:  # It had already sent everything, but it must go all the same.
                worker, message = router._next_event()
                if message is None:
                    router._bury(worker)
        assert_killed(router, 25)
        assert all(death.stuck for death in router.deaths)


ORPHAN = """
import os, signal, sys
sys.path[:0] = ["tests"]
from faulty_worker import fault, faulty_serve
from secondwind.router import Router
from tiny import make_varied_model

if __name__ == "__main__":
    router = Router(make_varied_model, target=faulty_serve)
    router.wait_ready()
    for token in router.stream([3, 1, 4], 30, request_id=fault((1, "hang", 3))):
        if len(router.deaths) == 0 and router.active_pid:
            print(router.active_pid, flush=True)
"""


def test_hanging_worker_does_not_outlive_the_router(tmp_path):
    script = tmp_path / "orphan.py"
    script.write_text(ORPHAN)
    root = Path(__file__).resolve().parents[1]
    program = subprocess.Popen([sys.executable, str(script)], cwd=root, stdout=subprocess.PIPE, text=True,
                               env={**os.environ, "PYTHONPATH": str(root)})
    worker = [int(program.stdout.readline()) for _ in range(3)][-1]  # Token 3 is the one it hangs on.
    time.sleep(0.5)
    program.kill()
    program.wait()
    deadline = time.monotonic() + 10
    while Path(f"/proc/{worker}").exists() and time.monotonic() < deadline:
        time.sleep(0.1)
    assert not Path(f"/proc/{worker}").exists()


def test_freeze_limit_too_short_to_measure_is_rejected():
    with pytest.raises(ValueError, match="frozen_after"):
        Router(make_varied_model, frozen_after=0.2)
