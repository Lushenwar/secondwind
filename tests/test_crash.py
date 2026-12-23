"""Kill real worker processes with SIGKILL and compare with the uninterrupted reply.

Every test here runs twice: without a KV backup (reread) and with one (backup).
"""
import multiprocessing
import os
import random
import signal
from functools import partial

import pytest

from faulty_worker import fault, faulty_serve
from random_kills import random_kills
from resume_check import run
from secondwind.router import MAX_ATTEMPTS, ReplyFailed, Router
from tiny import make_varied_model

PROMPT = [3, 1, 4, 1, 5, 9, 2, 6]
LIMIT = 30


@pytest.fixture(scope="module")
def model():
    return make_varied_model()


@pytest.fixture(scope="module")
def expected(model):
    return run(model, PROMPT, LIMIT)[0]


BACKUP = pytest.mark.parametrize("backup", [False, True], ids=["reread", "backup"])


@pytest.fixture(scope="module", params=[False, True], ids=["reread", "backup"])
def shared_router(request):
    with Router(make_varied_model, target=faulty_serve, backup=request.param) as router:
        yield router


@pytest.fixture
def router(shared_router):
    """Two idle workers and empty counters, reused because starting a process is slow."""
    shared_router.wait_ready()
    shared_router.deaths.clear()
    shared_router.dropped = 0
    return shared_router


def assert_killed(router, count):
    router.wait_ready()  # Also proves that every dead worker was replaced.
    assert [death.exitcode for death in router.deaths] == [-signal.SIGKILL] * count
    assert len({worker.pid for worker in router.workers}) == 2


@pytest.mark.parametrize("kill, logged", [
    ((1, "start", 0), 0),
    ((1, "unsent", 0), 0),
    ((1, "sent", 12), 13),
    ((1, "half_header", 12), 12),
    ((1, "half_body", 12), 12),
    ((1, "unsent", 12), 12),
    ((1, "no_done", 0), LIMIT),
], ids=lambda value: value[1] + str(value[2]) if isinstance(value, tuple) else "")
def test_reply_survives_a_kill_at(router, expected, kill, logged):
    before = {worker.pid for worker in router.workers}
    assert list(router.stream(PROMPT, LIMIT, request_id=fault(kill))) == expected
    assert router.deaths[0].pid in before
    assert router.deaths[0].logged == logged  # It died exactly where the test meant it to.
    assert_killed(router, 1)


def test_reply_survives_a_kill_from_outside(router, expected):
    tokens = []
    for token in router.stream(PROMPT, LIMIT):
        tokens.append(token)
        if len(tokens) == 10:
            os.kill(router.active_pid, signal.SIGKILL)
    assert tokens == expected
    assert_killed(router, 1)


def test_second_worker_killed_while_rereading(router, expected):
    tokens = list(router.stream(PROMPT, LIMIT, request_id=fault((1, "sent", 9), (2, "reread", 0))))
    assert tokens == expected
    assert [death.logged for death in router.deaths] == [10, 10]
    assert_killed(router, 2)


def test_clear_error_when_every_attempt_dies(router, expected):
    tokens = []
    with pytest.raises(ReplyFailed, match=f"Gave up after {MAX_ATTEMPTS} workers died"):
        for token in router.stream(PROMPT, LIMIT, request_id=fault((1, "sent", 4), (0, "unsent", 5))):
            tokens.append(token)
    assert tokens == expected[:5]  # What was shown before giving up is still right.
    assert_killed(router, MAX_ATTEMPTS)
    assert list(router.stream(PROMPT, LIMIT)) == expected


def test_messages_from_an_old_attempt_are_dropped(router, expected):
    name = fault((1, "sent", 9), (2, "stale", 15))
    assert list(router.stream(PROMPT, LIMIT, request_id=name)) == expected
    assert router.dropped == 3
    assert_killed(router, 1)


def test_stop_token_still_ends_a_resumed_reply(router, expected):
    stop = next(token for index, token in enumerate(expected) if index > 12 and token not in expected[:index])
    end = expected.index(stop) + 1
    assert list(router.stream(PROMPT, LIMIT, stop, fault((1, "sent", 5)))) == expected[:end]
    assert list(router.stream(PROMPT, LIMIT, stop, fault((1, "no_done", 0)))) == expected[:end]
    assert_killed(router, 2)


def test_idle_worker_killed_between_replies(router, expected):
    for worker in list(router.workers):
        os.kill(worker.pid, signal.SIGKILL)
    assert list(router.stream(PROMPT, LIMIT)) == expected
    assert_killed(router, 2)


def test_abandoned_reply_does_not_leak_into_the_next(router, model, expected):
    stream = router.stream([9, 9, 9], LIMIT)
    next(stream)
    with pytest.raises(RuntimeError, match="one chat"):
        next(router.stream(PROMPT, LIMIT))
    stream.close()
    assert list(router.stream(PROMPT, LIMIT)) == expected
    assert_killed(router, 0)


def test_bad_request_fails_clearly_without_killing_a_worker(router, expected):
    with pytest.raises(ReplyFailed, match="context length"):
        list(router.stream(PROMPT, 1000))
    assert list(router.stream(PROMPT, LIMIT)) == expected
    assert_killed(router, 0)


def broken_load():
    raise FileNotFoundError("no weights here")


@BACKUP
def test_workers_that_cannot_start_give_a_clear_error(backup):
    with Router(broken_load, backup=backup) as router, pytest.raises(ReplyFailed, match="died while starting"):
        list(router.stream(PROMPT, LIMIT))


@BACKUP
@pytest.mark.parametrize("part", range(4))
def test_random_kills(model, part, backup):
    """25 kills per part, 100 in all for each mode. The parts are independent, so they can run side by side."""
    rng = random.Random(20261222 + part)

    def make_prompt(rng):
        return [rng.randrange(256) for _ in range(rng.randrange(1, 40))]

    with Router(make_varied_model, target=faulty_serve, backup=backup) as router:
        for reply in random_kills(router, rng, 25, make_prompt, 60, backup):
            assert reply.tokens == run(model, reply.prompt, reply.limit)[0], f"{reply.where}, prompt {reply.prompt}"
        assert_killed(router, 25)


def logged_load(path, name):
    with open(path, "a", encoding="utf-8") as log:
        log.write(name)
    return make_varied_model()


@BACKUP
def test_each_slot_keeps_its_own_load_function(tmp_path, expected, backup):
    """This is what puts each worker, and its replacement, on its own GPU."""
    log = tmp_path / "loads"
    with Router([partial(logged_load, log, "a"), partial(logged_load, log, "b")], backup=backup) as router:
        router.wait_ready()
        assert sorted(log.read_text()) == ["a", "b"]
        for _ in range(3):
            tokens = []
            for token in router.stream(PROMPT, LIMIT):
                tokens.append(token)
                if len(tokens) == 5:
                    slot = next(worker.slot for worker in router.workers if worker.pid == router.active_pid)
                    os.kill(router.active_pid, signal.SIGKILL)
            assert tokens == expected
            router.wait_ready()
            assert log.read_text()[-1] == "ab"[slot]
            assert sorted(worker.slot for worker in router.workers) == [0, 1]


def test_wrong_number_of_load_functions_is_rejected():
    with pytest.raises(ValueError, match="load function"):
        Router([make_varied_model] * 3)


def test_backup_can_be_switched_off_for_one_reply(expected):
    with Router(make_varied_model, target=faulty_serve) as router:
        for use_backup in (False, True, False):
            router.wait_ready()
            router.deaths.clear()
            router.use_backup = use_backup
            assert list(router.stream(PROMPT, LIMIT, request_id=fault((1, "sent", 9)))) == expected
            death = router.deaths[0]
            assert (death.restored > 0) == use_backup
            assert death.last_token_at <= death.detected_at <= death.started_at <= death.resumed_at


def test_closed_router_starts_no_new_workers(expected):
    before = set(multiprocessing.active_children())  # A router shared by other tests may be running.
    router = Router(make_varied_model, target=faulty_serve)
    stream = router.stream(PROMPT, LIMIT)
    assert next(stream) == expected[0]
    router.close()
    for reply in (stream, router.stream(PROMPT, LIMIT)):
        with pytest.raises(ReplyFailed, match="closed"):
            list(reply)
    assert router.workers == [] and set(multiprocessing.active_children()) == before
