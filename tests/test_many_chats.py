"""Kill or freeze a worker that writes many chats at once. Every chat must end as if nothing had happened.

Each test runs without a KV backup (reread) and with one (backup). One chat carries the kill plan, and
the worker's own death log proves what it was doing when it died.
"""
import json
import os
import random
import signal
import time
from functools import lru_cache
from multiprocessing import active_children
from pathlib import Path

import pytest

from faulty_worker import fault, faulty_serve
from random_kills import Plan, random_kills_many, write_all
from resume_check import run, top2_gap
from secondwind.protocol import MAX_CHATS
from secondwind.router import MAX_ATTEMPTS, Router
from tiny import make_varied_model

FROZEN_AFTER = 1.5
COUNTS = [1, 4, 8, 16]


@lru_cache(1)
def model():
    return make_varied_model()


@lru_cache(None)
def reference(prompt, limit):
    return run(model(), list(prompt), limit)


def expected(prompt, limit):
    return reference(tuple(prompt), limit)[0]


def assert_same(prompt, limit, tokens, where=""):
    """No tolerance. If batching flips a near-tie, the message says how near it was."""
    wanted, logits = reference(tuple(prompt), limit)
    if tokens != wanted:
        at = next((n for n, pair in enumerate(zip(tokens, wanted)) if pair[0] != pair[1]), None)
        gap = "" if at is None else f", top-2 gap there {top2_gap(logits[at]):.6g}"
        raise AssertionError(f"{where}: {len(tokens)} tokens instead of {len(wanted)}, first difference at {at}{gap}, "
                             f"prompt {prompt}")


def make_plans(count, *kills, carrier=None, limit=30):
    """Chats of different prompts and lengths. The carrier, by default the middle one, has the kills."""
    carrier = count // 2 if carrier is None else carrier
    return [Plan([(7 * n + 3 * k) % 256 for k in range(1 + (5 * n) % 38)], limit if n == carrier else 12 + (11 * n) % 45,
                 fault(*kills) if n == carrier else fault()) for n in range(count)]


def check(plans, seen):
    assert set(seen) == {plan.name for plan in plans}
    for number, plan in enumerate(plans):
        assert_same(plan.prompt, plan.limit, seen[plan.name], f"chat {number} of {len(plans)}")


@pytest.fixture(scope="module", params=[False, True], ids=["reread", "backup"])
def shared_router(request, tmp_path_factory):
    log = tmp_path_factory.mktemp("deaths") / "log"
    os.environ["SECONDWIND_DEATH_LOG"] = str(log)  # Workers inherit it when they start.
    try:
        with Router(make_varied_model, target=faulty_serve, backup=request.param, frozen_after=FROZEN_AFTER) as router:
            router.death_log = log
            yield router
    finally:
        del os.environ["SECONDWIND_DEATH_LOG"]


@pytest.fixture
def router(shared_router):
    shared_router.wait_ready()
    shared_router.deaths.clear()
    shared_router.dropped = 0
    shared_router.death_log.write_text("")
    return shared_router


# For tests that make no sense without a backup.
WITH_BACKUP = pytest.mark.parametrize("shared_router", [True], ids=["backup"], indirect=True, scope="module")


def segments(pid):
    """Backup segments that a process has mapped right now."""
    return {line.split("/dev/shm/")[1].split()[0] for line in Path(f"/proc/{pid}/maps").read_text().splitlines()
            if "/dev/shm/secondwind-" in line}


def assert_clean(router, deaths):
    """The right number of SIGKILLs, both workers back, nothing left over in shared memory."""
    router.wait_ready()
    assert [death.exitcode for death in router.deaths] == [-signal.SIGKILL] * deaths
    assert len({worker.pid for worker in router.workers}) == 2
    if router.backup_pid is not None:
        # The owner answers first and removes a segment right after that.
        deadline = time.monotonic() + 5
        while segments(router.backup_pid) and time.monotonic() < deadline:
            time.sleep(0.01)
        assert segments(router.backup_pid) == set()


def last_moments(router):
    return [json.loads(line) for line in router.death_log.read_text().splitlines()]


def recovery(router, plan, death=0):
    return next(recovery for recovery in router.deaths[death].recoveries if recovery.request_id == plan.name)


# (point, index of the token) -> tokens of that chat the user had when the worker died
KILLS = [("start", 0, 0), ("reread", 0, 0), ("unsent", 0, 0), ("sent", 12, 13), ("half_header", 12, 12),
         ("half_body", 12, 12), ("unsent", 12, 12), ("no_done", 0, 30)]
BACKUP_KILLS = [("mid_copy", 0, 0), ("mid_copy", 12, 12), ("unpublished", 0, 0), ("unpublished", 12, 12),
                ("saved", 0, 0), ("saved", 12, 12), ("ahead", 12, 12)]


def survive(router, count, point, index, logged):
    plans = make_plans(count, (1, point, index))
    carrier = plans[count // 2]
    check(plans, write_all(router, plans))
    moment, = last_moments(router)
    assert (moment["point"], moment["chat"]) == (point, carrier.name)
    death, = router.deaths
    if point != "no_done":  # With every token there, that chat has nothing to recover.
        assert recovery(router, carrier).logged == logged
    assert_clean(router, 1)
    return moment, death


@pytest.mark.parametrize("count", COUNTS)
@pytest.mark.parametrize("point, index, logged", KILLS, ids=lambda value: str(value))
def test_every_chat_survives_a_kill_at(router, count, point, index, logged):
    survive(router, count, point, index, logged)


@WITH_BACKUP
@pytest.mark.parametrize("count", COUNTS)
@pytest.mark.parametrize("point, index, logged", BACKUP_KILLS, ids=lambda value: str(value))
def test_every_chat_survives_a_kill_while_saving_at(router, count, point, index, logged):
    _, death = survive(router, count, point, index, logged)
    for one in death.recoveries:
        # Whatever was half done, everything the user had seen of every chat could be restored.
        if one.logged:
            assert one.reread == 1, one


@pytest.mark.parametrize("point", ["sent", "unsent"])
def test_kill_between_two_chats_tokens_of_one_pass(router, point):
    moment, death = survive(router, 16, point, 12, 13 if point == "sent" else 12)
    assert len(moment["pass"]) > len(moment["sent"]) > 0  # Some had their token of this pass, some had not.
    assert moment["pass"][:len(moment["sent"])] == moment["sent"]


@WITH_BACKUP
@pytest.mark.parametrize("point", ["mid_copy", "unpublished", "saved"])
def test_kill_between_two_chats_saves_of_one_pass(router, point):
    moment, death = survive(router, 16, point, 12, 12)
    assert len(moment["pass"]) > len(moment["saved"]) > 0 and moment["sent"] == []


def test_kill_from_outside(router):
    plans = make_plans(16)

    def on_token(count):
        if count == 150:
            os.kill(router.active_pid, signal.SIGKILL)
    check(plans, write_all(router, plans, on_token))
    assert_clean(router, 1)


@pytest.mark.parametrize("count", [4, 16])
def test_chats_that_finish_in_the_pass_in_which_the_worker_dies(router, count):
    """Same length for all, so all want to finish in one pass: some have all their tokens, some miss the last one."""
    prompts = [[n + 1, 5, 9] for n in range(count)]
    middle = count // 2
    for point, index in (("no_done", 0), ("unsent", 19), ("sent", 19)):
        router.wait_ready()
        router.deaths.clear()
        plans = [Plan(prompt, 20, fault((1, point, index)) if n == middle else fault()) for n, prompt in enumerate(prompts)]
        check(plans, write_all(router, plans))
        moment = last_moments(router)[-1]
        assert moment["point"] == point
        assert_clean(router, 1)


def test_new_chats_during_a_recovery(router):
    """Some arrive before the router knows that the worker is dead, some as soon as the first chat goes on."""
    plans, before, during = make_plans(8, limit=40), make_plans(4), make_plans(4)
    chats = [router.submit(plan.prompt, plan.limit, request_id=plan.name) for plan in plans]
    seen, killed, resumed = {plan.name: [] for plan in (*plans, *before, *during)}, False, False
    while True:
        for chat, token in router.interleave(chats):
            seen[chat.request_id].append(token)
            if not killed and sum(map(len, seen.values())) >= 60:
                os.kill(router.active_pid, signal.SIGKILL)
                killed, new = True, before
                break
            if killed and not resumed and router.deaths:
                resumed, new = True, during
                break
        else:
            break
        chats += [router.submit(plan.prompt, plan.limit, request_id=plan.name) for plan in new]
    assert killed and resumed
    check([*plans, *before, *during], seen)
    assert_clean(router, 1)


def test_more_chats_than_one_worker_takes(router):
    plans = make_plans(MAX_CHATS + 9, (1, "sent", 9))
    check(plans, write_all(router, plans))
    assert_clean(router, 1)


@pytest.mark.parametrize("point", ["reread", "unsent", "sent"])
def test_second_kill_during_the_recovery(router, point):
    """The second kill comes from another chat than the first. Both are on both workers."""
    plans = make_plans(16, (1, "sent", 9))
    # On the second worker this chat has at least one new token to write, whenever the first one died.
    plans[5] = plans[5]._replace(limit=50, name=fault((2, "reread", 0) if point == "reread" else (2, point, 20)))
    check(plans, write_all(router, plans))
    assert [moment["point"] for moment in last_moments(router)] == ["sent", point]
    assert_clean(router, 2)


def test_a_chat_that_kills_every_worker_fails_alone(router):
    plans = make_plans(8, (0, "reread", 0))
    chats = [router.submit(plan.prompt, plan.limit, request_id=plan.name) for plan in plans]
    seen = {plan.name: [] for plan in plans}
    for chat, token in router.interleave(chats):
        seen[chat.request_id].append(token)
    bad = plans[4]
    assert chats[4].error is not None and seen.pop(bad.name) == []
    check([plan for plan in plans if plan is not bad], seen)
    assert_clean(router, MAX_ATTEMPTS)


@WITH_BACKUP
def test_a_dead_backup_process_and_a_dead_worker_together(router):
    plans = make_plans(8)

    def on_token(count):
        if count == 80:
            os.kill(router.backup_pid, signal.SIGKILL)
            os.kill(router.active_pid, signal.SIGKILL)
    check(plans, write_all(router, plans, on_token))
    assert_clean(router, 1)


@WITH_BACKUP
@pytest.mark.parametrize("fallback", [("behind", 5), ("no_memory_save", 5), ("no_memory_restore", 0)], ids=lambda value: value[0])
def test_one_chat_with_a_bad_backup_does_not_disturb_the_others(router, fallback):
    plans = make_plans(8, (0, *fallback), (1, "sent", 12))
    check(plans, write_all(router, plans))
    assert_clean(router, 1)


@pytest.mark.parametrize("point, index, logged", [("freeze", 12, 12), ("freeze_read", 0, 0)], ids=["mid_reply", "mid_prefill"])
def test_sixteen_chats_survive_a_frozen_worker(router, point, index, logged):
    _, death = survive(router, 16, point, index, logged)
    assert "no sign of life" in death.stuck


def test_sixteen_chats_survive_a_hanging_worker(router, monkeypatch):
    monkeypatch.setattr("secondwind.heartbeat.STALLED_AFTER", 2.0)
    plans = make_plans(16, (1, "hang", 7))
    check(plans, write_all(router, plans))
    assert "no progress" in router.deaths[0].stuck
    assert_clean(router, 1)


@pytest.mark.parametrize("backup", [False, True], ids=["reread", "backup"])
@pytest.mark.parametrize("part", range(4))
def test_random_kills_with_many_chats(part, backup):
    """25 kills per part, 100 in all for each mode, with 1 to 16 chats each. The parts can run side by side."""
    rng = random.Random(20261223 + part)

    def make_prompt(rng):
        return [rng.randrange(256) for _ in range(rng.randrange(1, 40))]

    with Router(make_varied_model, target=faulty_serve, backup=backup) as router:
        for replies in random_kills_many(router, rng, 25, make_prompt, 60, backup):
            for reply in replies:
                assert_same(reply.prompt, reply.limit, reply.tokens, reply.where)
        assert_clean(router, 25)


@pytest.mark.parametrize("backup", [False, True], ids=["reread", "backup"])
def test_closing_in_the_middle_leaves_nothing_behind(backup):
    before = {child.pid for child in active_children()}
    with Router(make_varied_model, target=faulty_serve, backup=backup) as router:
        router.wait_ready()
        chats = [router.submit(plan.prompt, plan.limit) for plan in make_plans(16)]
        for number, _ in enumerate(router.interleave(chats)):
            if number == 100:
                break
        used = segments(router.backup_pid) if backup else set()
        assert len(used) == (16 if backup else 0)
        pids = {child.pid for child in active_children()} - before
    deadline = time.monotonic() + 10
    while any(Path(f"/proc/{pid}").exists() for pid in pids) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not [pid for pid in pids if Path(f"/proc/{pid}").exists()]
    assert not [name for name in used if Path("/dev/shm", name).exists()]
