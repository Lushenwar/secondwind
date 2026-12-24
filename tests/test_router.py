"""Many chats at once: queue, recovery order, and what happens to the others when one goes wrong."""
import os
import random
import signal
import time
from types import SimpleNamespace

import pytest

from faulty_worker import fault, faulty_serve
from resume_check import assert_same_reply, run
from secondwind import heartbeat
from secondwind.protocol import KV_POSITIONS, MAX_CHATS, Started, Token
from secondwind.router import MAX_ATTEMPTS, FairQueue, ReplyFailed, Router, fits, recovery_order
from tiny import make_exact_model, make_varied_model


# --- Pure logic -----------------------------------------------------------------------------

def waiting(user, name=None):
    return SimpleNamespace(user=user, name=name)


def drain(queue):
    names = []
    while queue:
        assert queue.head is queue.head
        names.append(queue.pop().name)
    return names


def test_queue_takes_turns_between_users_and_keeps_each_users_order():
    queue = FairQueue()
    for number in range(4):
        queue.add(waiting("a", f"a{number}"))
    queue.add(waiting("b", "b0"))
    queue.add(waiting(None, "n0"))
    queue.add(waiting("b", "b1"))
    assert drain(queue) == ["a0", "b0", "n0", "a1", "b1", "a2", "a3"]


def test_queue_forgets_a_chat_that_was_closed():
    queue = FairQueue()
    chats = [waiting("a", "a0"), waiting("a", "a1"), waiting("b", "b0")]
    for chat in chats:
        queue.add(chat)
    queue.discard(chats[0])
    queue.discard(chats[0])
    queue.discard(chats[2])
    assert drain(queue) == ["a1"]


def test_what_fits_on_one_worker():
    def sized(*capacities):
        return [SimpleNamespace(capacity=capacity) for capacity in capacities]

    assert fits([], *sized(10 ** 9), 16, 100)                   # Alone it is always tried.
    assert fits(sized(10, 25), *sized(10), 16, 75)
    assert not fits(sized(10, 25), *sized(10), 16, 74)          # Every row is as long as the longest.
    assert not fits(sized(10, 10), *sized(26), 16, 77)
    assert not fits(sized(1, 1), *sized(1), 2, 100)
    assert fits(sized(*[16384] * 15), *sized(16384), MAX_CHATS, KV_POSITIONS)


def test_recovery_goes_shortest_first_and_the_worst_suspect_last():
    def chat(name, strikes, prompt, logged):
        return SimpleNamespace(name=name, strikes=strikes, prompt_ids=[0] * prompt, tokens=[0] * logged)

    chats = [chat("poison", 3, 1, 0), chat("suspect", 2, 5, 0), chat("long", 1, 50, 9), chat("short", 1, 2, 30)]
    assert [chat.name for chat in sorted(chats, key=recovery_order)] == ["short", "long", "suspect", "poison"]


# --- Real processes -------------------------------------------------------------------------

@pytest.fixture(scope="module")
def model():
    return make_varied_model()


@pytest.fixture(scope="module", params=[False, True], ids=["reread", "backup"])
def shared_router(request):
    with Router(make_varied_model, target=faulty_serve, backup=request.param, frozen_after=1.5) as router:
        yield router


@pytest.fixture
def router(shared_router):
    shared_router.wait_ready()
    shared_router.deaths.clear()
    shared_router.dropped = 0
    return shared_router


@pytest.fixture
def sent(router, monkeypatch):
    """The chats in the order in which they are sent to workers, and how many each worker had then."""
    log = []

    def dispatch(chat, worker):
        original(chat, worker)
        log.append((chat, len(worker.chats)))

    original = router._dispatch
    monkeypatch.setattr(router, "_dispatch", dispatch)
    return log


def submit(router, plans=None, count=16, limit=lambda number: 20 + 3 * number, **options):
    """Chats of different lengths. `plans` gives some of them instructions for the faulty worker."""
    return [router.submit([number + 1, 7, number + 3] * (1 + number % 5), limit(number),
                          request_id=fault(*(plans or {}).get(number, ())), **options) for number in range(count)]


def read(router, chats):
    """Read all chats to the end and check that every token arrived exactly once."""
    replies = {chat.request_id: [] for chat in chats}
    for chat, token in router.interleave(chats):
        replies[chat.request_id].append(token)
    for chat in chats:
        assert chat.done and replies[chat.request_id] == chat.tokens
    return replies


def assert_exact(model, chats):
    for chat in chats:
        assert chat.error is None
        assert_same_reply(model, chat.prompt_ids, chat.tokens, chat.max_new_tokens, chat.request_id)


def assert_clean(router, deaths):
    router.wait_ready()
    assert [death.exitcode for death in router.deaths] == [-signal.SIGKILL] * deaths
    assert not router._chats and not router._recovering and not router._queue
    assert router.backup_name is None


def step_until(router, condition):
    deadline = time.monotonic() + 30
    while not condition():
        assert time.monotonic() < deadline
        router._step()


def test_sixteen_chats_survive_one_kill(router, model, sent):
    # Long replies, so that the first chat is not done before the last one reaches its kill.
    chats = submit(router, {15: [(1, "sent", 12)]}, limit=lambda number: 60 + 3 * number)
    read(router, chats)
    assert_exact(model, chats)
    death, = router.deaths
    assert len(death.recoveries) == 16 and death.was_active
    assert death.logged == death.recoveries[0].logged >= 12
    for recovery in death.recoveries:
        assert recovery.last_token_at <= death.detected_at <= recovery.sent_at <= recovery.started_at
        assert recovery.started_at <= recovery.resumed_at and recovery.pause > 0
        assert (recovery.restored > 0) == router.use_backup
        assert recovery.reread <= 2 or not router.use_backup
    resent = [len(chat.prompt_ids) + next(recovery.logged for recovery in death.recoveries
                                          if recovery.request_id == chat.request_id) for chat, _ in sent[16:]]
    assert len(resent) == 16 and resent == sorted(resent)  # Shortest first.
    print(f"noticed to sent: {1000 * (death.recoveries[0].sent_at - death.detected_at):.2f} ms")
    assert_clean(router, 1)


def test_the_replacement_starts_only_after_every_chat_goes_on(router, model):
    chats = submit(router, {3: [(1, "sent", 5), (2, "slow", 3)]})
    step_until(router, lambda: router.deaths)
    while any(recovery.resumed_at is None for recovery in router.deaths[0].recoveries):
        assert len(router.workers) == 1
        router._step()
    read(router, chats)
    assert len(router.workers) == 2
    assert_exact(model, chats)
    assert_clean(router, 1)


def test_kill_during_recovery(router, model):
    chats = submit(router, {4: [(1, "sent", 9), (2, "reread", 0)]})
    read(router, chats)
    assert_exact(model, chats)
    assert [len(death.recoveries) for death in router.deaths] == [16, 16]
    assert_clean(router, 2)


def test_active_worker_dies_again_and_again(router, model):
    chats = submit(router, {4: [(1, "sent", 4)], 9: [(2, "unsent", 9)], 15: [(3, "half_body", 20)]})
    read(router, chats)
    assert_exact(model, chats)
    assert_clean(router, 3)


def test_freeze_with_many_chats(router, model):
    chats = submit(router, {7: [(1, "freeze", 9)]})
    read(router, chats)
    assert_exact(model, chats)
    assert "no sign of life" in router.deaths[0].stuck
    assert_clean(router, 1)


def test_chats_that_had_every_token_just_end(router, model, sent):
    """Six chats of the same length: the worker dies when it reports the fourth as done."""
    chats = submit(router, {3: [(1, "no_done", 0)]}, count=6, limit=lambda number: 12)
    others = submit(router, count=3, limit=lambda number: 40)
    read(router, chats + others)
    assert_exact(model, chats + others)
    recoveries = {recovery.request_id: recovery for recovery in router.deaths[0].recoveries}
    complete = recoveries[chats[3].request_id]
    assert complete.logged == 12 and complete.sent_at is None and complete.pause is None
    assert chats[0].request_id not in recoveries
    assert chats[3] not in [chat for chat, _ in sent[9:]]
    assert_clean(router, 1)


def test_close_during_recovery(router, model):
    chats = submit(router, {2: [(1, "sent", 8)]})
    step_until(router, lambda: router.deaths)
    assert len(router._recovering) == 16
    chats[0].close()
    chats[9].close()
    rest = [chat for chat in chats if chat not in (chats[0], chats[9])]
    read(router, rest)
    assert_exact(model, rest)
    assert chats[0].done and list(chats[0]) == []
    assert_clean(router, 1)


def test_close_while_no_worker_is_left(router, model):
    chats = submit(router, count=4)
    step_until(router, lambda: all(chat.tokens for chat in chats))
    for worker in router.workers:
        os.kill(worker.pid, signal.SIGKILL)
    step_until(router, lambda: len(router.deaths) == 2)
    late = router.submit([5, 6], 10)
    chats[1].close()
    late.close()
    rest = [chats[0], chats[2], chats[3]]
    read(router, rest)
    assert_exact(model, rest)
    assert_clean(router, 2)


def test_closing_every_chat_during_recovery_ends_it(router, model):
    chats = submit(router, {2: [(1, "sent", 8)]}, count=5)
    step_until(router, lambda: router.deaths)
    for chat in chats:
        chat.close()
    new = submit(router, count=2)
    read(router, new)
    assert_exact(model, new)
    assert_clean(router, 1)


def test_new_chats_wait_until_all_have_recovered(router, model, sent):
    chats = submit(router, {2: [(1, "sent", 8)], 5: [(2, "slow", 3)]}, count=8)
    step_until(router, lambda: router.deaths)
    new = router.submit([5, 6], 10)
    order = []
    for chat, _ in router.interleave([*chats, new]):
        if chat is new and new not in order:
            assert all(recovery.resumed_at for recovery in router.deaths[0].recoveries)
        order.append(chat)
    assert [chat for chat, _ in sent][-1] is new
    assert len(sent) == 8 + 8 + 1
    assert_exact(model, [*chats, new])
    assert_clean(router, 1)


def test_worker_dies_while_the_standby_is_still_loading(router, model):
    chats = submit(router)
    step_until(router, lambda: all(chat.tokens for chat in chats))
    standby = next(worker for worker in router.workers if worker.pid != router.active_pid)
    os.kill(standby.pid, signal.SIGKILL)
    step_until(router, lambda: router.deaths and len(router.workers) == 2)
    assert not all(worker.ready for worker in router.workers)
    os.kill(router.active_pid, signal.SIGKILL)
    read(router, chats)
    assert_exact(model, chats)
    assert_clean(router, 2)


def test_a_standby_that_froze_while_loading_does_not_hold_up_a_recovery(router, model):
    chats = submit(router)
    step_until(router, lambda: all(chat.tokens for chat in chats))
    active = router._active
    standby = next(worker for worker in router.workers if worker is not active)
    os.kill(standby.pid, signal.SIGKILL)
    step_until(router, lambda: router.deaths and len(router.workers) == 2)
    loading = next(worker for worker in router.workers if worker is not active)
    os.kill(loading.pid, signal.SIGSTOP)
    os.kill(active.pid, signal.SIGKILL)
    read(router, chats)
    assert loading in router.workers and not loading.ready
    assert_exact(model, chats)
    os.kill(loading.pid, signal.SIGKILL)
    step_until(router, lambda: loading not in router.workers)
    assert_clean(router, 3)


def test_forty_chats_through_sixteen_places(router, model, sent):
    chats = submit(router, {11: [(1, "sent", 7)], 30: [(1, "sent", 3)]}, count=40, limit=lambda number: 8 + number)
    read(router, chats)
    assert_exact(model, chats)
    assert max(on_board for _, on_board in sent) == 16
    assert_clean(router, 2)


def test_one_user_with_many_chats_does_not_hold_up_another(router, model, sent):
    many = submit(router, count=30, user="busy")
    one = router.submit([1, 2, 3], 5, user="quiet")
    read(router, [*many, one])
    order = [chat for chat, _ in sent]
    assert order.index(one) == 17  # The next free place was already promised, the one after it is his.
    assert [chat for chat in order if chat is not one] == many
    assert_exact(model, [*many, one])
    assert_clean(router, 0)


def test_kv_limit_holds_chats_back_without_skipping_the_long_one(router, model, sent, monkeypatch):
    monkeypatch.setattr(router, "_kv_positions", 100)
    short = [router.submit([number], 20) for number in range(4)]
    long = router.submit([9], 60)
    after = router.submit([8], 20)
    impossible_together = router.submit([7], 110)
    chats = [*short, long, after, impossible_together]
    read(router, chats)
    assert [chat for chat, _ in sent] == chats
    assert [on_board for _, on_board in sent][:5] == [1, 2, 3, 4, 1]
    assert_exact(model, chats)
    assert_clean(router, 0)


@pytest.mark.parametrize("point", ["start", "unsent"])
def test_poison_chat_fails_alone(router, model, point):
    chats = submit(router, {6: [(0, point, 4)]})
    read(router, chats)
    poison = chats.pop(6)
    assert isinstance(poison.error, ReplyFailed) and f"Gave up after {MAX_ATTEMPTS}" in str(poison.error)
    with pytest.raises(ReplyFailed, match="Gave up"):
        next(poison)
    assert poison.tokens == (run(model, poison.prompt_ids, 4)[0] if point == "unsent" else [])
    assert_exact(model, chats)
    assert_clean(router, MAX_ATTEMPTS)


def test_a_chat_that_fails_does_not_disturb_a_recovery(router, model):
    chats = submit(router, {2: [(1, "sent", 8)]}, count=6)
    step_until(router, lambda: router.deaths)
    bad = router.submit([1], 1000)
    read(router, [*chats, bad])
    assert "context length" in str(bad.error)
    assert_exact(model, chats)
    assert_clean(router, 1)


def test_wrong_messages_cannot_damage_a_log(router, model):
    chats = submit(router, count=4, limit=lambda number: 60)
    step_until(router, lambda: all(chat.tokens for chat in chats))
    worker, gap = router._active, chats[1]
    router._handle(worker, Token("never seen", 1, 0, 5))
    router._handle(worker, Started("never seen", 1, 0, ""))
    router._handle(worker, Token(chats[0].request_id, 7, len(chats[0].tokens), 5))
    assert router.dropped == 2
    router._handle(worker, Token(gap.request_id, 1, len(gap.tokens) + 1, 5))
    assert "expected" in str(gap.error)
    read(router, chats)
    assert gap.tokens == run(model, gap.prompt_ids, 60)[0][:len(gap.tokens)]
    assert_exact(model, [chat for chat in chats if chat is not gap])
    assert_clean(router, 0)


def test_an_id_can_be_used_again_after_its_chat_was_closed(router, model):
    for number in range(5):
        chat = router.submit([number], 50, request_id="same")
        with pytest.raises(ValueError, match="already"):
            router.submit([1], 5, request_id="same")
        next(chat)
        chat.close()  # Its last tokens are still on their way when the next one starts.
    again = router.submit([40, 41], 50, request_id="same")
    assert list(again) == run(model, [40, 41], 50)[0]
    assert_clean(router, 0)


def test_reading_one_chat_moves_the_others(router, model):
    chats = submit(router)
    assert list(chats[15]) == run(model, chats[15].prompt_ids, chats[15].max_new_tokens)[0]
    assert all(chat.done for chat in chats)  # They were shorter.
    chats[3].close()
    del chats[3]
    read_later = [list(chat) for chat in chats[:-1]]
    assert read_later == [chat.tokens for chat in chats[:-1]]
    assert_exact(model, chats)
    assert_clean(router, 0)


def test_a_slow_reader_stops_nobody_and_gets_nobody_killed(router, model, monkeypatch):
    """Pauses long enough to matter, but too short to count as a gap in the router's attention."""
    monkeypatch.setattr(heartbeat, "STALLED_AFTER", 2.5)
    chats = submit(router, limit=lambda number: 100)
    slow = chats[0]
    for _ in range(12):
        next(slow)
        time.sleep(0.5)
    # All were logged while one was read. Without that, the full pipe would hold up the worker.
    assert min(len(chat.tokens) for chat in chats) > 12
    assert len(list(slow)) == 88
    read_others = [list(chat) for chat in chats[1:]]
    assert read_others == [chat.tokens for chat in chats[1:]]
    assert_exact(model, chats)
    assert_clean(router, 0)


def test_requests_too_large_for_the_pipe_do_not_block_the_router(router):
    """Four long requests are sent to a worker that has frozen. The pipe holds less than two."""
    for worker in router.workers:
        os.kill(worker.pid, signal.SIGSTOP)
    start = time.monotonic()
    chats = [router.submit([100_000] * 131_072, 1) for _ in range(4)]
    assert time.monotonic() - start < 1
    read(router, chats)
    assert all("context length" in str(chat.error) for chat in chats)
    assert_clean(router, 2)


@pytest.mark.parametrize("shared_router", [True], indirect=True, ids=["backup"])
def test_backup_process_dies_with_many_chats(router, model):
    chats = submit(router, limit=lambda number: 60)
    step_until(router, lambda: all(len(chat.tokens) > 5 for chat in chats))
    old = router.backup_pid
    os.kill(old, signal.SIGKILL)
    router._backup._process.join()
    os.kill(router.active_pid, signal.SIGKILL)
    step_until(router, lambda: router.deaths and router.deaths[0].recoveries[0].sent_at)
    assert router.backup_pid != old and all(chat.backup for chat in chats if not chat.done)
    os.kill(router.active_pid, signal.SIGKILL)
    read(router, chats)
    assert_exact(model, chats)
    assert_clean(router, 2)


def random_events(router, seed):
    """Kills, freezes, closed and new chats at random moments. Returns the chats that were read to the end."""
    rng = random.Random(seed)
    chats, closed = [], []
    for _ in range(40):
        event = rng.choices(["submit", "close", "kill", "freeze", "backup", "bad"], [12, 3, 3, 0.5, 0.5, 1])[0]
        if event == "submit":
            for _ in range(rng.randrange(1, 9)):
                prompt = [rng.randrange(256) for _ in range(rng.randrange(1, 40))]
                chats.append(router.submit(prompt, rng.randrange(1, 60), user=rng.randrange(3)))
        elif event == "close" and chats:
            closed.append(chats.pop(rng.randrange(len(chats))))
            closed[-1].close()
        elif event == "kill" and router.workers:
            os.kill(rng.choice(router.workers).pid, signal.SIGKILL)
        elif event == "freeze" and router.active_pid:  # While loading, it is only noticed after two minutes.
            os.kill(router.active_pid, signal.SIGSTOP)
        elif event == "backup" and router.backup_pid:
            os.kill(router.backup_pid, signal.SIGKILL)
        elif event == "bad":
            assert "context length" in str(pytest.raises(ReplyFailed, list, router.submit([1], 500)).value)
        until = time.monotonic() + rng.random() * 0.3
        while time.monotonic() < until and router._chats:
            router._step()
    read(router, chats)
    return chats


@pytest.mark.parametrize("seed", range(3))
def test_random_events_in_any_order(router, model, seed):
    """Nothing may hang, everything must be exact."""
    assert_exact(model, random_events(router, seed))
    router.wait_ready()
    assert not router._chats and router.backup_name is None


@pytest.mark.parametrize("backup", [False, True], ids=["reread", "backup"])
def test_random_events_change_nothing_at_all_in_float64(backup):
    """No rounding to allow for here: any other token is a fault."""
    model = make_exact_model()
    with Router(make_exact_model, target=faulty_serve, backup=backup, frozen_after=1.5) as router:
        for seed in range(3):
            router.wait_ready()
            for chat in random_events(router, seed):
                assert chat.error is None
                assert chat.tokens == run(model, chat.prompt_ids, chat.max_new_tokens)[0]
        recoveries = [recovery for death in router.deaths for recovery in death.recoveries if recovery.logged]
        assert recoveries and any(recovery.restored for recovery in recoveries) == backup


def broken_load():
    raise FileNotFoundError("no weights here")


def test_chats_go_on_without_a_standby_that_cannot_start(model):
    with Router([make_varied_model, broken_load], target=faulty_serve) as router:
        with pytest.raises(ReplyFailed, match="died while starting"):
            router.wait_ready()
        chats = submit(router)
        read(router, chats)
        assert_exact(model, chats)
        assert len(router.workers) == 1  # It is not tried over and over.
        starts = len(router.deaths)
        chats = submit(router, {3: [(1, "sent", 5)]})
        read(router, chats)  # Now it matters: the slot that works gets a new worker.
        assert_exact(model, chats)
        assert len(router.deaths) > starts


def test_when_no_worker_can_start_every_chat_fails():
    with Router(broken_load, backup=False) as router:
        chats = submit(router, count=20)
        read(router, chats)
        assert all("died while starting" in str(chat.error) for chat in chats)
        with pytest.raises(ReplyFailed, match="died while starting"):
            list(router.submit([1], 5))  # A new chat gets new attempts, and a clear answer again.


def test_close_ends_every_reader(model):
    router = Router(make_varied_model, target=faulty_serve, max_chats=3)
    chats = submit(router, count=6, limit=lambda number: 90)
    both = router.interleave(chats)
    next(both)
    router.close()
    for reader in (both, *chats):
        with pytest.raises(ReplyFailed, match="closed"):
            list(reader)
    with pytest.raises(ReplyFailed, match="closed"):
        router.submit([1], 5)
    router.close()
    chats[0].close()


def test_arguments_are_checked():
    with pytest.raises(ValueError, match="max_chats"):
        Router(make_varied_model, max_chats=0)
