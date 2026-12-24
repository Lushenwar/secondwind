"""Crash cases found by reading the code for windows that random kills do not hit. One test per bug."""
import os
import random
import signal
import struct
import time
from collections import Counter
from contextlib import contextmanager
from functools import lru_cache
from multiprocessing import active_children
from pathlib import Path
from threading import active_count

import pytest
import torch

from resume_check import run
from secondwind import worker as worker_module
from secondwind.backup import Layout
from secondwind.engine import Engine
from secondwind.router import Router
from tiny import make_varied_model

PROMPT, LIMIT = [3, 1, 4, 1, 5], 60


@lru_cache(1)
def model():
    return make_varied_model()


@lru_cache(None)
def expected(prompt, limit=LIMIT):
    return run(model(), list(prompt), limit)[0]


@contextmanager
def within(seconds, what):
    """Turn a wait that never ends into a failure."""
    def ring(*_):
        raise TimeoutError(f"{what}: nothing after {seconds} s")
    old = signal.signal(signal.SIGALRM, ring)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def first_to_claim(name):
    """True in exactly one process. The file's folder is new for every test."""
    try:
        os.close(os.open(os.path.join(os.environ["SECONDWIND_REVIEW_DIR"], name), os.O_CREAT | os.O_EXCL))
    except FileExistsError:
        return False
    return True


@pytest.fixture(autouse=True)
def folder(tmp_path, monkeypatch):
    monkeypatch.setenv("SECONDWIND_REVIEW_DIR", str(tmp_path))
    return tmp_path


def submit_three(router):
    return [router.submit([*PROMPT, n], LIMIT) for n in range(3)]


def assert_all_right(chats):
    assert [str(chat.error) for chat in chats if chat.error] == []
    for n, chat in enumerate(chats):
        assert chat.tokens == expected((*PROMPT, n))


def serve_on_a_gpu_that_breaks(*arguments):
    """After ten one-token passes of real work every call fails, as after an Xid error or a device-side assert."""
    forward, passes = Engine.forward, []

    def failing(engine, batch):
        passes.append(1)
        if len(passes) == 10:
            failing.broken = first_to_claim("broken")
        if failing.broken:
            raise RuntimeError("CUDA error: unspecified launch failure")
        return forward(engine, batch)
    failing.broken = False
    Engine.forward = failing
    worker_module.serve(*arguments)


def test_a_worker_whose_gpu_is_broken_is_replaced():
    """A CUDA context that has failed once fails every later call, but the process lives on.

    The worker takes this for bad requests: all running replies end with ReplyFailed although a healthy
    standby waits, and so does every later chat, until somebody restarts the server.
    """
    with within(90, "replies"), Router(make_varied_model, target=serve_on_a_gpu_that_breaks) as router:
        router.wait_ready()
        chats = submit_three(router)
        for _ in router.interleave(chats):
            pass
        later = router.submit(PROMPT, LIMIT)
        for _ in router.interleave([later]):
            pass
        assert [str(chat.error) for chat in [*chats, later] if chat.error] == []
        assert_all_right(chats)


class NoMemoryForArgmax:
    def argmax(self, _):
        raise torch.OutOfMemoryError("test")


def serve_without_memory_for_argmax(*arguments):
    """The tenth pass itself works, but the GPU has no room for the argmax of its logits. Only once."""
    forward, passes = Engine.forward, []

    def failing(engine, batch):
        logits = forward(engine, batch)
        passes.append(1)
        return NoMemoryForArgmax() if len(passes) == 10 and first_to_claim("argmax") else logits
    Engine.forward = failing
    worker_module.serve(*arguments)


def test_running_out_of_memory_right_after_a_pass_stops_nobody():
    """The rows have grown already, so the retry finds no pending token and never computes these chats again.

    The user's replies stop in the middle. Nothing notices while other chats keep the worker busy;
    otherwise the worker is killed as stalled after 60 s.
    """
    with within(30, "replies"), Router(make_varied_model, target=serve_without_memory_for_argmax) as router:
        router.wait_ready()
        chats = submit_three(router)
        for _ in router.interleave(chats):
            pass
        assert_all_right(chats)


def serve_with_a_short_shortage(*arguments):
    """Memory runs out for 0.3 s when the chats are 3 s old, as when another process on the GPU starts up."""
    forward, times = Engine.forward, []

    def failing(engine, batch):
        now = time.monotonic()
        times.append(now)
        if 3 < now - times[0] < 3.3:
            raise torch.OutOfMemoryError("test")
        time.sleep(0.1)  # So the replies are still being written then.
        return forward(engine, batch)
    Engine.forward = failing
    worker_module.serve(*arguments)


def test_a_short_memory_shortage_ends_no_running_reply():
    """The patience for a lack of memory counts from the chat's arrival, so a chat older than 2 s has none.

    One failed allocation, for example while the replacement worker warms up on the same GPU after a
    crash, ends all running replies for good.
    """
    with within(90, "replies"), Router(make_varied_model, target=serve_with_a_short_shortage) as router:
        router.wait_ready()
        chats = submit_three(router)
        for _ in router.interleave(chats):
            pass
        assert_all_right(chats)


def load_slowly_after_a_crash():
    if not first_to_claim("first start"):
        time.sleep(25)
    return make_varied_model()


def broken_load():
    raise RuntimeError("this GPU is gone")


def test_a_broken_slot_does_not_fail_chats_that_a_loading_worker_could_take():
    """Three failed starts in one slot end every chat, although the other slot's worker is fine and still loading.

    With one of two GPUs gone, a kill of the good worker loses all replies: the bad slot fails three
    times before the good one has loaded the model again. Rereading would have saved them.
    """
    with within(90, "replies"), Router([load_slowly_after_a_crash, broken_load]) as router:
        chats = submit_three(router)
        for _ in range(5):
            next(chats[0])
        os.kill(router.active_pid, signal.SIGKILL)
        for _ in router.interleave(chats):
            pass
        assert_all_right(chats)


class NeverGone:
    """A process that was killed but hangs in the kernel, for example in the GPU driver: no exit code."""
    exitcode = None

    def __init__(self, process):
        self._process = process

    def __getattr__(self, name):
        return getattr(self._process, name)


def test_a_dead_worker_that_the_kernel_cannot_finish_blocks_only_its_own_slot():
    """The first worker is dead but its process does not go away. Then the second one dies as well.

    Its slot is free, yet the router starts nobody: it only fills slots once no process at all is left
    to reap. All chats wait until the first process is gone, so forever if it hangs in the driver.
    """
    with Router(make_varied_model) as router:
        router.wait_ready()
        chat = router.submit(PROMPT, LIMIT)
        first = router._active
        real, first.process = first.process, NeverGone(first.process)
        try:
            with within(40, "reply after the second death"):
                next(chat)
                os.kill(first.pid, signal.SIGKILL)
                while not router.deaths or chat.recovery is not None:
                    next(chat)
                os.kill(router.active_pid, signal.SIGKILL)
                for _ in chat:
                    pass
            assert len(router.deaths) == 2 and chat.tokens == expected(tuple(PROMPT))
        finally:
            first.process = real


def test_cancelled_chats_are_forgotten():
    """Every reply that a user abandons leaves an entry in the worker's handle for as long as the worker lives."""
    with within(90, "replies"), Router(make_varied_model, backup=False) as router:
        router.wait_ready()
        for _ in range(200):
            chat = router.submit(PROMPT, LIMIT)
            next(chat)
            chat.close()
        for _ in router.submit(PROMPT, LIMIT):  # The worker has long processed every Cancel.
            pass
        kept = {name: len(value) for name, value in vars(router._active).items() if hasattr(value, "__len__")}
        assert max(kept.values()) < 20, kept


def serve_with_slow_passes(*arguments):
    forward = Engine.forward

    def slow(engine, batch):
        time.sleep(0.05)
        return forward(engine, batch)
    Engine.forward = slow
    worker_module.serve(*arguments)


def test_a_frozen_backup_process_does_not_stop_the_other_chats():
    """When any chat ends or starts, the router waits for the backup process: 5 s for the answer, 5 s for its exit.

    If that process hangs, every user's reply stands still for all that time, although no worker is in trouble.
    """
    with within(90, "replies"), Router(make_varied_model, target=serve_with_slow_passes) as router:
        router.wait_ready()
        long, short = router.submit(PROMPT, LIMIT), router.submit(PROMPT, 10)
        next(long)
        os.kill(router.backup_pid, signal.SIGSTOP)
        longest, last = 0, time.monotonic()
        for _ in long:
            longest, last = max(longest, time.monotonic() - last), time.monotonic()
        assert short.done and long.tokens == expected(tuple(PROMPT))
        assert longest < 4, f"the long reply stood still for {longest:.1f} s"


# --- Random stress: no bug found with it, kept because it mixes more than the other random tests ---

def serve_slowly(*arguments):
    """The tiny model would finish most replies before anything can happen to them."""
    forward = Engine.forward

    def slow(engine, batch):
        time.sleep(0.01)
        return forward(engine, batch)
    Engine.forward = slow
    worker_module.serve(*arguments)


def send(pid, number):
    try:
        os.kill(pid, number)
    except ProcessLookupError:
        pass  # Killed a moment ago and reaped already.


class Stress:
    """Random actions on one router. Every reply that is read to its end must be exact."""

    def __init__(self, router, seed):
        self.router, self.rng = router, random.Random(seed)
        self.chats, self.used_ids, self.late, self.log = [], [], [], []
        self.checked = self.garbage = 0

    def submit(self):
        rng, live = self.rng, {chat.request_id for chat in self.chats if not chat.done}
        for _ in range(rng.choice([1, 1, 2, 5, 16])):
            size = rng.choice([1, 1, 2, rng.randrange(1, 40), rng.randrange(40, 128), 128])
            prompt = [rng.randrange(256) for _ in range(size)]
            if self.chats and rng.random() < 0.2:
                prompt = list(rng.choice(self.chats).prompt_ids)
            room = 129 - len(prompt)
            limit = rng.choice([1, room, rng.randrange(1, room + 1), min(room, 60)])
            wanted = expected(tuple(prompt), limit)
            stop = rng.choice([None, None, wanted[0], rng.choice(wanted)])
            free = [name for name in self.used_ids if name not in live]
            name = rng.choice(free) if free and rng.random() < 0.3 else None
            chat = self.router.submit(prompt, limit, stop, name, user=rng.randrange(3))
            chat.wanted = wanted if stop is None else wanted[:wanted.index(stop) + 1]
            live.add(chat.request_id)
            self.used_ids.append(chat.request_id)
            self.chats.append(chat)

    def close(self):
        if self.chats:
            self.chats.pop(self.rng.randrange(len(self.chats))).close()

    def kill(self):
        if self.router.workers:
            send(self.rng.choice(self.router.workers).pid, signal.SIGKILL)

    def kill_both(self):
        for worker in self.router.workers:
            send(worker.pid, signal.SIGKILL)

    def kill_twice(self):
        for _ in range(2):
            if self.router.active_pid:
                send(self.router.active_pid, signal.SIGKILL)
                self.step(0.02)

    def freeze(self):
        """Sometimes it wakes up by itself, before or just after it was given up."""
        worker = self.router._active
        if worker:
            send(worker.pid, signal.SIGSTOP)
            if self.rng.random() < 0.7:
                self.step(self.rng.choice([0.3, 1.0, 1.55, 1.7]))
                if worker.process.is_alive():
                    send(worker.pid, signal.SIGCONT)

    def kill_backup(self):
        if self.router.backup_pid:
            send(self.router.backup_pid, signal.SIGKILL)

    def late_copy(self):
        """Kill the worker, and let a copy that its GPU had started land a moment after the takeover."""
        worker = self.router._active
        if not worker or not worker.process.is_alive():
            return
        send(worker.pid, signal.SIGSTOP)
        time.sleep(0.02)
        targets = []
        for chat in worker.chats.values():
            if chat.backup:
                path = Path("/dev/shm", chat.backup)
                with open(path, "rb") as file:
                    committed = struct.unpack("q", file.read(16)[8:])[0]
                targets.append((path, Layout(worker.spec, chat.capacity), committed, chat.capacity))
        size = worker.spec["record_bytes"]
        send(worker.pid, signal.SIGKILL)
        self.step(self.rng.random() * 0.1)
        for path, layout, committed, capacity in targets:
            count = min(3, capacity - committed)
            if count > 0 and path.exists():
                with open(path, "r+b") as file:
                    file.seek(layout.records + size * committed)
                    file.write(self.rng.randbytes(size * count))
                self.garbage += 1
        if self.rng.random() < 0.7:  # Now somebody has to notice the damage.
            self.step(self.rng.random() * 0.2)
            self.kill()

    def pause(self):
        time.sleep(self.rng.choice([0.2, 1, 2.5]))

    def read_one(self):
        """Read one chat for a while, as a program does that does not care about the others."""
        if self.chats:
            for _ in zip(range(self.rng.randrange(1, 30)), self.rng.choice(self.chats)):
                pass

    def step(self, seconds):
        until = time.monotonic() + seconds
        while time.monotonic() < until and self.router._chats:
            self.router._step()
        for chat in [chat for chat in self.chats if chat.done]:
            self.check(chat)

    def check(self, chat):
        self.chats.remove(chat)
        assert chat.error is None and chat.tokens == chat.wanted, (chat.error, chat.prompt_ids, self.log[-20:])
        self.checked += 1

    def go(self, seconds):
        weights = {"submit": 10, "close": 3, "kill": 3, "kill_both": 0.7, "kill_twice": 1.5, "freeze": 1,
                   "kill_backup": 0.7, "late_copy": 3, "pause": 0.7, "read_one": 4}
        until = time.monotonic() + seconds
        while time.monotonic() < until:
            action = self.rng.choices(list(weights), list(weights.values()))[0]
            self.log.append(action)
            getattr(self, action)()
            self.step(self.rng.random() * self.rng.choice([0.05, 0.5, 2]))
        for _ in self.router.interleave(list(self.chats)):
            pass
        for chat in list(self.chats):
            self.check(chat)


@pytest.mark.parametrize("seed", range(int(os.environ.get("SECONDWIND_STRESS_SEEDS", 1))))
def test_stress(seed):
    seconds = int(os.environ.get("SECONDWIND_STRESS_SECONDS", 40))
    small = seed % 3 == 2  # Too little room for every backup, and for long chats side by side.
    limits = {"backup_bytes": 1 << 20, "kv_positions": 600} if small else {}
    with within(seconds + 120, "stress"), Router(make_varied_model, target=serve_slowly, frozen_after=1.5, **limits) as router:
        router.wait_ready()
        files, threads = len(os.listdir("/proc/self/fd")), active_count()
        stress = Stress(router, seed)
        stress.go(seconds)
        router.wait_ready()
        moves = [one for death in router.deaths for one in death.recoveries]
        print(f"seed {seed}: {stress.checked} replies, {len(router.deaths)} deaths, {len(moves)} moves, "
              f"{sum(bool(one.restored) for one in moves)} restored, {stress.garbage} late copies, "
              f"notes {Counter(one.note[:24] for one in moves)}")
        assert router._chats == {} and router._dying == [] and router.backup_name is None
        time.sleep(0.1)
        assert len(os.listdir("/proc/self/fd")) <= files and active_count() <= threads
        assert not list(Path("/dev/shm").glob("secondwind-*"))
    assert not active_children()
