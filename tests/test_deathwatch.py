"""The early death signal: it comes before the pipe closes, never for a living worker, and loses no message."""
import ctypes
import multiprocessing
import os
import signal
import struct
import threading
import time
from multiprocessing.connection import wait

import pytest

from secondwind import deathwatch
from secondwind.deathwatch import DeathWatch, Inbox, hold, new_lock

context = multiprocessing.get_context("spawn")


def child(lock, events, what):
    hold(lock)
    memory = bytearray(b"x") * (what.get("mb", 0) << 20)
    for number in range(what.get("messages", 0)):
        events.send(("token", number, "x" * what.get("size", 0)))
    events.send("ready")
    if "half" in what:
        body = b"never decoded"
        os.write(events.fileno(), (struct.pack("!i", len(body)) + body)[:what["half"]])
    if what.get("exit"):
        return
    if what.get("kill"):
        os.kill(os.getpid(), signal.SIGKILL)
    while True:  # Busy, like a worker.
        len(memory)


class Worker:
    def __init__(self, **what):
        self.events, events = context.Pipe(duplex=False)
        self.lock = new_lock()
        self.process = context.Process(target=child, args=(self.lock, events, what), daemon=True)
        self.process.start()
        self.held = events  # As long as we hold this end too, the pipe cannot close.
        if not what.get("held"):
            events.close()
        self.inbox, self.messages, self.ended = Inbox(self.events), [], False

    def read_until_ready(self):
        while "ready" not in self.messages:
            wait([self.events], 30)
            self.read()

    def read(self):
        messages, self.ended = self.inbox.read()
        self.messages += messages


@pytest.fixture
def start():
    workers = []

    def start(**what):
        workers.append(Worker(**what))
        return workers[-1]
    yield start
    for worker in workers:
        worker.process.kill()
        worker.process.join()


def test_signal_comes_before_the_pipe_of_a_large_process_closes(start):
    worker = start(mb=300, held=True)
    worker.read_until_ready()
    watch = DeathWatch(worker.lock)
    os.kill(worker.process.pid, signal.SIGKILL)
    assert wait([watch], 5) == [watch] and watch.dead
    assert not worker.inbox.read()[1]  # Not closed yet, so the signal came from the lock alone.
    worker.held.close()
    assert wait([worker.events], 5)
    assert worker.inbox.read() == ([], True)
    worker.process.join(5)
    assert worker.process.exitcode == -signal.SIGKILL
    watch.close()


def test_a_stopped_or_busy_worker_is_not_dead(start):
    worker = start()
    worker.read_until_ready()
    watch = DeathWatch(worker.lock)
    assert not wait([watch], 1.5)  # Longer than LOOK_UP_EVERY, so the thread has also waited anew.
    os.kill(worker.process.pid, signal.SIGSTOP)
    assert not wait([watch], 1.5)
    os.kill(worker.process.pid, signal.SIGCONT)
    assert not wait([watch], 0.5) and not watch.dead
    os.kill(worker.process.pid, signal.SIGSTOP)
    os.kill(worker.process.pid, signal.SIGKILL)  # A stopped worker can be killed too.
    assert wait([watch], 5) and watch.dead
    watch.close()


@pytest.mark.parametrize("half", [0, 2, 4, 9])
def test_messages_sent_before_the_death_are_all_read_and_half_a_message_never(start, half):
    worker = start(messages=200, kill=True, half=half, size=50)
    worker.process.join(10)  # Nothing was read while it lived.
    watch = DeathWatch(worker.lock)  # Dead before anyone watched: found all the same.
    assert wait([watch], 5) and watch.dead
    worker.read()
    assert worker.messages == [("token", number, "x" * 50) for number in range(200)] + ["ready"]
    watch.close()


def test_half_a_message_does_not_block(start):
    worker = start(half=9)
    worker.read_until_ready()
    time.sleep(0.2)
    begin = time.monotonic()
    assert worker.inbox.read() == ([], False)
    assert time.monotonic() - begin < 0.1


def test_messages_longer_than_the_pipe(start):
    worker = start(messages=3, size=300_000)
    worker.read_until_ready()
    assert [message[1] for message in worker.messages[:3]] == [0, 1, 2]


def test_a_clean_exit_counts_as_a_death(start):
    worker = start(exit=True)
    worker.read_until_ready()
    watch = DeathWatch(worker.lock)
    assert wait([watch], 5) and watch.dead
    worker.process.join(5)
    assert worker.process.exitcode == 0
    watch.close()


def test_watching_can_stop_and_leaves_no_thread_or_file(start):
    worker = start()
    worker.read_until_ready()
    threads, files = threading.active_count(), len(os.listdir("/proc/self/fd"))
    watch = DeathWatch(worker.lock)
    watch.close()
    watch.close()
    deadline = time.monotonic() + 5
    while threading.active_count() > threads and time.monotonic() < deadline:
        time.sleep(0.05)
    assert threading.active_count() == threads and len(os.listdir("/proc/self/fd")) == files


def test_a_thousand_deaths_are_never_missed_or_mixed_up():
    """Forked children, because a thousand interpreters would take minutes. Each dies right after locking or later."""
    fork = multiprocessing.get_context("fork")

    def quick(lock, ready, spin):
        hold(lock)
        os.write(ready, b"x")
        for _ in range(spin):
            pass
        os.kill(os.getpid(), signal.SIGKILL)

    for number in range(1000):
        lock, (read, write) = new_lock(), os.pipe()
        process = fork.Process(target=quick, args=(lock, write, number % 50 * 100))
        process.start()
        os.read(read, 1)
        watch = DeathWatch(lock)
        assert wait([watch], 5) and watch.dead
        process.join()
        watch.close()
        os.close(read)
        os.close(write)


def test_only_the_main_thread_may_hold_the_lock():
    errors = []

    def other():
        try:
            hold(new_lock())
        except RuntimeError as error:
            errors.append(error)
    thread = threading.Thread(target=other)
    thread.start()
    thread.join()
    assert len(errors) == 1


def test_a_lost_wake_up_costs_milliseconds(monkeypatch):
    """gVisor, which Modal uses, marks the lock at once but sometimes does not wake the thread that waits for it."""
    original = deathwatch.libc.pthread_mutex_timedlock

    def deaf(lock, until):
        """Like the real call when nobody wakes it: the mark is seen only by asking again."""
        until = until._obj
        time.sleep(max(0, until.seconds + until.nanoseconds / 1e9 - time.time()))
        return original(lock, ctypes.byref(deathwatch.Timespec(0, 0)))

    worker = Worker()
    worker.read_until_ready()
    monkeypatch.setattr(deathwatch.libc, "pthread_mutex_timedlock", deaf)
    watch = DeathWatch(worker.lock)
    time.sleep(0.1)
    start = time.monotonic()
    os.kill(worker.process.pid, signal.SIGKILL)
    assert wait([watch], timeout=5) and watch.dead
    assert time.monotonic() - start < 0.2
    watch.close()
    worker.process.join()
