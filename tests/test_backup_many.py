"""Backups of many chats: joint saves, kills between them, the memory limit, and cleaning up."""
import multiprocessing
import os
import random
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch

from secondwind import kv_copy
from secondwind.backup import (HEADER, PREFIX, SHM, UNFINISHED_AFTER, BackupProcess, Free, Layout, Open,
                               create_segment)
from secondwind.kv_cache import KVCache
from secondwind.kv_copy import KVBackup, checksums, open_backup, save_all
from secondwind.protocol import Request

CHATS, CAPACITY = 16, 40
LAYERS, HEADS, HEAD_DIM = 2, 2, 16


def make_spec(dtype="float32"):
    shape = [2, LAYERS, HEADS, HEAD_DIM]
    record_bytes = 2 * LAYERS * HEADS * HEAD_DIM * getattr(torch, dtype).itemsize
    return {"model_id": "test", "dtype": dtype, "record_shape": shape, "record_bytes": record_bytes,
            "max_positions": 1000}


SPEC = make_spec()


class FakeEngine:
    """The one part of the batched engine that a joint save uses."""

    def __init__(self):
        self.transfers = 0
        self.out_of_memory = False

    def last_records(self, rows):
        if self.out_of_memory:
            raise torch.OutOfMemoryError("test")
        self.transfers += 1
        return torch.cat([row.records(row.length - 1, row.length) for row in rows])


def make_row(chat, length, engine=None, dtype="float32"):
    """A cache filled to its capacity, of which `length` positions count. The same for the same chat."""
    row = KVCache(LAYERS, HEADS, HEAD_DIM, CAPACITY, device="cpu", dtype=getattr(torch, dtype))
    generator = torch.Generator().manual_seed(chat)
    for part in (row.keys, row.values):
        part.copy_(torch.randn(part.shape, generator=generator))
    row.length = length
    if engine is not None:
        row.engine = engine
    return row


def token_ids(chat):
    return [1000 * chat + position for position in range(CAPACITY)]


def prompt_length(chat):
    return 3 + chat


class Chats:
    """Segments of 16 chats, each holding its prompt, and the rows they came from."""

    def __init__(self, engine=None, dtype="float32"):
        self.spec = make_spec(dtype)
        self.segments = [create_segment(Open(f"chat {n}", self.spec, CAPACITY)) for n in range(CHATS)]
        self.rows = [make_row(n, prompt_length(n), engine, dtype) for n in range(CHATS)]
        self.backups = [KVBackup(segment.shm.name, f"chat {n}", self.spec, CAPACITY)
                        for n, segment in enumerate(self.segments)]
        self.saves = [(backup, token_ids(n), row) for n, (backup, row) in enumerate(zip(self.backups, self.rows))]
        assert save_all(self.saves) == [True] * CHATS

    def grow(self):
        for row in self.rows:
            row.length += 1

    def contents(self):
        return [(segment.committed, bytes(segment.shm.buf[HEADER:])) for segment in self.segments]

    def lengths(self):
        return [segment.committed for segment in self.segments]

    def restore(self, chat):
        """Return (positions restored, note) of a new worker, after comparing what it loaded."""
        ids, cache = token_ids(chat), make_row(99, 0, dtype=self.spec["dtype"])
        request = Request(f"chat {chat}", 2, ids, [], 1, None, self.segments[chat].shm.name)
        backup, restored, note = open_backup(request, self.spec, ids, cache)
        backup.close()
        assert cache.length == restored
        assert torch.equal(cache.records(0, restored), self.rows[chat].records(0, restored))
        return restored, note

    def close(self):
        for backup in self.backups:
            backup.close()
        for segment in self.segments:
            segment.shm.unlink()
            segment.close()


@pytest.fixture
def make_chats():
    made = []

    def make(*args, **kwargs):
        made.append(Chats(*args, **kwargs))
        return made[-1]
    yield make
    for chats in made:
        chats.close()


# --- Joint saves ----------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_joint_save_equals_single_saves_byte_for_byte(make_chats, dtype):
    engine = FakeEngine()
    joint, single = make_chats(engine, dtype), make_chats(dtype=dtype)
    assert engine.transfers == 0  # Whole prompts are saved one by one.
    for step in range(1, 6):
        joint.grow()
        single.grow()
        assert save_all(joint.saves) == [True] * CHATS
        for backup, ids, row in single.saves:
            backup.save(ids, row)
        assert engine.transfers == step
        assert joint.lengths() == [prompt_length(n) + step for n in range(CHATS)]
        assert joint.contents() == single.contents()
    assert [joint.restore(n) for n in range(CHATS)] == [(prompt_length(n) + 5, "") for n in range(CHATS)]


def test_chats_that_do_not_fit_a_joint_save_are_saved_alone(make_chats):
    engine = FakeEngine()
    chats = make_chats(engine)
    chats.grow()
    chats.rows[2].length += 3   # Gained several positions.
    chats.rows[4].length -= 1   # Gained none.
    del chats.rows[7].engine    # Not a row of the batched engine.
    lengths = [row.length for row in chats.rows]
    assert save_all(chats.saves) == [True] * CHATS
    assert engine.transfers == 1 and chats.lengths() == lengths
    assert [chats.restore(n) for n in range(CHATS)] == [(length, "") for length in lengths]


def test_no_memory_for_the_joint_transfer_costs_nobody_the_backup(make_chats):
    engine = FakeEngine()
    chats = make_chats(engine)
    chats.grow()
    engine.out_of_memory = True
    assert save_all(chats.saves) == [True] * CHATS
    assert chats.lengths() == [row.length for row in chats.rows]


@pytest.mark.parametrize("joint", [True, False])
def test_only_the_chat_that_runs_out_of_memory_loses_its_backup(make_chats, monkeypatch, joint):
    engine = FakeEngine()
    chats = make_chats(engine)
    before = chats.lengths()
    chats.grow()
    engine.out_of_memory = not joint
    original = KVBackup.write

    def write(backup, token_ids, records, start, end):
        if backup.request_id == "chat 5":
            raise torch.OutOfMemoryError("test")
        original(backup, token_ids, records, start, end)

    monkeypatch.setattr(KVBackup, "write", write)
    assert save_all(chats.saves) == [n != 5 for n in range(CHATS)]
    assert chats.lengths() == [length + (n != 5) for n, length in enumerate(before)]
    assert [chats.restore(n) for n in range(CHATS)] == [(length, "") for length in chats.lengths()]


def test_checksums_do_not_depend_on_the_parts_they_are_computed_in(monkeypatch):
    records, tokens = torch.randn(50, 2, 2, 2, 16), torch.arange(50)
    whole = checksums(records, tokens, 7)
    monkeypatch.setattr(kv_copy, "CHECK_AT_ONCE", 3)
    assert torch.equal(checksums(records, tokens, 7), whole)
    assert torch.equal(checksums(records, tokens, torch.arange(7, 57)), whole)
    assert len(checksums(records[:0], tokens[:0], 0)) == 0


# --- Kills and damage -----------------------------------------------------------------------

def save_and_die(names, chat, point):
    """Another process: save one more position of all chats and die at `point` in one of them."""
    engine = FakeEngine()
    saves = [(KVBackup(name, f"chat {n}", SPEC, CAPACITY), token_ids(n), make_row(n, prompt_length(n) + 1, engine))
             for n, name in enumerate(names)]
    victim, original_write, original_publish = saves[chat][0], KVBackup.write, KVBackup.publish

    def die():
        assert engine.transfers == 1
        os.kill(os.getpid(), signal.SIGKILL)

    def write(backup, token_ids, records, start, end):
        if backup is victim and point == "before":
            die()
        if backup is victim and point == "inside":
            half = SPEC["record_bytes"] // 8
            backup.records[start].view(-1)[:half] = records[0].reshape(-1)[:half]
            die()
        original_write(backup, token_ids, records, start, end)

    def publish(backup, count):
        if backup is victim and point == "unpublished":
            die()
        original_publish(backup, count)
        if backup is victim and point == "published":
            die()

    KVBackup.write, KVBackup.publish = write, publish
    save_all(saves)


@pytest.mark.parametrize("chat, point", [
    (0, "before"), (0, "inside"), (7, "inside"), (7, "unpublished"), (7, "published"), (15, "inside"),
    (15, "published")])
def test_kill_during_a_joint_save_leaves_every_chat_restorable(make_chats, chat, point):
    chats = make_chats(FakeEngine())
    process = multiprocessing.get_context("spawn").Process(
        target=save_and_die, args=([segment.shm.name for segment in chats.segments], chat, point))
    process.start()
    process.join(60)
    assert process.exitcode == -signal.SIGKILL
    saved = chat + (point == "published")
    lengths = [prompt_length(n) + (n < saved) for n in range(CHATS)]
    assert chats.lengths() == lengths
    assert [chats.restore(n) for n in range(CHATS)] == [(length, "") for length in lengths]


def test_damage_in_one_chat_does_not_touch_the_others(make_chats):
    chats = make_chats()
    layout = Layout(SPEC, CAPACITY)
    chats.segments[5].shm.buf[layout.records + 2 * SPEC["record_bytes"] + 1] ^= 1
    chats.segments[9].shm.buf[30] ^= 1
    for n in set(range(CHATS)) - {5, 9}:
        assert chats.restore(n) == (prompt_length(n), "")
    assert chats.restore(5) == (0, "backup is damaged at position 2")
    request = Request("chat 9", 2, token_ids(9), [], 1, None, chats.segments[9].shm.name)
    assert open_backup(request, SPEC, token_ids(9), make_row(9, 0)) == (None, 0, "damaged metadata")


def test_a_late_copy_of_a_dead_worker_is_detected(make_chats):
    """This needs a router that hands the chat over before the dead worker is reaped. See KVBackup.restore."""
    chats = make_chats()
    length, ids = prompt_length(3), token_ids(3)
    old, row = chats.backups[3], chats.rows[3]
    row.length += 2
    new = KVBackup(chats.segments[3].shm.name, "chat 3", SPEC, CAPACITY)
    assert new.restore(ids[:length + 1], make_row(3, 0)) == length
    # The old copy has not reached the positions that the new worker restored, so they stay good.
    late = row.records(length, length + 2) + 1e-6  # The same tokens, with other rounding.
    old.records[length:length + 2].copy_(late)
    assert chats.restore(3) == (length, "")
    # It overwrites what the new worker has saved: refused, because the checksums are those of the new data.
    new.save(ids, row)
    assert chats.restore(3) == (length + 2, "")
    old.records[length:length + 1].copy_(late[:1])
    new.close()
    assert chats.restore(3) == (0, f"backup is damaged at position {length}")


# --- The owner: limit, freeing, leftovers ---------------------------------------------------

@pytest.fixture
def make_owner():
    owners = []

    def make(*args):
        owners.append(BackupProcess(*args))
        return owners[-1]
    yield make
    for owner in owners:
        owner.stop()


def exists(name):
    return (SHM / name).exists()


def open_segment(owner, chat="chat", capacity=CAPACITY):
    opened = owner.call(Open(chat, SPEC, capacity))
    assert opened.name, opened.reason
    return opened.name


def test_limit_refuses_with_a_reason_and_freed_segments_give_their_share_back(make_owner):
    size = Layout(SPEC, CAPACITY).size
    owner = make_owner(3 * size + 1000)
    names = [open_segment(owner) for _ in range(3)]
    for _ in range(3):  # A refusal takes nothing.
        name, reason = owner.call(Open("chat", SPEC, CAPACITY))
        assert name is None and "backup memory limit reached" in reason and "MB left" in reason
    owner.call(Free(names[1]))
    owner.call(Free(names[1]))  # Freeing twice gives back only once.
    names[1] = open_segment(owner)
    assert owner.call(Open("chat", SPEC, CAPACITY)).name is None
    for name in names:
        owner.call(Free(name))
    open_segment(owner, capacity=2 * CAPACITY)
    assert owner.alive()


def test_default_limit_is_half_of_the_shared_memory(make_owner):
    owner, filesystem = make_owner(), os.statvfs(SHM)
    half = filesystem.f_blocks * filesystem.f_frsize // 2
    opened = owner.call(Open("chat", {**SPEC, "record_bytes": half}, 1))
    assert opened.name is None and f"{half / 1e6:.1f} MB left" in opened.reason


def test_a_segment_larger_than_the_shared_memory_is_an_answer_not_a_crash(make_owner):
    owner, filesystem = make_owner(1 << 60), os.statvfs(SHM)
    everything = filesystem.f_blocks * filesystem.f_frsize
    opened = owner.call(Open("chat", {**SPEC, "record_bytes": 2 * everything}, 1))
    assert opened.name is None and "No space left" in opened.reason
    open_segment(owner)


FULL = """
import os, sys
sys.path[:0] = [{root!r}, {tests!r}]
from secondwind.backup import BackupProcess, Free, Open
if __name__ == "__main__":
    from secondwind.kv_copy import KVBackup  # Not above, as in SCRIPT.
    from test_backup_many import SPEC
    capacity = 2_500_000 // SPEC["record_bytes"]
    spec = {{**SPEC, "max_positions": capacity}}
    owner = BackupProcess(1 << 30)
    used = lambda: (lambda fs: (fs.f_blocks - fs.f_bfree) * fs.f_frsize)(os.statvfs("/dev/shm"))
    first = owner.call(Open("first", spec, capacity))
    before = used()
    assert 2_500_000 <= before < 3_000_000, before
    second = owner.call(Open("second", spec, capacity))
    assert second.name is None and "No space left" in second.reason, second
    assert used() == before
    try:
        with open("/dev/shm/filler", "wb", buffering=0) as filler:
            while filler.write(bytes(4096)): pass
    except OSError: pass
    backup = KVBackup(first.name, "first", spec, capacity)
    backup.records.fill_(1); backup.tokens.fill_(1); backup.checksums.fill_(1)  # No page is missing.
    backup.close()
    os.unlink("/dev/shm/filler")
    owner.call(Free(first.name))
    assert owner.call(Open("second", spec, capacity)).name
    owner.stop()
    assert os.listdir("/dev/shm") == []
    print("survived")
"""


def test_full_shared_memory_never_kills_anyone(tmp_path):
    """In a private 4 MB /dev/shm, so that it can really be full."""
    private = ["unshare", "--user", "--map-root-user", "--mount", "sh", "-c",
               'mount -t tmpfs -o size=4m tmpfs /dev/shm && exec "$@"', "sh"]
    if subprocess.run([*private, "true"], capture_output=True).returncode:
        pytest.skip("this system does not allow a private /dev/shm")
    result = run_script(tmp_path, FULL, prefix=private)
    assert (result.returncode, result.stdout, result.stderr) == (0, "survived\n", "")


def run_script(tmp_path, text, *args, prefix=()):
    script, tests = tmp_path / "script.py", Path(__file__).parent
    script.write_text(text.format(root=str(tests.parent), tests=str(tests)))
    return subprocess.run([*prefix, sys.executable, str(script), *args], capture_output=True, text=True, timeout=60)


def test_segments_are_freed_one_by_one_in_any_order(make_owner):
    owner = make_owner()
    names = [open_segment(owner, f"chat {n}", 1 + n) for n in range(CHATS)]
    random.Random(1).shuffle(names)
    while names:
        owner.call(Free(names.pop()))
        assert [name for name in names if exists(name)] == names
        assert len(list(Path(f"/proc/{owner.pid}/fd").glob("*"))) < 100


def test_many_rounds_leak_neither_files_nor_descriptors(make_owner):
    owner, ids = make_owner(), token_ids(1)
    descriptors = lambda: [len(os.listdir(f"/proc/{pid}/fd")) for pid in (os.getpid(), owner.pid)]
    names, before = [], None
    for _ in range(30):
        opened = [open_segment(owner, f"chat {n}") for n in range(3)]
        for n, name in enumerate(opened):
            backup, _, _ = open_backup(Request(f"chat {n}", 1, ids, [], 1, None, name), SPEC, ids, make_row(1, 0))
            backup.save(ids, make_row(1, 5))
            backup.close()
            open_backup(Request("wrong", 1, ids, [], 1, None, name), SPEC, ids, make_row(1, 0))
            owner.call(Free(name))
        assert owner.call(Open("too long", SPEC, 10 ** 6)).name is None  # Also answers after the last Free is done.
        names += opened
        before = before or descriptors()
    assert descriptors() == before
    assert not any(exists(name) for name in names)


SCRIPT = """
import os, signal, sys, time
from multiprocessing import resource_tracker
sys.path[:0] = [{root!r}, {tests!r}]
from secondwind.backup import BackupProcess, Open
if __name__ == "__main__":
    from test_backup_many import SPEC  # Not above: the owner would import torch too, and on a busy machine start too late.
    owner = BackupProcess()
    print(*[owner.call(Open(str(n), SPEC, 40)).name for n in range(16)], flush=True)
    kill = lambda pid, number=signal.SIGKILL: os.kill(pid, number)
    if sys.argv[1] == "everyone killed":
        kill(resource_tracker._resource_tracker._pid)
        kill(owner.pid)
        kill(os.getpid())
    if sys.argv[1] == "router killed": kill(os.getpid())
    if sys.argv[1] == "owner asked to stop":
        kill(owner.pid, signal.SIGTERM)
        owner._process.join()
        assert owner._process.exitcode == 0
    if sys.argv[1] == "hangup":
        kill(owner.pid, signal.SIGHUP)
        kill(os.getpid(), signal.SIGHUP)
"""


@pytest.mark.parametrize("ending", ["just exits", "router killed", "owner asked to stop", "hangup"])
def test_everything_is_freed_however_the_router_goes_away(tmp_path, ending):
    result = run_script(tmp_path, SCRIPT, ending)
    names = result.stdout.split()
    assert len(names) == CHATS, result.stderr
    deadline = time.monotonic() + 10
    while any(map(exists, names)) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not any(map(exists, names))
    assert result.stderr == ""


def test_a_new_owner_removes_what_a_killed_one_left_and_nothing_else(tmp_path, make_owner):
    living, frozen = make_owner(), make_owner()
    kept = [open_segment(living), open_segment(living), open_segment(frozen)]
    left = run_script(tmp_path, SCRIPT, "everyone killed").stdout.split()
    assert len(left) == CHATS and all(map(exists, left))
    os.kill(frozen.pid, signal.SIGSTOP)
    try:
        open_segment(make_owner())  # Its first answer comes after the cleanup.
    finally:
        os.kill(frozen.pid, signal.SIGCONT)
    assert not any(map(exists, left))
    assert all(map(exists, kept))


@pytest.mark.parametrize("header, age, removed", [
    (b"", 0, False),                      # Its owner may be about to lock it.
    (bytes(100), UNFINISHED_AFTER + 60, True),  # Killed before the header was written.
    (b"SWKV0002", UNFINISHED_AFTER + 60, False),  # An older version, whose owners hold no lock.
])
def test_segments_without_a_current_header(make_owner, header, age, removed):
    path = SHM / f"{PREFIX}test-{os.getpid()}"
    try:
        path.write_bytes(header)
        os.utime(path, (time.time() - age,) * 2)
        make_owner().call(Free("nothing"))
        assert path.exists() != removed
    finally:
        path.unlink(missing_ok=True)
