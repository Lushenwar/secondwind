"""The KV backup: what may be restored, what must not be, and proof that it was used."""
import json
import os
import re
import signal
import subprocess
import sys
import time
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path

import pytest
import torch

from faulty_worker import fault, faulty_serve
from resume_check import run
from secondwind.backup import Layout, Open, Segment, create_segment, make_metadata
from secondwind.kv_copy import KVBackup, checksums, open_backup
from secondwind.protocol import Request
from secondwind.router import ReplyFailed, Router
from test_crash import LIMIT, PROMPT, assert_killed
from tiny import make_varied_model

CAPACITY = len(PROMPT) + LIMIT - 1


@pytest.fixture(scope="module")
def model():
    return make_varied_model()


@pytest.fixture(scope="module")
def expected(model):
    return run(model, PROMPT, LIMIT)[0]


# --- One process: the format and its checks -------------------------------------------------

@pytest.fixture
def segment(model):
    segment = create_segment(Open("chat", model.cache_spec(), CAPACITY))
    yield segment
    segment.close()
    segment.shm.unlink()


def attach(segment, model, **changes):
    return KVBackup(segment.shm.name, "chat", {**model.cache_spec(), **changes}, CAPACITY)


@pytest.fixture
def filled(segment, model, expected):
    """A segment holding the prompt and the first 10 reply tokens, and the cache it came from."""
    ids = PROMPT + expected[:10]
    cache = model.create_cache(CAPACITY)
    with torch.inference_mode():
        model(torch.tensor([ids]), cache=cache)
    backup = attach(segment, model)
    backup.save(ids, cache)
    backup.close()
    return segment, ids, cache


def request_for(segment, ids):
    return Request("chat", 2, ids, [], LIMIT, None, segment.shm.name)


def test_restored_cache_is_bit_identical(filled, model):
    segment, ids, source = filled
    ids = ids + [5]  # One newer token, not processed yet.
    cache = model.create_cache(CAPACITY)
    backup, restored, note = open_backup(request_for(segment, ids), model.cache_spec(), ids, cache)
    backup.close()
    assert (restored, note, cache.length) == (len(ids) - 1, "", len(ids) - 1)
    assert torch.equal(cache.keys[:, :, :restored], source.keys[:, :, :restored])
    assert torch.equal(cache.values[:, :, :restored], source.values[:, :, :restored])
    with torch.inference_mode():
        last = torch.tensor([ids[-1:]])
        assert torch.equal(model(last, cache=cache), model(last, cache=source))


def test_backup_ahead_of_the_log_is_cut_to_leave_one_token(filled, model):
    segment, ids, _ = filled
    logged = ids[:12]  # The router never saw the last six.
    cache = model.create_cache(CAPACITY)
    backup, restored, _ = open_backup(request_for(segment, logged), model.cache_spec(), logged, cache)
    assert restored == cache.length == 11
    assert backup.segment.committed == 11  # The tail will be rewritten, so it is no longer offered.
    backup.close()


def flip_byte(segment, layout):
    segment.shm.buf[layout.records + 3 * segment_record(segment) + 7] ^= 1


def segment_record(segment):
    return segment.read_metadata()["record_bytes"]


def change_token(segment, layout):
    segment.shm.buf[layout.tokens + 8 * 4] ^= 1


def change_checksum(segment, layout):
    segment.shm.buf[layout.checksums + 8 * 4] ^= 1


def overstate_length(segment, layout):
    segment.committed = CAPACITY + 1


def negative_length(segment, layout):
    segment.committed = -1


def publish_unwritten(segment, layout):
    segment.committed += 3


@pytest.mark.parametrize("damage, reason", [
    (flip_byte, "damaged at position 3"), (change_token, "different tokens"),
    (change_checksum, "damaged at position 4"), (overstate_length, "impossible"), (negative_length, "impossible"),
    (publish_unwritten, "different tokens|damaged"),
])
def test_damaged_contents_are_never_restored(filled, model, damage, reason):
    segment, ids, _ = filled
    ids = ids + [5, 6, 7, 8]
    damage(segment, Layout(model.cache_spec(), CAPACITY))
    cache = model.create_cache(CAPACITY)
    backup, restored, note = open_backup(request_for(segment, ids), model.cache_spec(), ids, cache)
    assert restored == cache.length == 0
    assert re.search(reason, note)
    assert backup.segment.committed == 0  # Usable again, from the start.
    backup.close()


def test_right_record_in_the_wrong_place_is_caught(filled, model):
    segment, ids, _ = filled
    layout, size = Layout(model.cache_spec(), CAPACITY), segment_record(segment)
    first, second = layout.records + 2 * size, layout.records + 3 * size
    segment.shm.buf[first:first + size] = bytes(segment.shm.buf[second:second + size])
    cache = model.create_cache(CAPACITY)
    backup, restored, note = open_backup(request_for(segment, ids), model.cache_spec(), ids, cache)
    backup.close()
    assert restored == 0 and "position 2" in note


@pytest.mark.parametrize("field, value", [
    ("model_id", "another model"), ("dtype", "bfloat16"), ("record_shape", [2, 1, 2, 16])])
def test_backup_from_another_model_dtype_or_shape_is_rejected(segment, model, field, value):
    with pytest.raises(ValueError, match=f"different {field}"):
        attach(segment, model, **{field: value})


def test_one_batched_copy_equals_the_cache(filled, model):
    segment, ids, cache = filled
    backup = attach(segment, model)
    for position in range(len(ids)):
        for layer in range(cache.num_layers):
            assert torch.equal(backup.records[position, 0, layer], cache.keys[layer, :, position])
            assert torch.equal(backup.records[position, 1, layer], cache.values[layer, :, position])
    assert backup.tokens[:len(ids)].tolist() == ids
    backup.close()


@pytest.mark.parametrize("byte", range(0, 512, 37))
def test_any_flipped_bit_changes_the_checksum(filled, model, byte):
    segment, ids, _ = filled
    layout, size = Layout(model.cache_spec(), CAPACITY), segment_record(segment)
    for bit in (0, 7):
        segment.shm.buf[layout.records + 5 * size + byte % size] ^= 1 << bit
        backup = attach(segment, model)
        found = checksums(backup.records[:len(ids)], backup.tokens[:len(ids)], 0)
        assert (found != backup.checksums[:len(ids)]).nonzero().tolist() == [[5]]
        backup.close()
        segment.shm.buf[layout.records + 5 * size + byte % size] ^= 1 << bit


def test_backup_of_another_chat_is_rejected(segment, model):
    with pytest.raises(ValueError, match="different request_id"):
        KVBackup(segment.shm.name, "another chat", model.cache_spec(), CAPACITY)


def test_damaged_or_missing_segment_is_a_reason_not_a_crash(segment, model):
    spec, ids, name = model.cache_spec(), PROMPT, segment.shm.name
    segment.shm.buf[30] ^= 1
    result = open_backup(request_for(segment, ids), spec, ids, model.create_cache(CAPACITY))
    assert result == (None, 0, "damaged metadata")
    segment.shm.buf[0] ^= 1
    result = open_backup(request_for(segment, ids), spec, ids, model.create_cache(CAPACITY))
    assert result == (None, 0, "not a backup segment")
    gone = request_for(segment, ids)._replace(backup=name + "-gone")
    backup, restored, note = open_backup(gone, spec, ids, model.create_cache(CAPACITY))
    assert backup is None and restored == 0 and "No such file" in note


def test_model_id_changes_with_the_weights(model):
    other = make_varied_model()
    assert other.cache_spec() == model.cache_spec()
    other.model.layers[1].mlp.up_proj.weight.data[3, 5] += 1  # One number in one large matrix.
    assert other.cache_spec()["model_id"] != model.cache_spec()["model_id"]


def test_metadata_holds_what_a_restore_must_check(segment, model):
    assert segment.read_metadata() == make_metadata("chat", model.cache_spec(), CAPACITY)
    assert {"request_id", "model_id", "dtype", "record_shape", "capacity"} <= segment.read_metadata().keys()


# --- Real processes: kill, restore, and count what entered the model ------------------------

@pytest.fixture(scope="module")
def log(tmp_path_factory):
    return tmp_path_factory.mktemp("log") / "forward.jsonl"


@pytest.fixture(scope="module")
def shared_router(log):
    os.environ["SECONDWIND_TEST_LOG"] = str(log)
    try:
        with Router(make_varied_model, target=faulty_serve, backup=True) as router:
            yield router
    finally:
        del os.environ["SECONDWIND_TEST_LOG"]


@pytest.fixture
def router(shared_router, log):
    shared_router.wait_ready()
    shared_router.deaths.clear()
    shared_router.dropped = 0
    log.write_text("")
    return shared_router


def first_forwards(log):
    """{attempt: positions its first forward pass processed}, measured at the model's input."""
    return dict(json.loads(line) for line in log.read_text().splitlines())


@pytest.mark.parametrize("kills, logged, restored", [
    # Killed after token 12 was sent: everything but that token is in the backup.
    ([(1, "sent", 12)], 13, len(PROMPT) + 12),
    # Token 12 was computed and saved but never sent. The backup is ahead; restore one less than the log.
    ([(1, "unsent", 12)], 12, len(PROMPT) + 11),
    ([(1, "half_body", 12)], 12, len(PROMPT) + 11),
    # Saving goes on for three more tokens that are never sent: ahead by several.
    ([(1, "ahead", 12)], 12, len(PROMPT) + 11),
    # The copy after token 12's forward pass was cut off or not published: that position is not used.
    ([(1, "mid_copy", 12)], 12, len(PROMPT) + 11),
    ([(1, "unpublished", 12)], 12, len(PROMPT) + 11),
    # Saving stopped at token 5, the crash came after token 12: the backup is behind.
    ([(1, "behind", 5), (1, "sent", 12)], 13, len(PROMPT) + 4),
], ids=["sent", "unsent", "half_body", "ahead", "mid_copy", "unpublished", "behind"])
def test_only_the_missing_positions_are_processed_again(router, log, expected, kills, logged, restored):
    assert list(router.stream(PROMPT, LIMIT, request_id=fault(*kills))) == expected
    death = router.deaths[0]
    assert (death.logged, death.restored, death.note) == (logged, restored, "")
    total = len(PROMPT) + logged
    assert first_forwards(log) == {1: len(PROMPT), 2: total - restored}
    assert death.reread == total - restored
    assert_killed(router, 1)


@pytest.mark.parametrize("point", ["mid_copy", "unpublished"])
def test_killed_while_saving_the_prompt(router, log, expected, point):
    assert list(router.stream(PROMPT, LIMIT, request_id=fault((1, point, 0)))) == expected
    assert (router.deaths[0].restored, router.deaths[0].note) == (0, "backup is empty")
    assert first_forwards(log)[2] == len(PROMPT)
    assert_killed(router, 1)


def test_backup_survives_several_owners_of_the_chat(router, log, expected):
    # The second worker dies in its first forward pass after restoring. The third restores as well.
    kills = (1, "sent", 9), (2, "reread", 0), (3, "sent", 20)
    assert list(router.stream(PROMPT, LIMIT, request_id=fault(*kills))) == expected
    assert first_forwards(log) == {1: len(PROMPT), 2: 1, 3: 1, 4: 1}
    assert_killed(router, 3)


@pytest.mark.parametrize("damage", [flip_byte, change_token, overstate_length])
def test_damaged_backup_falls_back_to_rereading(router, log, model, expected, damage):
    # The worker stops saving at token 10 and waits before token 11 until it is killed.
    tokens = []
    name = fault((1, "behind", 10), (1, "hold", 11))
    stream = router.stream(PROMPT, LIMIT, request_id=name)
    for token in stream:
        tokens.append(token)
        if len(tokens) == 11:
            segment = Segment(SharedMemory(router.backup_name, track=False))
            damage(segment, Layout(model.cache_spec(), CAPACITY))
            segment.close()
            os.kill(router.active_pid, signal.SIGKILL)
    assert tokens == expected
    death = router.deaths[0]
    assert death.restored == 0 and death.note
    assert first_forwards(log)[2] == len(PROMPT) + 11
    assert_killed(router, 1)


def test_dead_backup_process_falls_back_to_rereading(router, log, expected):
    tokens, old = [], router.backup_pid
    for token in router.stream(PROMPT, LIMIT, request_id=fault((1, "hold", 11))):
        tokens.append(token)
        if len(tokens) == 11:
            router._backup._process.kill()
            router._backup._process.join()
            os.kill(router.active_pid, signal.SIGKILL)
    assert tokens == expected
    assert router.deaths[0].restored == 0
    assert first_forwards(log)[2] == len(PROMPT) + 11
    assert router.backup_pid != old  # Replaced, and the next reply is backed up again:
    log.write_text("")
    assert list(router.stream(PROMPT, LIMIT, request_id=fault((1, "sent", 9)))) == expected
    assert first_forwards(log)[2] == 1
    assert_killed(router, 2)


def test_backup_process_killed_without_a_worker_crash(router, expected):
    tokens = []
    for token in router.stream(PROMPT, LIMIT):
        tokens.append(token)
        if len(tokens) == 5:
            os.kill(router.backup_pid, signal.SIGKILL)
    assert tokens == expected
    assert list(router.stream(PROMPT, LIMIT)) == expected
    assert_killed(router, 0)


def segments():
    return sorted(path.name for path in Path("/dev/shm").glob("secondwind-*"))


def test_memory_is_freed_when_a_chat_ends(router, expected):
    before = segments()
    stream = router.stream(PROMPT, LIMIT, request_id=fault((1, "sent", 9)))
    next(stream)
    assert set(segments()) - set(before) == {router.backup_name}
    assert list(stream) == expected[1:]
    assert segments() == before
    abandoned = router.stream(PROMPT, LIMIT)
    next(abandoned)
    abandoned.close()
    assert segments() == before


def test_reply_too_long_for_a_backup_still_reports_its_own_error(router):
    before = segments()
    with pytest.raises(ReplyFailed, match="context length"):
        list(router.stream(PROMPT, 10 ** 9))
    assert segments() == before


SCRIPT = """
import os, signal, sys
sys.path[:0] = [{root!r}, {tests!r}]
from secondwind.router import Router
from tiny import make_varied_model
if __name__ == "__main__":
    router = Router(make_varied_model)
    stream = router.stream([1, 2, 3], 40)
    for _ in range(5): next(stream)
    print(router.backup_name, flush=True)
    os.kill(router.active_pid, signal.SIGKILL)
    for _ in range(5): next(stream)
    if sys.argv[1] == "crash": os.kill(os.getpid(), signal.SIGKILL)
    if sys.argv[1] == "backup": os.kill(router.backup_pid, signal.SIGKILL)
    stream.close()
    router.close()
"""


@pytest.mark.parametrize("ending", ["clean", "backup", "crash"])
def test_nothing_is_left_behind_and_the_tracker_stays_quiet(tmp_path, ending):
    script = tmp_path / "script.py"
    tests = Path(__file__).parent
    script.write_text(SCRIPT.format(root=str(tests.parent), tests=str(tests)))
    result = subprocess.run([sys.executable, str(script), ending], capture_output=True, text=True, timeout=60)
    name = result.stdout.strip()
    assert name.startswith("secondwind-")
    assert result.returncode == (-signal.SIGKILL if ending == "crash" else 0), result.stderr
    deadline = time.monotonic() + 10
    while name in segments() and time.monotonic() < deadline:
        time.sleep(0.05)  # After a router crash, the owner cleans up on its own.
    assert name not in segments()
    assert result.stderr == ""


@pytest.mark.parametrize("status", [0, 1], ids=["pinned", "refused"])
def test_pinned_pages_are_released_and_a_refusal_is_harmless(filled, model, monkeypatch, status):
    segment, ids, _ = filled
    calls = []

    class Runtime:  # Stands in for the CUDA runtime.
        def cudaHostRegister(self, pointer, size, flags):
            calls.append(("pin", pointer))
            return status

        def cudaHostUnregister(self, pointer):
            calls.append(("unpin", pointer))

    monkeypatch.setattr(torch.cuda, "cudart", Runtime)
    backup = KVBackup(segment.shm.name, "chat", model.cache_spec(), CAPACITY, pin=True)
    pointer = backup.records.data_ptr()
    assert backup.restore(ids + [0], model.create_cache(CAPACITY)) == len(ids)
    backup.close()
    assert calls == [("pin", pointer), ("unpin", pointer)][:2 - status]


@pytest.mark.parametrize("point", ["no_memory_save", "no_memory_restore"])
def test_running_out_of_gpu_memory_for_a_backup_does_not_stop_the_reply(expected, point):
    """The first worker dies at token 12. The backup is short of memory in one of the two workers."""
    attempt = 1 if point == "no_memory_save" else 2
    with Router(make_varied_model, target=faulty_serve) as router:
        name = fault((1, "sent", 12), (attempt, point, 5))
        assert list(router.stream(PROMPT, LIMIT, request_id=name)) == expected
        assert_killed(router, 1)
        assert router.deaths[0].restored == (len(PROMPT) + 4 if attempt == 1 else 0)  # Up to the last save that worked.
