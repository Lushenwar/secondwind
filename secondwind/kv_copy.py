"""The worker's side of a KV backup: check it, restore from it, and append to it."""
from functools import lru_cache
from multiprocessing.shared_memory import SharedMemory

import torch

from secondwind.backup import Layout, Segment, make_metadata


@lru_cache
def _factors(count, device):
    # Powers of an odd number are odd, so changing any single word changes the sum.
    return torch.full((count,), 0x9E3779B97F4A7C1, dtype=torch.int64, device=device).cumprod(0)


def checksums(records, tokens, start):
    """One 64-bit sum per position over its KV bytes, its index and its token, on the records' device.

    Index and token are included so a valid record in the wrong place is caught. This
    finds accidents, such as a torn copy. It is no protection against a forger.
    """
    words = records.flatten(1).view(torch.int64)
    factors = _factors(words.shape[1] + 2, records.device)
    positions = torch.arange(start + 1, start + 1 + len(records), device=records.device)
    return ((words * factors[2:]).sum(1) + positions * factors[0] + tokens.to(records.device) * factors[1]).cpu()


class KVBackup:
    """One chat's segment, mapped into this worker.

    Raises ValueError if the segment does not belong to this request, model, dtype and shape.
    Everything works on whole ranges of positions at once: a loop over thousands of
    positions would cost more than the copy itself.
    """

    def __init__(self, name, request_id, spec, capacity, pin=False):
        # track=False: with tracking, this process would register the segment as its own
        # to clean up, although only the backup process may remove it.
        self.segment = Segment(SharedMemory(name, track=False))
        self.request_id = request_id
        self.capacity = capacity
        self.tokens = self.checksums = self.records = self.pinned = None
        try:
            found, wanted = self.segment.read_metadata(), make_metadata(request_id, spec, capacity)
            if found != wanted:
                wrong = sorted(key for key in found.keys() | wanted.keys() if found.get(key) != wanted.get(key))
                raise ValueError(f"backup has a different {', '.join(wrong)}")
            layout = Layout(spec, capacity)
            buffer = self.segment.shm.buf
            if len(buffer) < layout.size:
                raise ValueError("backup is too small")

            def view(start, size, dtype):
                return torch.frombuffer(buffer, dtype=dtype, offset=start, count=size // dtype.itemsize)

            size = spec["record_bytes"] * capacity
            self.tokens = view(layout.tokens, 8 * capacity, torch.int64)
            self.checksums = view(layout.checksums, 8 * capacity, torch.int64)
            self.records = view(layout.records, size, getattr(torch, spec["dtype"])).view(capacity, *spec["record_shape"])
            if pin:
                # Lets the GPU read and write these pages directly. On an L4 that more than halves
                # the copy time, even counting this call. If it is refused, plain copies still work.
                if int(torch.cuda.cudart().cudaHostRegister(self.records.data_ptr(), size, 0)) == 0:
                    self.pinned = self.records.data_ptr()
        except BaseException:
            self.close()
            raise

    def restore(self, token_ids, cache):
        """Load the usable prefix into an empty cache and return its length.

        The last token is never restored: it must run through the model to give the next one.
        Raises ValueError, leaving the cache empty, if anything does not check out.
        """
        committed = self.segment.committed
        if not 0 <= committed <= self.capacity:
            raise ValueError(f"impossible backup length {committed}")
        # The dead worker may have saved a token that never reached the router's log.
        count = min(committed, len(token_ids) - 1)
        if self.tokens[:count].tolist() != token_ids[:count]:
            raise ValueError("backup holds different tokens")
        # Checked after the copy to the model's device, where it is fast and also covers that copy.
        records = self.records[:count].to(cache.device)
        damaged = (checksums(records, self.tokens[:count], 0) != self.checksums[:count]).nonzero()
        if len(damaged):
            raise ValueError(f"backup is damaged at position {int(damaged[0])}")
        if count:
            cache.load_prefix(records)
        # From here on this worker owns the tail. Do not advertise positions it will rewrite.
        self.publish(count)
        return count

    def save(self, token_ids, cache):
        """Append the positions the cache has gained. Data first, length last."""
        # cache.records packs all layers into one block first, so a GPU needs one transfer.
        start, end = self.segment.committed, cache.length
        self.write(token_ids, cache.records(start, end), start, end)
        self.publish(end)

    def write(self, token_ids, records, start, end):
        self.records[start:end].copy_(records)
        self.tokens[start:end] = torch.tensor(token_ids[start:end])
        if end - start == 1:
            records = self.records[start:end]  # For one position a GPU would only add latency.
        self.checksums[start:end] = checksums(records, self.tokens[start:end], start)

    def publish(self, count):
        self.segment.committed = count

    def close(self):
        # Shared memory cannot be unmapped while a tensor still points into it.
        self.tokens = self.checksums = self.records = None
        if self.pinned is not None:
            torch.cuda.cudart().cudaHostUnregister(self.pinned)
            self.pinned = None
        self.segment.close()


def save_all(saves):
    """Save [(backup, token IDs, row), ...] after one pass and return whether each one worked.

    Each chat is written and then published on its own, so a kill in between leaves every
    segment valid. Running out of GPU memory costs a chat its backup, never its reply.
    """
    saved = []
    for backup, token_ids, row in saves:
        try:
            backup.save(token_ids, row)
            saved.append(True)
        except torch.OutOfMemoryError:
            saved.append(False)
    return saved


def open_backup(request, spec, token_ids, cache):
    """Return (backup or None, positions restored, why not). Never raises for a bad backup."""
    if request.backup is None or spec is None:
        return None, 0, "no backup"
    try:
        backup = KVBackup(request.backup, request.request_id, spec, cache.capacity,
                          pin=cache.device.type == "cuda")
    except (OSError, ValueError) as error:
        return None, 0, str(error)
    try:
        restored = backup.restore(token_ids, cache)
        return backup, restored, "" if restored else "backup is empty"
    except (ValueError, torch.OutOfMemoryError) as error:
        backup.publish(0)  # Start the backup again from this worker's own cache.
        return backup, 0, str(error)
