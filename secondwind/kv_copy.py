"""The worker's side of a KV backup: check it, restore from it, and append to it."""
from multiprocessing.shared_memory import SharedMemory

import torch

from secondwind.backup import Layout, Segment, make_metadata


class KVBackup:
    """One chat's segment, mapped into this worker.

    Raises ValueError if the segment does not belong to this request, model, dtype and shape.
    Everything works on whole ranges of positions at once: a loop over thousands of
    positions would cost more than the copy itself.
    """

    def __init__(self, name, request_id, spec, capacity):
        # track=False: with tracking, this process would register the segment as its own
        # to clean up, although only the backup process may remove it.
        self.segment = Segment(SharedMemory(name, track=False))
        self.capacity = capacity
        self.tokens = self.checksums = self.records = self.words = None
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
            self.words = view(layout.records, size, torch.int64).view(capacity, -1)
            # Powers of an odd number are odd, so changing any single word changes the sum.
            self.factors = torch.full((self.words.shape[1] + 2,), 0x9E3779B97F4A7C1 | 1, dtype=torch.int64).cumprod(0)
        except BaseException:
            self.close()
            raise

    def _checksums(self, start, end):
        """One 64-bit sum per position over its KV bytes, its index and its token.

        Index and token are included so a valid record in the wrong place is caught. This
        finds accidents, such as a torn copy. It is no protection against a forger.
        """
        positions = torch.arange(start, end)
        return ((self.words[start:end] * self.factors[2:]).sum(1)
                + (positions + 1) * self.factors[0] + self.tokens[start:end] * self.factors[1])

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
        damaged = (self._checksums(0, count) != self.checksums[:count]).nonzero()
        if len(damaged):
            raise ValueError(f"backup is damaged at position {int(damaged[0])}")
        if count:
            cache.load_prefix(self.records[:count])
        # From here on this worker owns the tail. Do not advertise positions it will rewrite.
        self.publish(count)
        return count

    def save(self, token_ids, cache):
        """Append the positions the cache has gained. Data first, length last."""
        start, end = self.segment.committed, cache.length
        self.write(token_ids, cache, start, end)
        self.publish(end)

    def write(self, token_ids, cache, start, end):
        # cache.records packs all layers into one block first, so a GPU needs one transfer.
        self.records[start:end].copy_(cache.records(start, end))
        self.tokens[start:end] = torch.tensor(token_ids[start:end])
        self.checksums[start:end] = self._checksums(start, end)

    def publish(self, count):
        self.segment.committed = count

    def close(self):
        # Shared memory cannot be unmapped while a tensor still points into it.
        self.tokens = self.checksums = self.records = self.words = None
        self.segment.close()


def open_backup(request, spec, token_ids, cache):
    """Return (backup or None, positions restored, why not). Never raises for a bad backup."""
    if request.backup is None or spec is None:
        return None, 0, "no backup"
    try:
        backup = KVBackup(request.backup, request.request_id, spec, cache.capacity)
    except (OSError, ValueError) as error:
        return None, 0, str(error)
    try:
        restored = backup.restore(token_ids, cache)
        return backup, restored, "" if restored else "backup is empty"
    except ValueError as error:
        backup.publish(0)  # Start the backup again from this worker's own cache.
        return backup, 0, str(error)
