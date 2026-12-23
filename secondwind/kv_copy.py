"""The worker's side of a KV backup: check it, restore from it, and append to it."""
import struct
import zlib
from multiprocessing.shared_memory import SharedMemory

import torch

from secondwind.backup import Layout, Segment, make_metadata


class KVBackup:
    """One chat's segment, mapped into this worker.

    Raises ValueError if the segment does not belong to this request, model, dtype and shape.
    """

    def __init__(self, name, request_id, spec, capacity):
        # track=False: with tracking, this process would register the segment as its own
        # to clean up, although only the backup process may remove it.
        self.segment = Segment(SharedMemory(name, track=False))
        self.capacity = capacity
        self._views = []
        self.records = None
        try:
            found, wanted = self.segment.read_metadata(), make_metadata(request_id, spec, capacity)
            if found != wanted:
                wrong = sorted(key for key in found.keys() | wanted.keys() if found.get(key) != wanted.get(key))
                raise ValueError(f"backup has a different {', '.join(wrong)}")
            layout = Layout(spec, capacity)
            buffer = self.segment.shm.buf
            if len(buffer) < layout.size:
                raise ValueError("backup is too small")
            self.tokens = self._view(buffer[layout.tokens:layout.tokens + 8 * capacity].cast("q"))
            self.checksums = self._view(buffer[layout.checksums:layout.checksums + 4 * capacity].cast("I"))
            self.bytes = self._view(buffer[layout.records:layout.size])
            self.record_bytes = spec["record_bytes"]
            self.records = torch.frombuffer(self.bytes, dtype=getattr(torch, spec["dtype"])).view(
                capacity, *spec["record_shape"])
        except BaseException:
            self.close()
            raise

    def _view(self, view):
        self._views.append(view)
        return view

    def _checksum(self, position):
        start = position * self.record_bytes
        # Covers the position and token too, so a valid record in the wrong place is caught.
        label = zlib.crc32(struct.pack("<qq", position, self.tokens[position]))
        return zlib.crc32(self.bytes[start:start + self.record_bytes], label)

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
        for position in range(count):
            if self._checksum(position) != self.checksums[position]:
                raise ValueError(f"backup is damaged at position {position}")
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
        self.records[start:end].copy_(cache.records(start, end))
        for position in range(start, end):
            self.tokens[position] = token_ids[position]
            self.checksums[position] = self._checksum(position)

    def publish(self, count):
        self.segment.committed = count

    def close(self):
        # Shared memory cannot be unmapped while anything still points into it.
        self.records = None
        for view in reversed(self._views):
            view.release()
        self._views.clear()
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
