"""The worker's side of a KV backup: check it, restore from it, and append to it."""
from functools import lru_cache
from multiprocessing.shared_memory import SharedMemory

import torch

from secondwind.backup import Layout, Segment, make_metadata

CHECK_AT_ONCE = 2048  # positions


@lru_cache
def _factors(count, device):
    # Powers of an odd number are odd, so changing any single word changes the sum.
    return torch.full((count,), 0x9E3779B97F4A7C1, dtype=torch.int64, device=device).cumprod(0)


def checksums(records, tokens, start):
    """One 64-bit sum per position over its KV bytes, its index and its token, on the records' device.

    `start` is the first index, or a tensor with every index. Index and token are included so
    a valid record in the wrong place is caught. This finds accidents, such as a torn copy.
    It is no protection against a forger.
    """
    device = records.device
    words = records.flatten(1).view(torch.int64)
    factors = _factors(words.shape[1] + 2, device)
    if not isinstance(start, torch.Tensor):
        start = torch.arange(start, start + len(records))
    # In parts, because the products take as much memory as the records. Small parts cost time.
    sums = torch.cat([(part * factors[2:]).sum(1) for part in words.split(CHECK_AT_ONCE)])
    return (sums + (start.to(device) + 1) * factors[0] + tokens.to(device) * factors[1]).cpu()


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
        # There is only one writer now, because the router reaps the last one before it hands the chat
        # over. A process can be reaped only after all its threads have ended and its files, the GPU
        # among them, are closed, so none of its copies can still be under way.
        # Were it handed over earlier, a late copy could only reach positions from the old committed
        # length on. Those are not restored here, and one that lands on what this worker saves later
        # no longer fits its checksum. That costs the backup at the next crash, never a wrong token.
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
        """Copy the data and its checksums. If `records` already has a `checksums` attribute, it is used."""
        if end - start == 1:
            records = records.cpu()  # For one position a GPU would only add latency.
        tokens = torch.tensor(token_ids[start:end])
        self.records[start:end].copy_(records)
        self.tokens[start:end] = tokens
        # Taken from the source, not from the segment, so that a disturbed copy is caught as well.
        sums = getattr(records, "checksums", None)
        self.checksums[start:end] = checksums(records, tokens, start) if sums is None else sums

    def publish(self, count):
        self.segment.committed = count

    def close(self):
        # Shared memory cannot be unmapped while a tensor still points into it.
        self.tokens = self.checksums = self.records = None
        if self.pinned is not None:
            torch.cuda.cudart().cudaHostUnregister(self.pinned)
            self.pinned = None
        self.segment.close()


def newest_records(saves):
    """Bring the newest record of every chat to the CPU in one transfer. Return {index in saves: record}.

    Chats that need more than their newest position are left out, as are rows without a shared
    engine, and everyone if there is no memory for the transfer. They are saved one by one.
    """
    joint = [index for index, (backup, _, row) in enumerate(saves)
             if hasattr(row, "engine") and backup.segment.committed == row.length - 1]
    if len(joint) < 2:
        return {}
    rows = [saves[index][2] for index in joint]
    try:
        block = rows[0].engine.last_records(rows).cpu()
    except torch.OutOfMemoryError:
        return {}
    positions = [row.length - 1 for row in rows]
    tokens = [saves[index][1][position] for index, position in zip(joint, positions)]
    records = block.split(1)
    for record, sums in zip(records, checksums(block, torch.tensor(tokens), torch.tensor(positions)).split(1)):
        record.checksums = sums
    return dict(zip(joint, records))


def save_all(saves):
    """Save [(backup, token IDs, row), ...] after one pass and return whether each one worked.

    Each chat is written and then published on its own, so a kill in between leaves every
    segment valid. Running out of GPU memory costs a chat its backup, never its reply.
    """
    newest, saved = newest_records(saves), []
    for index, (backup, token_ids, row) in enumerate(saves):
        try:
            if index in newest:
                backup.write(token_ids, newest[index], row.length - 1, row.length)
                backup.publish(row.length)
            else:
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
