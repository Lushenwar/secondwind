"""Shared memory for KV backups, and the process that owns it.

One segment per chat. Workers write into it directly; the owner only creates and
removes segments, so killing a worker cannot remove or invalidate one. This module
does not import torch, which keeps the owner small and quick to start.

    header     magic, committed length, checksummed JSON (request, model, dtype, shape)
    token IDs  one int64 per position
    checksums  one CRC-32 per position
    records    the keys and values of every layer, one contiguous record per position
"""
import json
import multiprocessing
import os
import secrets
import signal
import struct
import zlib
from multiprocessing.shared_memory import SharedMemory
from typing import NamedTuple

MAGIC = b"SWKV0001"
HEADER = 4096
REPLY_TIMEOUT = 5


class Open(NamedTuple):
    """Router to owner: create a segment. The answer is an Opened."""
    request_id: str
    spec: dict
    capacity: int


class Opened(NamedTuple):
    name: str | None
    reason: str = ""


class Free(NamedTuple):
    """Router to owner: remove a segment. The answer is None."""
    name: str


class Layout:
    """Byte offsets for `capacity` positions."""

    def __init__(self, spec, capacity):
        self.tokens = HEADER
        self.checksums = self.tokens + 8 * capacity
        self.records = -(-(self.checksums + 4 * capacity) // 4096) * 4096
        self.size = self.records + spec["record_bytes"] * capacity


class Segment:
    """The header of a mapped segment."""

    def __init__(self, shm):
        self.shm = shm
        self._words = shm.buf[:16].cast("q")

    @property
    def committed(self):
        """Number of leading positions that are completely written."""
        return self._words[1]

    @committed.setter
    def committed(self, count):
        # One aligned 8-byte store: a kill leaves the old value or the new one, never a mix.
        self._words[1] = count

    def write_metadata(self, metadata):
        body = json.dumps(metadata, sort_keys=True).encode()
        if 24 + len(body) > HEADER:
            raise ValueError("Backup metadata is too large")
        self.shm.buf[16:24 + len(body)] = struct.pack("<II", len(body), zlib.crc32(body)) + body
        self.shm.buf[:8] = MAGIC

    def read_metadata(self):
        if self.shm.size < HEADER or bytes(self.shm.buf[:8]) != MAGIC:
            raise ValueError("not a backup segment")
        length, checksum = struct.unpack("<II", self.shm.buf[16:24])
        body = bytes(self.shm.buf[24:min(24 + length, HEADER)])
        if zlib.crc32(body) != checksum:
            raise ValueError("damaged metadata")
        return json.loads(body)

    def close(self):
        self._words.release()
        self.shm.close()


def make_metadata(request_id, spec, capacity):
    return {"request_id": request_id, "capacity": capacity, **spec}


def create_segment(request):
    if request.capacity > request.spec["max_positions"]:
        raise ValueError("the reply is longer than the model's context")
    size = Layout(request.spec, request.capacity).size
    shm = SharedMemory(f"secondwind-{secrets.token_hex(6)}", create=True, size=size)
    try:
        # Reserve every page now. If /dev/shm were full, a later write would kill the worker with SIGBUS.
        file = os.open(f"/dev/shm/{shm.name}", os.O_RDWR)
        try:
            os.posix_fallocate(file, 0, size)
        finally:
            os.close(file)
        segment = Segment(shm)
        segment.write_metadata(make_metadata(*request))
        return segment
    except BaseException:
        shm.close()
        shm.unlink()
        raise


def own_segments(commands, events):
    """Main loop of the owner process. When the router goes away, remove everything."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    segments = {}

    def free(name):
        segment = segments.pop(name, None)
        if segment is not None:
            segment.close()
            segment.shm.unlink()

    try:
        while True:
            request = commands.recv()
            if isinstance(request, Free):
                free(request.name)
                events.send(None)
                continue
            try:
                segment = create_segment(request)
            except (OSError, ValueError) as error:
                events.send(Opened(None, str(error)))
            else:
                segments[segment.shm.name] = segment
                events.send(Opened(segment.shm.name))
    except (EOFError, BrokenPipeError):
        pass
    finally:
        for name in list(segments):
            free(name)


def remove_orphan(name):
    """Unlink a segment whose owner was killed. Attaching tracked keeps the resource tracker's list right."""
    try:
        shm = SharedMemory(name)
    except FileNotFoundError:
        return
    shm.close()
    shm.unlink()


class BackupProcess:
    """The router's handle on the owner process."""

    def __init__(self):
        context = multiprocessing.get_context("spawn")
        commands, self._commands = context.Pipe(duplex=False)
        self._events, events = context.Pipe(duplex=False)
        self._process = context.Process(target=own_segments, args=(commands, events), daemon=True)
        self._process.start()
        commands.close()
        events.close()
        self.pid = self._process.pid

    def alive(self):
        # The owner only speaks when spoken to, so anything to read here is end-of-file.
        return not self._events.poll(0)

    def call(self, request):
        """Return the owner's answer. Raise OSError if it is dead or does not answer in time."""
        try:
            self._commands.send(request)
            if self._events.poll(REPLY_TIMEOUT):
                return self._events.recv()
        except EOFError:
            pass
        raise BrokenPipeError("The backup process is gone")

    def stop(self):
        """Close the pipes, which tells a healthy owner to clean up and exit."""
        self._commands.close()
        self._events.close()
        self._process.join(REPLY_TIMEOUT)
        if self._process.is_alive():
            self._process.kill()
            self._process.join()
