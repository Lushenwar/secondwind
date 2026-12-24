"""Shared memory for KV backups, and the process that owns it.

One segment per chat. Workers write into it directly; the owner only creates and
removes segments, so killing a worker cannot remove or invalidate one. This module
does not import torch, which keeps the owner small and quick to start.

    header     magic, committed length, checksummed JSON (request, model, dtype, shape)
    token IDs  one int64 per position
    checksums  one int64 per position
    records    the keys and values of every layer, one contiguous record per position
"""
import fcntl
import json
import multiprocessing
import os
import secrets
import signal
import struct
import sys
import time
import zlib
from multiprocessing import resource_tracker
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
from typing import NamedTuple

MAGIC = b"SWKV0003"  # Since 3, the owner holds a lock on the file for as long as the segment is in use.
HEADER = 4096
FREE_TIMEOUT = 0.5  # seconds
REPLY_TIMEOUT = 5
SHM = Path("/dev/shm")
PREFIX = "secondwind-"
UNFINISHED_AFTER = 60  # seconds after which a segment without a lock and without a header is abandoned


class Open(NamedTuple):
    """Router to owner: create a segment. The answer is an Opened."""
    request_id: str
    spec: dict
    capacity: int


class Opened(NamedTuple):
    name: str | None
    reason: str = ""


class Free(NamedTuple):
    """Router to owner: remove a segment. The answer is None.

    After the answer the name is gone and nobody can attach any more. The pages themselves are
    given back right after it, before the owner looks at the next request.
    """
    name: str


class Layout:
    """Byte offsets for `capacity` positions."""

    def __init__(self, spec, capacity):
        self.tokens = HEADER
        self.checksums = self.tokens + 8 * capacity
        self.records = -(-(self.checksums + 8 * capacity) // 4096) * 4096
        self.size = self.records + spec["record_bytes"] * capacity


class Segment:
    """The header of a mapped segment. `lock` is the owner's locked file, and None in a worker."""

    def __init__(self, shm, lock=None):
        self.shm = shm
        self._lock = lock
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
        if self._lock is not None:
            os.close(self._lock)
            self._lock = None


def make_metadata(request_id, spec, capacity):
    return {"request_id": request_id, "capacity": capacity, **spec}


def create_segment(request, available=None):
    """Create a segment and reserve its memory. `available` is how many bytes it may take."""
    if request.capacity > request.spec["max_positions"]:
        raise ValueError("the reply is longer than the model's context")
    size = Layout(request.spec, request.capacity).size
    if available is not None and size > available:
        raise ValueError(f"backup memory limit reached: {size / 1e6:.1f} MB needed, {available / 1e6:.1f} MB left")
    shm, file = SharedMemory(PREFIX + secrets.token_hex(6), create=True, size=size), None
    try:
        file = os.open(SHM / shm.name, os.O_RDWR)
        # Held until the segment is closed or this process dies, and taken before the header is
        # written. So a segment with a header and without a lock has lost its owner.
        fcntl.flock(file, fcntl.LOCK_EX)
        # Reserve every page now. If /dev/shm were full, a later write would kill the worker with SIGBUS.
        os.posix_fallocate(file, 0, size)
        segment = Segment(shm, file)
        segment.write_metadata(make_metadata(*request))
        return segment
    except BaseException:
        shm.unlink()
        if file is not None:
            os.close(file)
        shm.close()
        raise


def remove_leftovers():
    """Remove segments whose owner was killed together with its router.

    The kernel drops a lock when its process dies, however it dies. Unlike a stored process ID
    this cannot be confused by a reused ID, or by an owner in another container that shares
    /dev/shm. Segments of other formats are left alone: their owners may not use locks.
    """
    for path in SHM.glob(PREFIX + "*"):
        try:
            file = os.open(path, os.O_RDONLY)
        except OSError:
            continue  # Just removed, or another user's.
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            header, age = os.pread(file, len(MAGIC), 0), time.time() - os.fstat(file).st_mtime
            # Without a header it may be a segment that its owner is about to lock.
            if header == MAGIC or (header.strip(b"\0") == b"" and age > UNFINISHED_AFTER):
                path.unlink()
        except OSError:
            pass  # Locked, so its owner is alive.
        finally:
            os.close(file)


def own_segments(commands, events, max_bytes=None):
    """Main loop of the owner process. When the router goes away, remove everything."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    for number in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(number, lambda *_: sys.exit(0))  # Clean up first, below.
    if max_bytes is None:
        filesystem = os.statvfs(SHM)
        max_bytes = filesystem.f_blocks * filesystem.f_frsize // 2
    segments = {}
    try:
        remove_leftovers()
        while True:
            request = commands.recv()
            if isinstance(request, Free):
                segment = segments.pop(request.name, None)
                if segment is not None:
                    segment.shm.unlink()
                events.send(None)
                # Giving back hundreds of megabytes takes a while. The router need not wait for it.
                if segment is not None:
                    segment.close()
                continue
            try:
                segment = create_segment(request, max_bytes - sum(each.shm.size for each in segments.values()))
            except (OSError, ValueError) as error:
                events.send(Opened(None, str(error)))
            else:
                segments[segment.shm.name] = segment
                events.send(Opened(segment.shm.name))
    except (EOFError, BrokenPipeError):
        pass
    finally:
        for number in (signal.SIGTERM, signal.SIGHUP):
            signal.signal(number, signal.SIG_IGN)
        for segment in segments.values():
            segment.shm.unlink()  # Before closing, which drops the lock.
            segment.close()


def remove_orphan(name):
    """Unlink a segment whose owner was killed. Attaching tracked keeps the resource tracker's list right."""
    try:
        shm = SharedMemory(name)
    except FileNotFoundError:
        return
    shm.close()
    try:
        shm.unlink()
    except FileNotFoundError:  # Another owner has just started and removed it as a leftover.
        resource_tracker.unregister(shm._name, "shared_memory")


class BackupProcess:
    """The router's handle on the owner process.

    All segments together may take `max_bytes`, by default half of /dev/shm. A chat that does
    not fit is refused, with the reason, and goes on without a backup.
    """

    def __init__(self, max_bytes=None):
        context = multiprocessing.get_context("spawn")
        commands, self._commands = context.Pipe(duplex=False)
        self._events, events = context.Pipe(duplex=False)
        self._process = context.Process(target=own_segments, args=(commands, events, max_bytes), daemon=True)
        self._process.start()
        commands.close()
        events.close()
        self.pid = self._process.pid
        self._unread = 0  # answers that nobody waited for

    def alive(self):
        # The owner only speaks when spoken to, so anything else to read here is end-of-file.
        try:
            while self._unread and self._events.poll(0):
                self._events.recv()
                self._unread -= 1
        except (EOFError, OSError):
            return False
        return bool(self._unread) or not self._events.poll(0)

    def free(self, name):
        """Give a segment back. An owner that hangs is not waited for: the other chats are being written."""
        self._commands.send(Free(name))
        self._unread += 1
        if self._unread == 1 and self._events.poll(FREE_TIMEOUT) and not self.alive():
            raise BrokenPipeError("The backup process is gone")

    def call(self, request):
        """Return the owner's answer. Raise OSError if it is dead or does not answer in time."""
        try:
            self._commands.send(request)
            while self._events.poll(REPLY_TIMEOUT):
                if self._unread:
                    self._events.recv()
                    self._unread -= 1
                    continue
                return self._events.recv()
        except EOFError:
            pass
        raise BrokenPipeError("The backup process is gone")

    def stop(self, patience=REPLY_TIMEOUT):
        """Close the pipes, which tells a healthy owner to clean up and exit."""
        self._commands.close()
        self._events.close()
        self._process.join(patience)
        if self._process.is_alive():
            self._process.kill()
            self._process.join()
