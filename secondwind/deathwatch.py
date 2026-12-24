"""Notice a dead worker before the kernel has finished taking its process apart.

A pipe closes only when the last thread of a killed process is gone, its memory is unmapped
and its files are closed. On a GPU that includes the driver's cleanup. But the first thing the
kernel does for a dying thread is to look at the robust locks it holds: it marks each one
"owner died" and wakes a waiter. So the worker's main thread holds such a lock for life, and
a thread in the router waits for it.

Only the kernel sets that mark, and only when the thread is gone for good. A slow, stopped or
swapped-out worker still holds its lock, so there are no false alarms and no timeout to tune.

What the signal proves: the main thread will never run again. It is the only one that writes to
the event pipe, so everything it sent is in the pipe already and nothing can follow.
What it does not prove: that the worker's GPU memory is free, that a copy its GPU had started
has ended, or that there is an exit code. Those need the pipe's end-of-file or the exit itself.

If a system does not support robust locks, the lock just stays silent and the pipe still closes.
"""
import ctypes
import errno
import os
import pickle
import struct
import threading
import time
from multiprocessing.sharedctypes import RawArray

PROCESS_SHARED = ROBUST = 1  # PTHREAD_PROCESS_SHARED, PTHREAD_MUTEX_ROBUST
# Seconds until a waiting thread looks at the lock again by itself. On Modal, which runs gVisor, the
# mark always came about 1 ms after the kill, but in 18 of 48 crashes the waiter was not woken.
LOOK_UP_EVERY = 0.005

libc = ctypes.CDLL(None, use_errno=True)


class Timespec(ctypes.Structure):
    _fields_ = [("seconds", ctypes.c_long), ("nanoseconds", ctypes.c_long)]


def _check(error):
    if error:
        raise OSError(error, os.strerror(error))


def new_lock():
    """A robust lock in memory that is shared with the worker, which gets it as an argument.

    Keep it, like everything else shared with a worker, until the process has been reaped. Memory
    without a reference is reused, and a dying worker may still write to it.
    """
    lock, attributes = RawArray(ctypes.c_long, 8), (ctypes.c_long * 8)()  # pthread_mutex_t is 40 or 48 bytes
    _check(libc.pthread_mutexattr_init(attributes))
    _check(libc.pthread_mutexattr_setpshared(attributes, PROCESS_SHARED))
    _check(libc.pthread_mutexattr_setrobust(attributes, ROBUST))
    _check(libc.pthread_mutex_init(lock, attributes))
    return lock


def hold(lock):
    """Called once by the worker's main thread, before it says that it is ready. Never released."""
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError("The lock must die with the main thread, so only that thread may hold it")
    # The kernel finds the lock through its address, so the memory must stay mapped until the very end,
    # even while the interpreter shuts down and drops every reference.
    ctypes.pythonapi.Py_IncRef(ctypes.py_object(lock))
    _check(libc.pthread_mutex_lock(lock))


class DeathWatch:
    """Waits for the holder of `lock` to die. Then `fileno()` becomes readable, so wait() can watch it.

    Start it only after the worker holds the lock, which its Ready message proves.
    """

    def __init__(self, lock):
        self._lock, self._stopped, self.dead = lock, False, False
        self._read, self._write = os.pipe()
        threading.Thread(target=self._wait, daemon=True).start()

    def _wait(self):
        try:
            while not self._stopped:
                until = time.time() + LOOK_UP_EVERY
                error = libc.pthread_mutex_timedlock(
                    self._lock, ctypes.byref(Timespec(int(until), int(until % 1 * 1e9))))
                if error == errno.ETIMEDOUT:
                    continue
                self.dead = error == errno.EOWNERDEAD
                if error in (0, errno.EOWNERDEAD):
                    # Leave nothing behind: this thread must not die as the owner of memory that is reused.
                    if self.dead:
                        libc.pthread_mutex_consistent(self._lock)
                    libc.pthread_mutex_unlock(self._lock)
                return
        finally:
            if self.dead or self._stopped:
                os.close(self._write)  # The reading end sees end-of-file.

    def fileno(self):
        return self._read

    def close(self):
        """Stop watching, dead or not. Does not wait for the thread."""
        if not self._stopped:
            self._stopped = True
            os.close(self._read)


class Inbox:
    """Reads a worker's messages without ever waiting for the rest of one.

    Connection.recv blocks on half a message until the pipe closes, which is the delay we want
    to avoid. Here half a message stays in the buffer and is never decoded.
    """

    def __init__(self, connection):
        self._file = connection.fileno()
        os.set_blocking(self._file, False)  # Only this end. The worker's end still blocks when the pipe is full.
        self._buffer = bytearray()

    def read(self):
        """Return (every complete message that has arrived, whether the pipe has closed)."""
        ended = False
        while True:
            try:
                data = os.read(self._file, 1 << 16)
            except BlockingIOError:
                break
            if not data:
                ended = True
                break
            self._buffer += data
        messages, start = [], 0
        while len(self._buffer) - start >= 4:
            # The format of Connection.send: a 4-byte length, or -1 and an 8-byte length, then a pickle.
            size, body = struct.unpack_from("!i", self._buffer, start)[0], start + 4
            if size == -1:
                if len(self._buffer) - body < 8:
                    break
                size, body = struct.unpack_from("!Q", self._buffer, body)[0], body + 8
            if len(self._buffer) - body < size:
                break
            messages.append(pickle.loads(self._buffer[body:body + size]))
            start = body + size
        del self._buffer[:start]
        return messages, ended
