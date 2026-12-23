"""How the router tells a stuck worker from a slow one.

A worker shows two signs of life, as times on the clock that all processes share:
  alive     written by a small thread. It stops only when the whole process stops, for
            example after SIGSTOP. A long prefill does not hold it up.
  progress  written as each layer of the model starts. It stops if the main thread hangs
            while the process still runs.
They are plain numbers in memory, not messages: a stopped worker cannot leave half a
message or a held lock behind, and the router reads them without waiting.
"""
import os
import threading
import time
from multiprocessing.sharedctypes import RawArray

BEAT = 0.1             # seconds between beats of the thread
FROZEN_AFTER = 3.0     # no beat for this long: the process is not running
STALLED_AFTER = 60.0   # busy, but no new layer for this long; one layer of a huge prefill is far quicker
STARTUP_LIMIT = 120.0  # importing and loading cannot beat reliably, so a start only has a time limit


def new_heartbeat():
    """[alive, progress]. Aligned 8-byte stores, so a reader never sees half a value."""
    return RawArray("d", 2)


def start_beating(heartbeat):
    """Beat for as long as the router lives. Without it, end the worker, even if its main thread hangs."""
    router = os.getppid()

    def beat():
        while os.getppid() == router:
            heartbeat[0] = time.monotonic()
            time.sleep(BEAT)
        os._exit(1)
    threading.Thread(target=beat, daemon=True).start()


def report_progress(heartbeat, model):
    def layer_starts(*_):
        heartbeat[1] = time.monotonic()
    for layer in model.model.layers:
        layer.register_forward_pre_hook(layer_starts)


def why_stuck(worker, now, trusted_since, frozen_after):
    """Return why the worker counts as stuck, or None. Silence before `trusted_since` is ignored."""
    def silence(last):
        return now - max(last, trusted_since)

    if not worker.ready:
        return "did not start in time" if silence(worker.started_at) > STARTUP_LIMIT else None
    if silence(worker.heartbeat[0]) > frozen_after:
        return f"gave no sign of life for {frozen_after:g} s"
    if not worker.idle and silence(max(worker.heartbeat[1], worker.busy_since)) > STALLED_AFTER:
        return f"made no progress for {STALLED_AFTER:g} s"
