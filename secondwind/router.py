"""Streams one reply at a time from two workers and survives either being killed.

Known limits: if the router itself dies, the log and the reply are lost. A worker that
is alive but stuck is not detected; only a worker that exits is.
"""
import itertools
import multiprocessing
import time
from dataclasses import dataclass
from multiprocessing.connection import wait

from secondwind.detokenizer import IncrementalDecoder
from secondwind.protocol import Done, Failed, Ready, Reply, Token
from secondwind.worker import serve

WORKERS = 2
MAX_ATTEMPTS = 5
MAX_FAILED_STARTS = 3


class ReplyFailed(RuntimeError):
    """The reply could not be finished. The tokens already yielded are still correct."""


class WorkerHandle:
    """A worker process and the router's ends of its two one-way pipes."""

    def __init__(self, target, load):
        # spawn starts a clean interpreter that receives only its own pipe ends. With fork,
        # a worker would inherit the other's pipe and hide its death from the router.
        context = multiprocessing.get_context("spawn")
        commands, self.commands = context.Pipe(duplex=False)
        self.events, events = context.Pipe(duplex=False)
        self.process = context.Process(target=target, args=(load, commands, events), daemon=True)
        self.process.start()
        # Only the worker may hold these ends, or its death would not close the pipe.
        commands.close()
        events.close()
        self.pid = self.process.pid
        self.ready = False
        self.idle = False

    def reap(self):
        """Release a dead worker and return its exit code (-9 after SIGKILL)."""
        self.commands.close()
        self.events.close()
        self.process.join(5)
        if self.process.is_alive():  # It closed its pipe without exiting, so it is useless.
            self.process.kill()
            self.process.join()
        return self.process.exitcode


@dataclass
class Death:
    pid: int
    exitcode: int
    was_active: bool
    logged: int                      # tokens the user had when the worker died
    detected_at: float
    last_token_at: float | None = None
    resumed_at: float | None = None  # first token from the worker that took over

    @property
    def pause(self):
        """Seconds between the last token before the crash and the first one after it."""
        if self.last_token_at is not None and self.resumed_at is not None:
            return self.resumed_at - self.last_token_at


class Router:
    def __init__(self, load, *, tokenizer=None, target=serve, notify=lambda message: None):
        self._load, self._target, self._notify = load, target, notify
        self._tokenizer = tokenizer
        self._ids = itertools.count(1)
        self._failed_starts = 0
        self._busy = False
        self._active = None
        self.workers = []
        self.deaths = []
        self.dropped = 0
        self._refill()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        for worker in self.workers:
            worker.process.kill()
            worker.reap()
        self.workers.clear()

    @property
    def active_pid(self):
        return self._active.pid if self._active else None

    def wait_ready(self):
        """Block until both workers are loaded and idle."""
        self._settle()
        while len(self.workers) < WORKERS or not all(worker.idle for worker in self.workers):
            self._refill()
            worker, message = self._next_event()
            if message is None:
                self._bury(worker)

    def _settle(self):
        """Handle what already arrived, so a worker that died while idle is not given a reply."""
        while self.workers and wait([worker.events for worker in self.workers], timeout=0):
            worker, message = self._next_event()
            if message is None:
                self._bury(worker)
            elif isinstance(message, Token):
                self.dropped += 1

    def stream(self, prompt_ids, max_new_tokens, stop_id=None, request_id=None):
        """Yield each token ID of a greedy reply exactly once, in order."""
        if not prompt_ids or max_new_tokens < 1:
            raise ValueError("Need a nonempty prompt and a positive max_new_tokens")
        if self._busy:
            raise RuntimeError("Only one chat at a time")
        self._busy = True
        try:
            yield from self._run(Reply(request_id or f"reply-{next(self._ids)}",
                                       prompt_ids, max_new_tokens, stop_id))
        finally:
            self._busy, self._active = False, None

    def stream_text(self, prompt, max_new_tokens, stop_id=None, request_id=None):
        """Yield text. Bytes of a split character are held here, so they survive a crash."""
        decoder = IncrementalDecoder(self._tokenizer)
        prompt_ids = self._tokenizer.encode(prompt).ids
        for token in self.stream(prompt_ids, max_new_tokens, stop_id, request_id):
            yield decoder.push(token)
        yield decoder.finish()

    def _run(self, reply):
        self._settle()
        last_token_at, crash = None, None
        while True:
            if self._active is None:
                self._dispatch(reply)
            self._refill()  # After the dispatch: the user is waiting, a replacement can wait.
            worker, message = self._next_event()
            if message is None:
                death = self._bury(worker, reply)
                if death.was_active:
                    self._active = None
                    if reply.complete:
                        return  # Only the worker's Done was lost.
                    if reply.attempt >= MAX_ATTEMPTS:
                        raise ReplyFailed(f"Gave up after {reply.attempt} workers died on this reply")
                    death.last_token_at, crash = last_token_at, death
            elif isinstance(message, Token):
                if not reply.accept(message):  # Logs the token before the user sees it.
                    self.dropped += 1
                    continue
                last_token_at = time.monotonic()
                if crash is not None:
                    crash.resumed_at, crash = last_token_at, None
                yield message.token_id
            elif isinstance(message, (Done, Failed)):
                if not reply.is_current(message):
                    self.dropped += 1
                elif isinstance(message, Failed):
                    raise ReplyFailed(message.reason)
                elif message.count != len(reply.tokens) or not reply.complete:
                    raise ReplyFailed(f"Worker stopped at {message.count} tokens, log has {len(reply.tokens)}")
                else:
                    return

    def _dispatch(self, reply):
        """Give the reply to an idle worker. If none is ready yet, _run tries again later."""
        worker = next((worker for worker in self.workers if worker.idle), None)
        if worker is None:
            return
        self._active, worker.idle = worker, False
        request = reply.next_request()
        if request.attempt > 1:
            self._notify(f"worker {worker.pid} takes over, rereading the prompt and {len(request.logged)} tokens")
        try:
            worker.commands.send(request)
        except BrokenPipeError:
            pass  # It died while idle. Its event pipe reports that next.

    def _next_event(self):
        """Return (worker, message), or (worker, None) once the worker is dead."""
        ready = wait([worker.events for worker in self.workers])[0]
        worker = next(worker for worker in self.workers if worker.events is ready)
        try:
            message = worker.events.recv()
        except (EOFError, OSError):
            # The pipe closes when the process dies. A half-sent message also ends here:
            # recv never returns a message it did not receive in full.
            self.workers.remove(worker)
            return worker, None
        if isinstance(message, Ready):
            worker.ready, self._failed_starts = True, 0
            self._notify(f"worker {worker.pid} is ready")
        if isinstance(message, (Ready, Done, Failed)):
            worker.idle = True
        return worker, message

    def _bury(self, worker, reply=None):
        detected_at = time.monotonic()
        death = Death(worker.pid, worker.reap(), worker is self._active,
                      len(reply.tokens) if reply else 0, detected_at)
        self.deaths.append(death)
        self._notify(f"worker {worker.pid} died (exit code {death.exitcode})")
        if not worker.ready:
            self._failed_starts += 1
            if self._failed_starts >= MAX_FAILED_STARTS:
                self._failed_starts = 0
                raise ReplyFailed(f"{MAX_FAILED_STARTS} workers in a row died while starting")
        return death

    def _refill(self):
        while len(self.workers) < WORKERS:
            self.workers.append(WorkerHandle(self._target, self._load))
