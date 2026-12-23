"""Streams one reply at a time from two workers and survives either being killed or stuck.

A dead worker is noticed because its pipe closes. A stuck one is noticed by its heartbeat and
then killed, so from there on it is an ordinary death. Known limit: if the router itself
dies, the log and the reply are lost.
"""
import fcntl
import itertools
import multiprocessing
import time
from dataclasses import dataclass
from multiprocessing.connection import wait

from secondwind import heartbeat
from secondwind.backup import BackupProcess, Free, Open, remove_orphan
from secondwind.detokenizer import IncrementalDecoder
from secondwind.protocol import Done, Failed, Ready, Reply, Started, Token
from secondwind.worker import serve

WORKERS = 2
MAX_ATTEMPTS = 5
MAX_FAILED_STARTS = 3
CHECK_EVERY = 0.1  # seconds between looks at the heartbeats
COMMAND_PIPE_SIZE = 1 << 20


class ReplyFailed(RuntimeError):
    """The reply could not be finished. The tokens already yielded are still correct."""


class WorkerHandle:
    """A worker process and the router's ends of its two one-way pipes."""

    def __init__(self, target, load, slot):
        self.slot = slot
        # spawn starts a clean interpreter that receives only its own pipe ends. With fork,
        # a worker would inherit the other's pipe and hide its death from the router.
        context = multiprocessing.get_context("spawn")
        commands, self.commands = context.Pipe(duplex=False)
        self.events, events = context.Pipe(duplex=False)
        # A request holds every token of the chat. It must fit in the pipe whole, or sending it
        # to a worker that has just frozen would block the router too.
        fcntl.fcntl(self.commands.fileno(), fcntl.F_SETPIPE_SZ, COMMAND_PIPE_SIZE)
        self.heartbeat = heartbeat.new_heartbeat()
        self.process = context.Process(target=target, args=(load, commands, events, self.heartbeat), daemon=True)
        self.process.start()
        # Only the worker may hold these ends, or its death would not close the pipe.
        commands.close()
        events.close()
        self.pid = self.process.pid
        self.ready = False
        self.spec = None
        self.idle = False
        self.started_at = self.busy_since = time.monotonic()
        self.stuck = ""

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
    slot: int
    logged: int                      # tokens the user had when the worker died
    detected_at: float               # when its pipe reported the end
    last_token_at: float | None = None
    started_at: float | None = None  # the next worker had the backup loaded, or went without
    resumed_at: float | None = None  # first token from the worker that took over
    restored: int | None = None      # positions that worker took from the backup
    reread: int | None = None        # positions it had to process again
    note: str = ""                   # why nothing was restored
    stuck: str = ""                  # why the router killed it, if it did

    @property
    def pause(self):
        """Seconds between the last token before the crash and the first one after it."""
        if self.last_token_at is not None and self.resumed_at is not None:
            return self.resumed_at - self.last_token_at


class Router:
    """`load` returns the model and runs in each worker. Give one per worker to use two GPUs.

    `use_backup` may be changed between replies. It needs `backup=True` to have an effect.
    `frozen_after` is how many seconds a worker may show no sign of life before it is killed.
    """

    def __init__(self, load, *, tokenizer=None, target=serve, backup=True, notify=lambda message: None,
                 frozen_after=heartbeat.FROZEN_AFTER):
        self._loads = list(load) if isinstance(load, (list, tuple)) else [load] * WORKERS
        if len(self._loads) != WORKERS:
            raise ValueError(f"Need one load function or {WORKERS}")
        if frozen_after < 1:
            raise ValueError("frozen_after must be at least 1 second, or a busy machine looks like a frozen worker")
        self._closed = False
        self._target, self._notify = target, notify
        self.use_backup = backup
        self._frozen_after = frozen_after
        self._checked_at = self._trusted_since = time.monotonic()
        self._tokenizer = tokenizer
        self._ids = itertools.count(1)
        self._failed_starts = 0
        self._busy = False
        self._active = None
        self.workers = []
        self.deaths = []
        self.dropped = 0
        self._backup = BackupProcess() if backup else None
        self.backup_name = None  # The current chat's segment.
        self._refill()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        """Stop everything. A reply that is still being read ends with ReplyFailed."""
        self._closed = True
        for worker in self.workers:
            worker.process.kill()
            worker.reap()
        self.workers.clear()
        if self._backup is not None:
            self._free_backup()
            self._backup.stop()
            self._backup = None

    @property
    def active_pid(self):
        return self._active.pid if self._active else None

    @property
    def backup_pid(self):
        return self._backup.pid if self._backup else None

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
            self._free_backup()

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
            if crash is None or self._active is None:
                self._refill()  # Not during a recovery: the user is waiting, a replacement can wait.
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
            elif isinstance(message, Started):
                if crash is not None and reply.is_current(message):
                    crash.started_at = time.monotonic()
                    crash.restored, crash.note = message.restored, message.note
                    crash.reread = len(reply.prompt_ids) + len(reply.tokens) - message.restored
                    self._notify(f"worker {worker.pid} restored {crash.restored} tokens from the backup"
                                 f" and processes {crash.reread}")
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
        self._active, worker.idle, worker.busy_since = worker, False, time.monotonic()
        request = reply.next_request(self._open_backup(reply, worker))
        if request.attempt > 1:
            self._notify(f"worker {worker.pid} takes over after {len(request.logged)} tokens")
        try:
            worker.commands.send(request)
        except BrokenPipeError:
            pass  # It died while idle. Its event pipe reports that next.

    def _open_backup(self, reply, worker):
        """Return the name of the chat's segment, or None to go on without a backup."""
        if self._backup is None or not self.use_backup or worker.spec is None:
            return None
        if not self._backup.alive():
            self._replace_backup()
        if self.backup_name is None:
            capacity = len(reply.prompt_ids) + reply.max_new_tokens - 1
            try:
                opened = self._backup.call(Open(reply.request_id, worker.spec, capacity))
            except OSError:
                self._replace_backup()
                return None
            self.backup_name = opened.name
            if opened.name is None:
                self._notify(f"no backup for this reply: {opened.reason}")
        return self.backup_name

    def _free_backup(self):
        if self.backup_name is not None:
            try:
                self._backup.call(Free(self.backup_name))
            except OSError:
                self._replace_backup()
            self.backup_name = None

    def _replace_backup(self):
        """The owner died, so its segment can no longer be trusted to be managed. Drop it."""
        self._notify(f"backup process {self._backup.pid} died")
        self._backup.stop()
        if self.backup_name is not None:
            remove_orphan(self.backup_name)
            self.backup_name = None
        self._backup = BackupProcess()

    def _next_event(self):
        """Return (worker, message), or (worker, None) once the worker is dead."""
        if self._closed:
            raise ReplyFailed("The router was closed")
        while True:
            ready = wait([worker.events for worker in self.workers], timeout=CHECK_EVERY)
            self._kill_stuck_workers()
            if ready:
                ready = ready[0]
                break
        worker = next(worker for worker in self.workers if worker.events is ready)
        try:
            message = worker.events.recv()
        except (EOFError, OSError):
            # The pipe closes when the process dies. A half-sent message also ends here:
            # recv never returns a message it did not receive in full.
            self.workers.remove(worker)
            return worker, None
        if isinstance(message, Ready):
            worker.ready, worker.spec, self._failed_starts = True, message.spec, 0
            self._notify(f"worker {worker.pid} is ready")
        if isinstance(message, (Ready, Done, Failed)):
            worker.idle = True
        return worker, message

    def _kill_stuck_workers(self):
        """SIGKILL also ends a stopped process. Its pipe then closes, which _next_event reports."""
        now = time.monotonic()
        since_check = now - self._checked_at
        if since_check < CHECK_EVERY:
            return
        self._checked_at = now
        if since_check > self._frozen_after / 2:
            # Nobody asked for a token for a while, or the whole program was paused, workers
            # included. Give everyone the full time again instead of blaming them for the gap.
            self._trusted_since = now
        for worker in self.workers:
            if not worker.stuck:
                worker.stuck = heartbeat.why_stuck(worker, now, self._trusted_since, self._frozen_after) or ""
                if worker.stuck:
                    self._notify(f"worker {worker.pid} {worker.stuck}, killing it")
                    worker.process.kill()

    def _bury(self, worker, reply=None):
        detected_at = time.monotonic()
        death = Death(worker.pid, worker.reap(), worker is self._active, worker.slot,
                      len(reply.tokens) if reply else 0, detected_at,
                      stuck=worker.stuck)
        self.deaths.append(death)
        self._notify(f"worker {worker.pid} died (exit code {death.exitcode})")
        if not worker.ready:
            self._failed_starts += 1
            if self._failed_starts >= MAX_FAILED_STARTS:
                self._failed_starts = 0
                raise ReplyFailed(f"{MAX_FAILED_STARTS} workers in a row died while starting")
        return death

    def _refill(self):
        """Start a worker in every empty slot. A slot keeps its load function, and so its GPU."""
        if self._closed:
            raise ReplyFailed("The router was closed")
        for slot in sorted(set(range(WORKERS)) - {worker.slot for worker in self.workers}):
            self.workers.append(WorkerHandle(self._target, self._loads[slot], slot))
