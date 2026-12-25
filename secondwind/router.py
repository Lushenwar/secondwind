"""Streams many replies from one worker and moves them all to a second one if it is killed or stuck.

A dead worker is noticed because the kernel marks the lock of its main thread, or at the latest when
its pipe closes. A stuck one is noticed by its heartbeat and then killed, so from there on it is an
ordinary death. Known limit: if the router itself dies, the logs and the replies are lost.

There are no threads but one that waits for each worker's lock: whoever reads a chat moves all of them forward.
"""
import fcntl
import itertools
import multiprocessing
import os
import struct
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from multiprocessing.connection import wait
from multiprocessing.reduction import ForkingPickler

from secondwind import heartbeat
from secondwind.backup import BackupProcess, Open, remove_orphan
from secondwind.deathwatch import DeathWatch, Inbox, new_lock
from secondwind.detokenizer import IncrementalDecoder
from secondwind.protocol import KV_POSITIONS, MAX_CHATS, Cancel, Done, Failed, Ready, Reply, Started, Token
from secondwind.worker import serve

WORKERS = 2
MAX_ATTEMPTS = 5       # worker deaths in a row, without a new token, after which a chat fails
SUSPECT = 2            # from this many on, a chat is sent only when nobody else is at risk
MAX_FAILED_STARTS = 3
RETRY_START = 60.0     # seconds until the next try, if a standby cannot start but the other worker is fine
CHECK_EVERY = 0.1      # seconds between looks at the heartbeats
REAP_EVERY = 0.005     # seconds between looks at workers that are dead but not gone
REAP_PATIENCE = 5.0    # seconds until the slot of such a worker is used again all the same
COMMAND_PIPE_SIZE = 1 << 20


class ReplyFailed(RuntimeError):
    """The reply could not be finished. The tokens already yielded are still correct."""


class WorkerHandle:
    """A worker process, the router's ends of its two one-way pipes, and the chats it is writing."""

    def __init__(self, target, load, slot):
        self.slot = slot
        # spawn starts a clean interpreter that receives only its own pipe ends. With fork,
        # a worker would inherit the other's pipe and hide its death from the router.
        context = multiprocessing.get_context("spawn")
        commands, self.commands = context.Pipe(duplex=False)
        self.events, events = context.Pipe(duplex=False)
        # Large, so that the requests of a whole recovery usually fit at once.
        fcntl.fcntl(self.commands.fileno(), fcntl.F_SETPIPE_SZ, COMMAND_PIPE_SIZE)
        os.set_blocking(self.commands.fileno(), False)
        self.unsent = bytearray()
        self.heartbeat, self.lock = heartbeat.new_heartbeat(), new_lock()
        self.watch = None  # from Ready on, when the worker holds its lock
        self.inbox, self.messages, self.dead = Inbox(self.events), deque(), False
        self.process = context.Process(target=target, daemon=True,
                                       args=(load, commands, events, self.heartbeat, self.lock))
        self.process.start()
        # Only the worker may hold these ends, or its death would not close the pipe.
        commands.close()
        events.close()
        self.pid = self.process.pid
        self.ready = False
        self.spec = None
        self.chats = {}      # by request ID
        self.cancelled = {}  # request ID: attempt whose last tokens may still be on their way
        self.started_at = self.busy_since = time.monotonic()
        self.stuck = ""

    @property
    def idle(self):
        return self.ready and not self.chats

    def usable(self):
        """Whether chats may be sent to it. A death that was not reported yet counts already."""
        return self.ready and not self.stuck and not self.watch.dead and self.process.is_alive()

    @property
    def signs(self):
        """What to wait for: a message, the end of the pipe, or the early sign of a death."""
        return [self.events] if self.watch is None else [self.events, self.watch]

    def read(self):
        """Take in what has arrived. In this order: once it is dead, everything it ever sent is in the pipe."""
        dead = self.watch is not None and self.watch.dead
        messages, ended = self.inbox.read()
        self.messages += messages
        self.dead = dead or ended

    def queue(self, message):
        """Add a message in the format that Connection.recv reads. `flush` sends it."""
        body = ForkingPickler.dumps(message)
        self.unsent += struct.pack("!i", len(body))
        self.unsent += body

    def flush(self):
        """Send what the pipe has room for. Never waits: a frozen worker would block the router too."""
        try:
            while self.unsent:
                del self.unsent[:os.write(self.commands.fileno(), self.unsent)]
        except BlockingIOError:
            pass
        except BrokenPipeError:
            self.unsent.clear()  # It is dead. Its event pipe reports that next.

    def reap(self):
        """Release a dead worker and return its exit code (-9 after SIGKILL).

        Only now may this handle go: until the process is gone, it may write to the shared heartbeat.
        """
        if self.watch is not None:
            self.watch.close()
        self.commands.close()
        self.events.close()
        self.process.join(5)
        if self.process.is_alive():  # It closed its pipe without exiting, so it is useless.
            self.process.kill()
            self.process.join(5)  # Not forever: a process can hang in a GPU driver.
        return self.process.exitcode


@dataclass
class Recovery:
    """What one worker death meant for one chat."""
    request_id: str
    logged: int                      # tokens in the log when the worker died
    last_token_at: float | None = None
    sent_at: float | None = None     # when the next worker was given the chat
    started_at: float | None = None  # the next worker had the backup loaded, or went without
    resumed_at: float | None = None  # first token from the worker that took over
    restored: int | None = None      # positions that worker took from the backup
    reread: int | None = None        # positions it had to process again
    note: str = ""                   # why nothing was restored

    @property
    def pause(self):
        """Seconds between the last token before the crash and the first one after it."""
        if self.last_token_at is not None and self.resumed_at is not None:
            return self.resumed_at - self.last_token_at


def of_first_chat(name, without_chats=None):
    return property(lambda death: getattr(death.recoveries[0], name) if death.recoveries else without_chats)


@dataclass
class Death:
    pid: int
    was_active: bool                 # it was writing at least one chat
    slot: int
    detected_at: float               # when its pipe reported the end
    stuck: str = ""                  # why the router killed it, if it did
    exitcode: int | None = None
    recoveries: list = field(default_factory=list)  # one Recovery per chat it was writing

    logged = of_first_chat("logged", 0)
    last_token_at = of_first_chat("last_token_at")
    started_at = of_first_chat("started_at")
    resumed_at = of_first_chat("resumed_at")
    restored = of_first_chat("restored")
    reread = of_first_chat("reread")
    note = of_first_chat("note", "")
    pause = of_first_chat("pause")


class Chat(Reply):
    """One reply. Iterate over it to read its tokens; reading one chat moves all of them forward."""

    def __init__(self, router, user, *reply):
        super().__init__(*reply)
        self.user = user
        self.done = False       # nothing more will be written
        self.error = None       # the ReplyFailed that ended it, if one did
        self.worker = None      # who is writing it
        self.backup = None      # name of its segment
        self.refused = False    # there was no room for a backup
        self.strikes = 0        # worker deaths since its last new token
        self.last_token_at = None
        self.cancelled_before = ()  # what its worker had been told to cancel when it got this chat
        self.recovery = None    # set from a worker death until the next new token
        self.unread = deque()   # (number in order of arrival over all chats, token ID)
        self._router = router
        self._read = False      # the reader has seen the end

    def __iter__(self):
        return self

    def __next__(self):
        if self._read:
            raise StopIteration
        self._router._catch_up()
        while not self.unread:
            if self.error is not None:
                raise self.error
            if self.done:
                self._read = True
                raise StopIteration
            self._router._step()
        return self.unread.popleft()[1]

    def take(self):
        """The tokens that arrived since the last read, without waiting. More may follow until `done`."""
        tokens = [token for _, token in self.unread]
        self.unread.clear()
        return tokens

    def close(self):
        """Stop writing it. Tokens that were not read yet are gone, the other chats go on."""
        self._read = True
        self.unread.clear()
        self._router._end(self)


class FairQueue:
    """Chats that wait for a place: users take turns, each user's own chats go in order."""

    def __init__(self):
        self._users = OrderedDict()  # user: deque of chats; the first user is next

    def __bool__(self):
        return bool(self._users)

    def add(self, chat):
        self._users.setdefault(chat.user, deque()).append(chat)

    @property
    def head(self):
        return next(iter(self._users.values()))[0]

    def pop(self):
        """Take the head. Its user goes to the back of the line."""
        user, chats = self._users.popitem(last=False)
        chat = chats.popleft()
        if chats:
            self._users[user] = chats
        return chat

    def discard(self, chat):
        chats = self._users.get(chat.user, ())
        if chat in chats:
            chats.remove(chat)
            if not chats:
                del self._users[chat.user]


def fits(running, chat, max_chats, kv_positions):
    """Whether the chat may join. A worker's KV cache has a row per chat, all as long as the longest."""
    if not running:
        return True
    longest = max(other.capacity for other in [*running, chat])
    return len(running) < max_chats and (len(running) + 1) * longest <= kv_positions


def recovery_order(chat):
    """Shortest first gives the lowest median pause. Suspects go last, the worst one at the very end."""
    return chat.strikes if chat.strikes >= SUSPECT else 0, len(chat.prompt_ids) + len(chat.tokens)


class Router:
    """`load` returns the model and runs in each worker. Give one per worker to use two GPUs.

    One worker writes all chats, up to `max_chats` and `kv_positions`; the other one stands by.
    `use_backup` may be changed between replies. It needs `backup=True` to have an effect.
    `backup_bytes` limits the shared memory of all backups together.
    `frozen_after` is how many seconds a worker may show no sign of life before it is killed.
    All calls must come from one thread.
    """

    def __init__(self, load, *, tokenizer=None, target=serve, backup=True, notify=lambda message: None,
                 frozen_after=heartbeat.FROZEN_AFTER, max_chats=MAX_CHATS, kv_positions=KV_POSITIONS,
                 backup_bytes=None):
        self._loads = list(load) if isinstance(load, (list, tuple)) else [load] * WORKERS
        if len(self._loads) != WORKERS:
            raise ValueError(f"Need one load function or {WORKERS}")
        if frozen_after < 1:
            raise ValueError("frozen_after must be at least 1 second, or a busy machine looks like a frozen worker")
        if max_chats < 1:
            raise ValueError("max_chats must be at least 1")
        self._closed = False
        self._target, self._notify = target, notify
        self.use_backup = backup
        # The last beat may be one interval old when a worker freezes. It gets its full time all the same.
        self._frozen_after = frozen_after + heartbeat.BEAT
        self._max_chats, self._kv_positions, self._backup_bytes = max_chats, kv_positions, backup_bytes
        self._checked_at = self._trusted_since = time.monotonic()
        self._tokenizer = tokenizer
        self._ids = itertools.count(1)
        self._arrivals = itertools.count()
        self._failed_starts, self._failed_start_at = [], 0.0  # The slots of the last starts, if all of them failed.
        self._streaming = False
        self._active = None      # The worker that gets the chats. It stays the active one while it lives.
        self._chats = {}         # Every chat that is not over, by request ID. Each is in one of three places:
        self._queue = FairQueue()  # waiting for its first worker,
        self._recovering = []    # without a new token since its worker died (and maybe on board again),
        self.workers = []        # or on board of a worker, in worker.chats.
        self._dying = []         # (worker, its Death): dead for sure, but the kernel is still taking it apart
        self.deaths = []
        self.dropped = 0
        self._backup = self._start_backup() if backup else None
        self._refill()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        """Stop everything. Whoever still reads a chat gets ReplyFailed."""
        self._closed = True
        for worker in self.workers:
            worker.process.kill()
            worker.reap()
            worker.chats.clear()
        self.workers.clear()
        for worker, death in self._dying:
            death.exitcode = worker.reap()
        self._dying.clear()
        self._active = None
        for chat in list(self._chats.values()):
            chat.worker = None
            self._end(chat, "The router was closed")
        if self._backup is not None:
            self._backup.stop()
            self._backup = None

    @property
    def active_pid(self):
        return self._active.pid if self._active else None

    @property
    def backup_pid(self):
        return self._backup.pid if self._backup else None

    @property
    def backup_name(self):
        """The segment of the only chat (of the oldest one, if there are several)."""
        return next((chat.backup for chat in self._chats.values() if chat.backup), None)

    def wait_ready(self):
        """Block until both workers are loaded and idle, which means that every chat is over."""
        self._failed_starts.clear()
        self._settle()
        while len(self.workers) < WORKERS or not all(worker.idle for worker in self.workers):
            self._step()
            if len(self._failed_starts) >= MAX_FAILED_STARTS:
                raise ReplyFailed(f"{MAX_FAILED_STARTS} workers in a row died while starting")

    # --- What a user of the router calls ------------------------------------------------------

    def submit(self, prompt_ids, max_new_tokens, stop_id=None, request_id=None, user=None):
        """Queue a chat and return it at once. Users take turns when there are more chats than places."""
        if not prompt_ids or max_new_tokens < 1:
            raise ValueError("Need a nonempty prompt and a positive max_new_tokens")
        if self._closed:
            raise ReplyFailed("The router was closed")
        request_id = request_id or f"reply-{next(self._ids)}"
        if request_id in self._chats:
            raise ValueError(f"There is already a chat with the ID {request_id}")
        if not any(worker.ready for worker in self.workers):
            self._failed_starts.clear()  # Whoever asks again gets new attempts to start.
        chat = self._chats[request_id] = Chat(self, user, request_id, prompt_ids, max_new_tokens, stop_id)
        self._queue.add(chat)
        self._advance()
        return chat

    def interleave(self, chats):
        """Yield (chat, token) for all these chats in the order of arrival.

        A chat that fails only sets its `error`. Closing the router raises ReplyFailed.
        """
        chats = list(chats)
        while True:
            self._catch_up()
            unread = [chat for chat in chats if chat.unread]
            if unread:
                chat = min(unread, key=lambda chat: chat.unread[0])
                yield chat, chat.unread.popleft()[1]
            elif all(chat.done for chat in chats):
                return
            else:
                self._step()

    def stream(self, prompt_ids, max_new_tokens, stop_id=None, request_id=None):
        """Yield each token ID of a greedy reply exactly once, in order."""
        if self._streaming:
            raise RuntimeError("Only one chat at a time")
        chat = self.submit(prompt_ids, max_new_tokens, stop_id, request_id)
        self._streaming = True
        try:
            yield from chat
        finally:
            self._streaming = False
            chat.close()

    def stream_text(self, prompt, max_new_tokens, stop_id=None, request_id=None):
        """Yield text. Bytes of a split character are held here, so they survive a crash."""
        decoder = IncrementalDecoder(self._tokenizer)
        prompt_ids = self._tokenizer.encode(prompt).ids
        for token in self.stream(prompt_ids, max_new_tokens, stop_id, request_id):
            yield decoder.push(token)
        yield decoder.finish()

    def poll(self, timeout=0, wake=()):
        """Move everything forward, for a caller that also has other things to do. Read the chats with `take`.

        Waits for something to happen, but at most `timeout` or CHECK_EVERY seconds, and only until one of the
        `wake` files can be read. Call it all the time, also without any chats: it replaces dead workers too.
        """
        self._advance()
        self._worker_for_chats()  # So that active_pid is known before the first chat.
        self._listen(timeout, wake)
        # Only what is here by now: a fast worker could keep this going for long.
        for _ in range(sum(len(worker.messages) + worker.dead for worker in self.workers)):
            self._act()
            self._advance()
        self._worker_for_chats()

    # --- Events -------------------------------------------------------------------------------

    def _catch_up(self):
        """Called for every token that is read. However slowly that happens, and whichever chat it
        is, no pipe stays full: that would stop the worker, and with it all the other chats."""
        if self._closed:
            raise ReplyFailed("The router was closed")
        if time.monotonic() - self._checked_at >= CHECK_EVERY:
            self._settle()

    def _settle(self):
        """Handle what already arrived, without waiting."""
        self._kill_stuck_workers()
        until = time.monotonic() + CHECK_EVERY  # A fast worker could keep this going for long.
        while (any(worker.messages or worker.dead for worker in self.workers)
               or wait([sign for worker in self.workers for sign in worker.signs], timeout=0)):
            self._step()
            if time.monotonic() > until:
                break
        self._advance()

    def _step(self):
        """Send what can be sent, then wait for one message and act on it."""
        self._advance()
        self._act()

    def _act(self):
        worker, message = self._next_event()
        if message is None:
            self._bury(worker)
        else:
            self._handle(worker, message)

    def _advance(self):
        """Do what is possible now. During a recovery users are waiting, so new chats and workers wait.

        Unless no worker can take the chats: then start one even if another is loading, which may be stuck.
        """
        if self._closed:
            raise ReplyFailed("The router was closed")
        self._send_recovering()
        self._reap_dying()
        if not self._recovering:
            self._admit()
        if not self._recovering or self._active is None:
            self._refill()

    def _next_event(self):
        """Return (worker, message), or (worker, None) once the worker is dead."""
        if self._closed:
            raise ReplyFailed("The router was closed")
        self._listen(CHECK_EVERY)
        while not self._has_event():
            self._listen(CHECK_EVERY)
        # The standby has little to say. It must not go unheard because the active one always talks.
        worker = min((worker for worker in self.workers if worker.messages or worker.dead),
                     key=lambda worker: worker is self._active)
        if not worker.messages:
            # Dead, and everything it sent has been handled. Half a message stays in the inbox unread.
            self.workers.remove(worker)
            return worker, None
        message = worker.messages.popleft()
        if isinstance(message, Ready):
            worker.ready, worker.spec = True, message.spec
            self._failed_starts.clear()
            worker.watch = DeathWatch(worker.lock)
            self._notify(f"worker {worker.pid} is ready")
        return worker, message

    def _has_event(self):
        return any(worker.messages or worker.dead for worker in self.workers)

    def _listen(self, timeout, wake=()):
        """Wait up to `timeout` seconds for a sign from a worker, and take in what it sent."""
        for worker in self.workers:
            worker.flush()
        waiting = self._dying or any(worker.unsent for worker in self.workers)  # For room in a pipe.
        ready = wait([*wake, *(sign for worker in self.workers for sign in worker.signs)],
                     timeout=0 if self._has_event() else min(timeout, REAP_EVERY if waiting else CHECK_EVERY))
        self._kill_stuck_workers()
        for worker in self.workers:
            if not worker.dead and any(sign in ready for sign in worker.signs):
                worker.read()
        if self._dying and not self._has_event():
            self._reap_dying()
            if self._free_slots():
                self._advance()  # Nobody else may come by to fill it.

    def _handle(self, worker, message):
        if isinstance(message, Ready):
            return
        now = time.monotonic()
        chat = worker.chats.get(message.request_id)
        if chat is None or not chat.is_current(message):
            self.dropped += not isinstance(message, Started)
        elif isinstance(message, Started):
            # Messages keep their order, so nothing more comes from chats that were cancelled before this one was sent.
            for name, attempt in chat.cancelled_before:
                if worker.cancelled.get(name) == attempt:
                    del worker.cancelled[name]
            chat.cancelled_before = ()
            recovery = chat.recovery
            if recovery is not None:
                recovery.started_at = now
                recovery.restored, recovery.note = message.restored, message.note
                recovery.reread = len(chat.prompt_ids) + len(chat.tokens) - message.restored
                self._notify(f"worker {worker.pid} restored {recovery.restored} tokens from the backup"
                             f" and processes {recovery.reread}")
        elif isinstance(message, Token):
            try:
                new = chat.accept(message)  # Logs the token before the user sees it.
            except RuntimeError as error:   # A gap. The log is right up to here, so end it here.
                self._end(chat, str(error))
                return
            if not new:
                self.dropped += 1
                return
            chat.unread.append((next(self._arrivals), message.token_id))
            chat.last_token_at, chat.strikes = now, 0
            if chat.recovery is not None:
                chat.recovery.resumed_at, chat.recovery = now, None
                self._recovering.remove(chat)
        else:  # Done or Failed: the worker has forgotten the chat.
            del worker.chats[chat.request_id]
            chat.worker = None
            if isinstance(message, Failed):
                self._end(chat, message.reason)
            elif message.count != len(chat.tokens) or not chat.complete:
                self._end(chat, f"Worker stopped at {message.count} tokens, log has {len(chat.tokens)}")
            else:
                self._end(chat)

    def _end(self, chat, error=None):
        """The chat is over: finished, failed or closed by its reader."""
        if chat.done:
            return
        chat.done, chat.error = True, None if error is None else ReplyFailed(error)
        if chat.worker is not None:  # It is still being written.
            chat.worker.queue(Cancel(chat.request_id, chat.attempt))
            chat.worker.flush()
            chat.worker.cancelled[chat.request_id] = chat.attempt
            del chat.worker.chats[chat.request_id]
            chat.worker = None
        self._queue.discard(chat)
        if chat in self._recovering:
            self._recovering.remove(chat)
        # The worker may still write into the segment for a moment. That is harmless: the owner
        # removes its name, and the memory itself goes when nobody maps it any more.
        self._free_backup(chat)
        del self._chats[chat.request_id]

    # --- Sending chats to a worker --------------------------------------------------------------

    def _worker_for_chats(self):
        """The active worker, or a new one if there is none. None if no worker can take chats now."""
        if self._active is None:
            self._active = next((worker for worker in self.workers if worker.usable()), None)
        elif not self._active.usable():
            return None  # Its death is about to be reported. Its chats must be moved first.
        return self._active

    def _send_recovering(self):
        """Give the chats of a dead worker to the next one. If none is ready yet, _step tries again."""
        waiting = [chat for chat in self._recovering if chat.worker is None]
        worker = self._worker_for_chats() if waiting else None
        if worker is None:
            return
        sent = []
        for chat in sorted(waiting, key=recovery_order):
            # A suspect may kill the worker. It goes alone, when everyone on board has a new token,
            # so that a chat that always kills its worker gets all its strikes without the others.
            if chat.strikes >= SUSPECT and any(other.worker is not None for other in self._recovering):
                break
            self._dispatch(chat, worker)
            sent.append(chat)
        if sent:
            worker.flush()  # All at once, so the worker can start them together.
            now = time.monotonic()
            for chat in sent:
                chat.recovery.sent_at = now
            self._notify(f"worker {worker.pid} takes over {len(sent)} of {len(self._recovering)} chats")

    def _admit(self):
        """Give new chats a place, strictly in the order of the queue, so that a long one cannot starve."""
        while self._queue:
            worker = self._worker_for_chats()
            if worker is None:
                return
            # The worker refuses a chat beyond the model's context at once, so that one need not wait for room.
            hopeless = worker.spec is not None and self._queue.head.capacity > worker.spec["max_positions"]
            if not hopeless and not fits(worker.chats.values(), self._queue.head, self._max_chats, self._kv_positions):
                return
            self._dispatch(self._queue.pop(), worker)
            worker.flush()

    def _dispatch(self, chat, worker):
        """Put the chat on board. The caller flushes the worker's pipe."""
        # If its ID was used before, late tokens of that chat must not look like this one's.
        chat.attempt = max(chat.attempt, worker.cancelled.pop(chat.request_id, 0))
        chat.cancelled_before = list(worker.cancelled.items())
        if worker.idle:
            worker.busy_since = time.monotonic()
        request = chat.next_request(self._open_backup(chat, worker))
        chat.worker = worker
        worker.chats[chat.request_id] = chat
        worker.queue(request)

    # --- Backups --------------------------------------------------------------------------------

    def _start_backup(self):
        return BackupProcess() if self._backup_bytes is None else BackupProcess(self._backup_bytes)

    def _open_backup(self, chat, worker):
        """Return the name of the chat's segment, or None to go on without a backup."""
        if self._backup is None or not self.use_backup or worker.spec is None:
            return None
        if not self._backup.alive():
            self._replace_backup()
        if chat.backup is None and not chat.refused:
            try:
                opened = self._backup.call(Open(chat.request_id, worker.spec, chat.capacity))
            except OSError:
                self._replace_backup()
                return None
            chat.backup, chat.refused = opened.name, opened.name is None
            if chat.refused:  # Not tried again after a crash, when creating one would cost time.
                self._notify(f"no backup for this reply: {opened.reason}")
        return chat.backup

    def _free_backup(self, chat):
        if chat.backup is not None:
            try:
                self._backup.free(chat.backup)
            except OSError:
                self._replace_backup()
            chat.backup = None

    def _replace_backup(self):
        """The owner died, so its segments can no longer be trusted to be managed. Drop them all."""
        self._notify(f"backup process {self._backup.pid} died")
        self._backup.stop(patience=0)
        for chat in self._chats.values():
            if chat.backup is not None:
                remove_orphan(chat.backup)
                chat.backup = None
        self._backup = self._start_backup()

    # --- Workers that die, and new ones -----------------------------------------------------------

    def _kill_stuck_workers(self):
        """SIGKILL also ends a stopped process. Its pipe then closes, which _next_event reports."""
        now = time.monotonic()
        since_check = now - self._checked_at
        if since_check < CHECK_EVERY:
            return
        self._checked_at = now
        if since_check > min(self._frozen_after, heartbeat.STALLED_AFTER) / 2:
            # Nobody asked for a token for a while, or the whole program was paused, workers
            # included. Give everyone the full time again instead of blaming them for the gap.
            self._trusted_since = now
        for worker in self.workers:
            if not worker.stuck:
                worker.stuck = heartbeat.why_stuck(worker, now, self._trusted_since, self._frozen_after) or ""
                if worker.stuck:
                    worker.process.kill()
                    self._notify(f"worker {worker.pid} {worker.stuck}, killing it")

    def _bury(self, worker):
        """Move the chats of a dead worker to the other one. `_reap_dying` cleans up later.

        Until the chats are sent, everything here is part of the pause that users see.
        """
        worker.process.kill()  # Should it have closed its pipe but still run: no chat may have two writers.
        death = Death(worker.pid, bool(worker.chats), worker.slot, time.monotonic(), worker.stuck)
        self.deaths.append(death)
        if worker is self._active:
            self._active = None
        over = []
        for chat in worker.chats.values():
            chat.worker = None
            chat.recovery = Recovery(chat.request_id, len(chat.tokens), chat.last_token_at)
            death.recoveries.append(chat.recovery)
            chat.strikes += 1
            if chat in self._recovering:
                self._recovering.remove(chat)
            if chat.complete:
                over.append((chat, None))  # Only the worker's Done was lost.
            elif chat.strikes >= MAX_ATTEMPTS:
                over.append((chat, f"Gave up after {chat.strikes} workers died on this reply"))
            else:
                self._recovering.append(chat)
        worker.chats.clear()
        self._send_recovering()

        for chat, error in over:
            self._end(chat, error)
        self._dying.append((worker, death))
        self._reap_dying()
        if worker.ready:
            self._failed_starts.clear()
        else:
            self._failed_starts.append(worker.slot)
            self._failed_start_at = time.monotonic()
            # A worker that is still loading may take the chats, unless its slot has failed too.
            if len(self._failed_starts) >= MAX_FAILED_STARTS and not any(
                    other.ready or other.slot not in self._failed_starts for other in self.workers):
                for chat in list(self._chats.values()):
                    self._end(chat, f"{MAX_FAILED_STARTS} workers in a row died while starting")
        return death

    def _reap_dying(self):
        """Collect exit codes without waiting: taking a process apart may take longer than the whole recovery."""
        for worker, death in list(self._dying):
            if worker.process.exitcode is not None:
                death.exitcode = worker.reap()
                self._dying.remove((worker, death))
                self._notify(f"worker {worker.pid} died (exit code {death.exitcode})")

    def _free_slots(self):
        """The slot of a dying worker is not free yet, and neither is its GPU memory. But it may hang there forever."""
        now = time.monotonic()
        taken = {worker.slot for worker in self.workers}
        taken |= {worker.slot for worker, death in self._dying if now - death.detected_at < REAP_PATIENCE}
        return sorted(set(range(WORKERS)) - taken)

    def _refill(self):
        """Start a worker in every empty slot. A slot keeps its load function, and so its GPU."""
        if len(self._failed_starts) >= MAX_FAILED_STARTS and time.monotonic() - self._failed_start_at < RETRY_START:
            return
        for slot in self._free_slots():
            self.workers.append(WorkerHandle(self._target, self._loads[slot], slot))
