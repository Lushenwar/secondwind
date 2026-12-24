"""A worker process: loads the model, then writes many chats at once."""
import os
import signal
import time

import torch

from secondwind import heartbeat as heartbeats
from secondwind.cpu import configure_cpu
from secondwind.deathwatch import hold
from secondwind.engine import Engine
from secondwind.kv_copy import checksums, open_backup, save_all
from secondwind.protocol import Cancel, Done, Failed, Ready, Started, Token

MEMORY_PATIENCE = 2.0  # seconds to try again when GPU memory runs out, counted from the first failure
PASS_TOKENS = 32768  # padded prompt tokens in one pass, so that many long prompts cannot use up the memory


def serve(load, commands, events, heartbeat, lock=None):
    """Run until the router closes the command pipe. `load` returns the model. `lock` tells the router of our death."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl+C is for the router, which then stops us.
    if lock is not None:
        hold(lock)  # Before Ready, which tells the router that it can watch the lock.
    heartbeats.start_beating(heartbeat)
    configure_cpu()
    model = load()
    heartbeats.report_progress(heartbeat, model)
    spec = model.cache_spec()
    warm_up(model, spec)
    try:
        events.send(Ready(os.getpid(), spec))
        Worker(model, spec, commands, events).run()
    except (EOFError, BrokenPipeError):
        return  # The router is gone.


def warm_up(model, spec):
    """Do once what either kind of recovery does, so that a takeover pays no first-use costs.

    It is the same with and without a backup: a prompt pass for several chats, a round trip of the
    KV cache through CPU memory, and a one-token pass for chats of different lengths.
    """
    engine = Engine(model)
    on_gpu = model.model.embed_tokens.weight.device.type == "cuda"
    length = min(1024, model.max_positions - 1) if on_gpu else 8
    rows = [engine.open(length + 1) for _ in range(2)]
    engine.compute([(row, [0] * length) for row in rows]).argmax(-1).tolist()
    if spec is not None:
        records = torch.zeros(length, *spec["record_shape"], dtype=getattr(torch, spec["dtype"]))
        rows[0].load_prefix(records)
        rows[1].load_prefix(records[:length // 2])
        engine.compute([(row, [0]) for row in rows]).argmax(-1).tolist()
        checksums(rows[0].records(0, length), torch.zeros(length, dtype=torch.int64), 0)
        engine.last_records(rows).cpu()
    for row in rows:
        engine.close(row)


class Chat:
    """What the worker knows about one chat. A row exists once the chat has been started."""

    def __init__(self, request):
        self.request = request
        self.name = request.request_id, request.attempt
        self.token_ids = request.prompt_ids + request.logged
        self.index = len(request.logged)
        self.row = self.backup = None
        self.loaded = False  # whether its backup was loaded, or found to be of no use
        self.no_memory_since = None

    @property
    def pending(self):
        """Tokens the model has not processed. Never empty: the newest token is always one of them."""
        return self.token_ids[self.row.length:]


class Worker:
    """Each round starts new chats, runs one prompt pass if there is one to do, and gives every chat a token.

    So a chat joins at the next round and leaves as soon as it is done, without waiting for the others.
    """

    def __init__(self, model, spec, commands, events):
        self.engine, self.spec = Engine(model), spec
        self.commands, self.events = commands, events
        self.chats = []  # in the order they arrived

    def run(self):
        while True:
            self.receive()
            self.start_chats()
            self.step(self.next_prompts())
            self.step([chat for chat in self.chats if chat.loaded and len(chat.pending) == 1])

    def next_prompts(self):
        """The chats of the next prompt pass, in the order they arrived.

        They share a pass if none is more than twice as long as another. The time grows with the
        padded size, so a long prompt would hold up the short ones, and most of it would be padding.
        """
        prompts, lengths = [], []
        for chat in self.chats:
            count = len(chat.pending) if chat.loaded else 0
            if count < 2:
                continue
            lengths.append(count)
            longest = max(lengths)
            if prompts and (longest * len(lengths) > PASS_TOKENS or longest > 2 * min(lengths)):
                break
            prompts.append(chat)
        return prompts

    def receive(self):
        """Take every message that is waiting. Sleep only if there is nothing else to do."""
        while not self.chats or self.commands.poll(0):
            message = self.commands.recv()
            if isinstance(message, Cancel):
                for chat in [chat for chat in self.chats if chat.name == message]:
                    self.drop(chat)
            else:
                self.chats.append(Chat(message))

    def start_chats(self):
        """Open rows, up to PASS_TOKENS per round, and load backups, so that running chats keep going.

        Backups are loaded like prompts are read: in one round only if none is more than twice as long
        as the first, so that a short chat writes again before the long ones are loaded.
        """
        budget = PASS_TOKENS
        # All rows are opened before anything is loaded, so that the pool does not grow with the data in it.
        for chat in [chat for chat in self.chats if chat.row is None]:
            if budget < PASS_TOKENS and len(chat.token_ids) > budget:
                break
            budget -= len(chat.token_ids)
            try:
                chat.row = self.engine.open(len(chat.request.prompt_ids) + chat.request.max_new_tokens - 1)
                if not 0 <= min(chat.token_ids) <= max(chat.token_ids) < len(self.engine.model.model.embed_tokens.weight):
                    raise ValueError("Unknown token ID")  # On a GPU, looking it up would break the whole process.
            except Exception as error:
                if self.memory_may_come([chat], error):
                    break
                self.fail(chat, error)
        limit = None
        for chat in [chat for chat in self.chats if chat.row is not None and not chat.loaded]:
            if chat.request.backup is not None:
                limit = limit or 2 * len(chat.token_ids)
                if len(chat.token_ids) > limit:
                    continue
            try:
                chat.backup, restored, note = open_backup(chat.request, self.spec, chat.token_ids, chat.row)
            except OSError:
                raise
            except Exception as error:
                self.fail(chat, error)
            else:
                chat.loaded = True
                self.events.send(Started(*chat.name, restored, note))

    def memory_may_come(self, chats, error):
        """Whether to try again. We take over before the dead worker's GPU memory has been freed."""
        if not isinstance(error, torch.OutOfMemoryError):
            return False
        now = time.monotonic()
        for chat in chats:
            chat.no_memory_since = chat.no_memory_since or now
        if now - max(chat.no_memory_since for chat in chats) > MEMORY_PATIENCE:
            return False
        time.sleep(0.01)
        return True

    def step(self, chats, split=False):
        """One pass for these chats: process what is pending, save it, send one new token each."""
        if not chats:
            return
        lengths = [chat.row.length for chat in chats]
        try:
            tokens = self.engine.forward([(chat.row, chat.pending) for chat in chats]).argmax(-1).tolist()
        except OSError:
            raise
        except Exception as error:
            for chat, length in zip(chats, lengths):  # The pass may have worked, and only the argmax failed.
                chat.row.length = length
            if self.memory_may_come(chats, error):
                return  # No row has changed, so the next round does the same again.
            if len(chats) == 1:
                return self.fail(chats[0], error)
            for chat in chats:  # Only the chat that causes the error may pay for it.
                self.step([chat], split=True)
            return
        if not split:  # After a split they stay out of patience, or every token would wait for memory again.
            for chat in chats:
                chat.no_memory_since = None
        # Sent only after the backup, so every token the user has seen can be restored.
        saving = [chat for chat in chats if chat.backup is not None]
        for chat, saved in zip(saving, save_all([(chat.backup, chat.token_ids, chat.row) for chat in saving])):
            if not saved:  # The reply matters more. What was published before stays valid for a restore.
                chat.backup.close()
                chat.backup = None
        for chat, token in zip(chats, tokens):
            self.events.send(Token(*chat.name, chat.index, token))
            chat.token_ids.append(token)
            chat.index += 1
            if token == chat.request.stop_id or chat.index == chat.request.max_new_tokens:
                self.drop(chat)
                self.events.send(Done(*chat.name, chat.index))

    def check_model(self):
        """Raise if nothing works any more, as on a GPU after a fatal error. Then we die and the chats move on."""
        engine = Engine(self.engine.model)
        engine.forward([(engine.open(1), [0])]).argmax(-1).tolist()

    def fail(self, chat, error):
        if isinstance(error, RuntimeError) and not isinstance(error, torch.OutOfMemoryError):
            self.check_model()  # Is it really the chat?
        self.drop(chat)
        # Kept short: a pipe delivers up to 4096 bytes whole or not at all, even if we freeze here.
        self.events.send(Failed(*chat.name, f"{type(error).__name__}: {error}"[:800]))

    def drop(self, chat):
        self.chats.remove(chat)
        if chat.backup is not None:
            chat.backup.close()
        if chat.row is not None:
            self.engine.close(chat.row)
