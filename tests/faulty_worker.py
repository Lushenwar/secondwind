"""The real worker, wrapped so that it SIGKILLs itself at an exact point.

The request ID carries the instructions, as JSON: {"kill": [[attempt, point, index], ...]}.
An attempt of 0 means every attempt. Points:
  start       request received, nothing computed
  reread      inside the forward pass that rereads the prompt and logged tokens
  unsent      token `index` computed, nothing sent
  half_header token `index` cut off inside the 4-byte length header
  half_body   token `index` cut off inside the message body
  sent        token `index` sent in full
  no_done     every token sent, Done not sent
  stale       no kill: before token `index`, replay an old attempt and an old index
  hold        no kill: stop before sending token `index` and wait to be killed from outside
Points where the worker gets stuck instead of dying:
  freeze      SIGSTOP before sending token `index`
  freeze_read SIGSTOP inside the forward pass that rereads the prompt and logged tokens
  hang        the main thread sleeps forever before sending token `index`; the process runs on
  slow        not stuck: that first forward pass takes `index` tenths of a second longer
Points that need a backup, at the save that follows the computation of token `index`:
  mid_copy    half of the first new record copied, nothing published
  unpublished everything copied, length not published
  behind      no kill: stop saving from here on
  no_memory_save     no kill: the GPU has no room to gather the new records
  no_memory_restore  no kill: the GPU has no room to load the backup, whatever the index
  ahead       keep saving but stop sending from here on, then die three tokens later

If SECONDWIND_TEST_LOG names a file, every attempt appends [attempt, positions in its first
forward pass]. That counts what really entered the model, whatever the worker claims.
"""
import itertools
import json
import os
import signal
import struct
import time
from multiprocessing.reduction import ForkingPickler

import torch

from secondwind.kv_cache import KVCache
from secondwind.kv_copy import KVBackup
from secondwind.protocol import Done, Token
from secondwind.worker import serve


_nonce = itertools.count()


def fault(*kills):
    """A request ID that tells the worker where to die. The nonce keeps it unique."""
    return json.dumps({"kill": kills, "nonce": next(_nonce)})


def freeze():
    os.kill(os.getpid(), signal.SIGSTOP)


def die():
    os.kill(os.getpid(), signal.SIGKILL)


class Faults:
    """Stands in for both pipe ends of a worker and watches what passes through."""

    def __init__(self, commands, events):
        self.commands, self.events = commands, events
        self.plan = {}
        self.request = None
        self.first_forward = False
        original_save, original_write, original_publish = KVBackup.save, KVBackup.write, KVBackup.publish

        def save(backup, token_ids, cache):
            self.index = cache.length - len(self.request.prompt_ids)
            if self.index >= self.plan.get("behind", float("inf")):
                return
            self.saving = True
            original_save(backup, token_ids, cache)
            self.saving = False

        def write(backup, token_ids, cache, start, end):
            if self.plan.get("no_memory_save") == self.index:
                raise torch.OutOfMemoryError("test")
            if self.plan.get("mid_copy") == self.index:
                half = backup.records[start].numel() // 2
                backup.records[start].view(-1)[:half] = cache.records(start, start + 1).view(-1)[:half].cpu()
                die()
            original_write(backup, token_ids, cache, start, end)

        def publish(backup, count):
            if self.saving and self.plan.get("unpublished") == self.index:
                die()
            original_publish(backup, count)

        original_load = KVCache.load_prefix

        def load_prefix(cache, records):
            if "no_memory_restore" in self.plan:
                raise torch.OutOfMemoryError("test")
            original_load(cache, records)

        KVCache.load_prefix = load_prefix
        self.index, self.saving = None, False
        KVBackup.save, KVBackup.write, KVBackup.publish = save, write, publish

    def recv(self):
        request = self.commands.recv()
        name = request.request_id
        self.request, self.first_forward = request, True
        plan = json.loads(name)["kill"] if name.startswith("{") else []
        self.plan = {point: index for attempt, point, index in plan if attempt in (0, request.attempt)}
        if "start" in self.plan:
            die()
        return request

    def before_forward(self, _, args):
        if self.first_forward and os.environ.get("SECONDWIND_TEST_LOG"):
            with open(os.environ["SECONDWIND_TEST_LOG"], "a", encoding="utf-8") as log:
                log.write(json.dumps([self.request.attempt, args[0].shape[1]]) + "\n")
        self.first_forward = False

    def during_forward(self, *_):
        if "reread" in self.plan:
            die()
        if "freeze_read" in self.plan:
            freeze()
        time.sleep(self.plan.pop("slow", 0) / 10)

    def send(self, message):
        if isinstance(message, Done) and "no_done" in self.plan:
            die()
        if isinstance(message, Token):
            if message.index >= self.plan.get("ahead", float("inf")):
                if message.index == self.plan["ahead"] + 3:
                    die()
                return
            here = {point for point, index in self.plan.items() if index == message.index}
            if "stale" in here:
                wrong = (message.token_id + 1) % 256
                self.events.send(message._replace(attempt=message.attempt - 1, token_id=wrong))
                self.events.send(message._replace(index=message.index - 1, token_id=wrong))
                self.events.send(message._replace(request_id="another", token_id=wrong))
            if "hold" in here:
                signal.pause()
            if "freeze" in here:
                freeze()
            if "hang" in here:
                time.sleep(3600)
            if "unsent" in here:
                die()
            if here & {"half_header", "half_body"}:
                # The same bytes Connection.send writes: a length header, then the pickle.
                body = bytes(ForkingPickler.dumps(message))
                cut = 2 if "half_header" in here else 4 + len(body) // 2
                os.write(self.events.fileno(), (struct.pack("!i", len(body)) + body)[:cut])
                die()
            self.events.send(message)
            if "sent" in here:
                die()
            return
        self.events.send(message)


def faulty_serve(load, commands, events, heartbeat):
    faults = Faults(commands, events)

    def load_and_hook():
        model = load()
        model.register_forward_pre_hook(faults.before_forward)
        model.model.layers[1].register_forward_pre_hook(faults.during_forward)
        return model
    serve(load_and_hook, faults, faults, heartbeat)
