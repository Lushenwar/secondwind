"""The real worker, wrapped so that it SIGKILLs itself at an exact point.

The request ID carries the chat's instructions, as JSON: {"kill": [[attempt, point, index], ...]}.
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
forward pass]. That counts what really entered the engine, whatever the worker claims.
"""
import itertools
import json
import os
import signal
import struct
import time
from multiprocessing.reduction import ForkingPickler

import torch

from secondwind.engine import Engine
from secondwind.kv_cache import KVCache
from secondwind.kv_copy import KVBackup
from secondwind.protocol import Cancel, Done, Token
from secondwind.worker import Worker, serve


_nonce = itertools.count()


def fault(*kills):
    """A request ID that tells the worker where to die. The nonce keeps it unique."""
    return json.dumps({"kill": kills, "nonce": next(_nonce)})


def freeze():
    os.kill(os.getpid(), signal.SIGSTOP)


def die():
    os.kill(os.getpid(), signal.SIGKILL)


class Faults:
    """Stands in for both pipe ends of a worker and watches what passes through.

    Every chat has its own plan, so one of many chats can decide where the worker dies.
    """

    def __init__(self, commands, events):
        self.commands, self.events = commands, events
        self.plans, self.requests = {}, {}
        self.started = set()  # attempts whose first forward pass is over
        self.current = []     # chats in the running forward pass
        self.patch_backup()
        self.patch_worker()

    def patch_backup(self):
        original_write, original_publish, original_load = KVBackup.write, KVBackup.publish, KVCache.load_prefix
        saving = {}

        def write(backup, token_ids, records, start, end):
            plan = self.plans.get(backup.request_id, {})
            index = saving[backup.request_id] = end - len(self.requests[backup.request_id].prompt_ids)
            if index >= plan.get("behind", float("inf")):
                return
            if plan.get("no_memory_save") == index:
                raise torch.OutOfMemoryError("test")
            if plan.get("mid_copy") == index:
                half = backup.records[start].numel() // 2
                backup.records[start].view(-1)[:half] = records[0].reshape(-1)[:half].cpu()
                die()
            original_write(backup, token_ids, records, start, end)

        def publish(backup, count):
            plan, index = self.plans.get(backup.request_id, {}), saving.pop(backup.request_id, None)
            if index is not None:  # Otherwise this is a restore, which publishes without writing.
                if index >= plan.get("behind", float("inf")):
                    return
                if plan.get("unpublished") == index:
                    die()
            original_publish(backup, count)

        def load_prefix(cache, records):
            if any("no_memory_restore" in plan for plan in self.plans.values()):
                raise torch.OutOfMemoryError("test")
            original_load(cache, records)

        KVBackup.write, KVBackup.publish, KVCache.load_prefix = write, publish, load_prefix

    def patch_worker(self):
        original_step, original_forward = Worker.step, Engine.forward

        def step(worker, chats):
            self.current = [chat.request for chat in chats]
            original_step(worker, chats)

        def forward(engine, batch):
            if os.environ.get("SECONDWIND_TEST_LOG"):
                with open(os.environ["SECONDWIND_TEST_LOG"], "a", encoding="utf-8") as log:
                    for request, (_, token_ids) in zip(self.current, batch, strict=True):
                        if (request.request_id, request.attempt) not in self.started:
                            log.write(json.dumps([request.attempt, len(token_ids)]) + "\n")
            logits = original_forward(engine, batch)
            self.started.update((request.request_id, request.attempt) for request in self.current)
            return logits

        Worker.step, Engine.forward = step, forward

    def poll(self, timeout=0):
        return self.commands.poll(timeout)

    def recv(self):
        request = self.commands.recv()
        if isinstance(request, Cancel):
            return request
        name = request.request_id
        plan = json.loads(name)["kill"] if name.startswith("{") else []
        self.requests[name] = request
        self.plans[name] = {point: index for attempt, point, index in plan if attempt in (0, request.attempt)}
        if "start" in self.plans[name]:
            die()
        return request

    def during_forward(self, *_):
        for request in self.current:
            if (request.request_id, request.attempt) in self.started:
                continue
            plan = self.plans[request.request_id]
            if "reread" in plan:
                die()
            if "freeze_read" in plan:
                freeze()
            time.sleep(plan.pop("slow", 0) / 10)

    def send(self, message):
        plan = self.plans.get(getattr(message, "request_id", None), {})
        if isinstance(message, Done) and "no_done" in plan:
            die()
        if isinstance(message, Token):
            if message.index >= plan.get("ahead", float("inf")):
                if message.index == plan["ahead"] + 3:
                    die()
                return
            here = {point for point, index in plan.items() if index == message.index}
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
        model.model.layers[1].register_forward_pre_hook(faults.during_forward)
        return model
    serve(load_and_hook, faults, faults, heartbeat)
