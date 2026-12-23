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
"""
import json
import os
import signal
import struct
from multiprocessing.reduction import ForkingPickler

from secondwind.protocol import Done, Token
from secondwind.worker import serve


def die():
    os.kill(os.getpid(), signal.SIGKILL)


class Faults:
    """Stands in for both pipe ends of a worker and watches what passes through."""

    def __init__(self, commands, events):
        self.commands, self.events = commands, events
        self.plan = {}

    def recv(self):
        request = self.commands.recv()
        name = request.request_id
        plan = json.loads(name)["kill"] if name.startswith("{") else []
        self.plan = {point: index for attempt, point, index in plan if attempt in (0, request.attempt)}
        if "start" in self.plan:
            die()
        return request

    def during_forward(self, *_):
        if "reread" in self.plan:
            die()

    def send(self, message):
        if isinstance(message, Done) and "no_done" in self.plan:
            die()
        if isinstance(message, Token):
            here = {point for point, index in self.plan.items() if index == message.index}
            if "stale" in here:
                wrong = (message.token_id + 1) % 256
                self.events.send(message._replace(attempt=message.attempt - 1, token_id=wrong))
                self.events.send(message._replace(index=message.index - 1, token_id=wrong))
                self.events.send(message._replace(request_id="another", token_id=wrong))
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


def faulty_serve(load, commands, events):
    faults = Faults(commands, events)

    def load_and_hook():
        model = load()
        model.model.layers[1].register_forward_pre_hook(faults.during_forward)
        return model
    serve(load_and_hook, faults, faults)
