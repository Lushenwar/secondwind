"""Workers for test_server.py. Plans for a chat are found by its prompt, because the server chooses the request IDs.

A test writes a plan with `plan` before it sends the request. It holds the kills of faulty_worker.py, as
[attempt, point, index], and one more point:
  gate        no kill: stop before sending token `index` until `release` is called, and with it all chats
Everything goes through files in the folder that SECONDWIND_PLANS names, so it works across processes.
"""
import hashlib
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import torch

import faulty_worker
from secondwind import worker
from secondwind.engine import Engine
from secondwind.protocol import Cancel, Token
from tiny import make_tiny_model

CONTEXT = 20000
END_OF_TEXT, IM_START, IM_END, TWO_NEWLINES, BIG = 256, 257, 258, 259, 260
BIG_TEXT = "x" * 1000


# --- Plans ----------------------------------------------------------------------------------

def _file(prompt_ids, kind):
    name = hashlib.sha1(json.dumps(list(prompt_ids)).encode()).hexdigest()
    return Path(os.environ["SECONDWIND_PLANS"], f"{name}.{kind}")


def plan(prompt_ids, *points):
    _file(prompt_ids, "plan").write_text(json.dumps(points))


def _version(prompt_ids):
    """Tells a plan from a later one for the same prompt. None if there is none any more."""
    try:
        state = _file(prompt_ids, "plan").stat()
    except FileNotFoundError:
        return None
    return state.st_ino, state.st_mtime_ns


def at_gate(prompt_ids, index):
    return _file(prompt_ids, f"at{index}").exists()


def release(prompt_ids, index):
    _file(prompt_ids, f"go{index}").touch()


def arrivals():
    """[prompt, attempt] of every request that a worker was given, in order."""
    log = Path(os.environ["SECONDWIND_PLANS"], "arrivals")
    return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []


def forget_plans():
    """Remove everything. This opens the gates too."""
    for path in Path(os.environ["SECONDWIND_PLANS"]).iterdir():
        path.unlink()


class PlannedFaults(faulty_worker.Faults):
    def __init__(self, *pipes):
        super().__init__(*pipes)
        self.gates, self.versions = {}, {}

    def recv(self):
        request = self.commands.recv()
        if isinstance(request, Cancel):
            return request
        name = request.request_id
        with open(Path(os.environ["SECONDWIND_PLANS"], "arrivals"), "a", encoding="utf-8") as log:
            log.write(json.dumps([request.prompt_ids, request.attempt]) + "\n")
        file, self.versions[name] = _file(request.prompt_ids, "plan"), _version(request.prompt_ids)
        points = json.loads(file.read_text()) if file.exists() else []
        points = [(point, index) for attempt, point, index in points if attempt in (0, request.attempt)]
        self.requests[name] = request
        self.gates[name] = {index for point, index in points if point == "gate"}
        self.plans[name] = {point: index for point, index in points if point != "gate"}
        if "start" in self.plans[name]:
            self.die("start", name)
        return request

    def send(self, message):
        if isinstance(message, Token) and message.index in self.gates[message.request_id]:
            prompt = self.requests[message.request_id].prompt_ids
            _file(prompt, f"at{message.index}").touch()
            # A new plan opens the gates of the old one: the worker may still stand there when the test goes on.
            while (_version(prompt) == self.versions[message.request_id] is not None
                   and not _file(prompt, f"go{message.index}").exists()):
                time.sleep(0.002)
        super().send(message)


def planned_serve(*args):
    faulty_worker.Faults = PlannedFaults
    faulty_worker.faulty_serve(*args)


def varied_serve(*args):
    torch.set_num_threads(1)  # More only get in each other's way with a model this small.
    planned_serve(*args)


# --- A random model: its replies depend on the whole prompt -----------------------------------

def load_varied():
    """make_varied_model with the special tokens and room for a chat prompt."""
    model = make_tiny_model(hidden_size=64, intermediate_size=128, num_attention_heads=4,
                            num_key_value_heads=2, vocab_size=TWO_NEWLINES + 1, max_position_embeddings=2048)
    for name, parameter in model.named_parameters():
        if "_proj" in name:
            parameter.data.mul_(4)
    return model


# --- A scripted model: the last user message says what to reply --------------------------------

class ScriptedModel(torch.nn.Module):
    """  say TEXT    TEXT, then <|im_end|>
      halt TEXT   TEXT, then <|endoftext|>
      loop TEXT   TEXT again and again
      big         tokens of 1,000 letters, without end
      fail N      N letters, then the chat fails (the worker lives)
      echo        the whole prompt, with \\1, \\2 and \\3 for <|im_start|>, <|im_end|> and a double newline token
    """

    def __init__(self):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.embed_tokens = torch.nn.Embedding(1, 1)
        self.max_positions = CONTEXT
        self.model.layers = torch.nn.ModuleList([torch.nn.Identity(), torch.nn.Identity()])

    def cache_spec(self):
        return None  # No real KV cache, so nothing to back up.


def last_index(items, item):
    return len(items) - 1 - items[::-1].index(item)


def script(prompt):
    """Return the function that gives token `index` of the reply to this prompt."""
    user = [place for place, token in enumerate(prompt)
            if token == IM_START and bytes(prompt[place + 1:place + 6]) == b"user\n"][-1] + 6
    message = prompt[user:prompt.index(IM_END, user)]
    command, _, text = b"".join(b"\n\n" if token == TWO_NEWLINES else bytes([token]) for token in message).partition(b" ")

    def fail(index):
        if index == int(text):
            raise ValueError("this chat was told to fail")
        return ord("x")

    if command == b"echo":
        text = bytes({IM_START: 1, IM_END: 2, TWO_NEWLINES: 3}.get(token, token) for token in prompt)
    end = END_OF_TEXT if command == b"halt" else IM_END
    speak = lambda index: text[index] if index < len(text) else end
    return {b"say": speak, b"halt": speak, b"echo": speak, b"fail": fail,
            b"loop": lambda index: text[index % len(text)], b"big": lambda index: BIG}[command]


class ScriptedEngine(Engine):
    def __init__(self, model):
        self.model = model

    def open(self, capacity):
        return SimpleNamespace(length=0)

    def close(self, row):
        pass

    def compute(self, batch):
        logits = torch.zeros(len(batch), BIG + 1)
        for place, (row, ids) in enumerate(batch):
            if ids[0] != IM_START and not row.length:
                continue  # warm_up
            if not row.length:  # The prompt, and after a crash what was already written.
                row.start = last_index(ids, IM_START) + 1 + len(b"assistant\n")
                row.script = script(ids[:row.start])
            logits[place, row.script(row.length + len(ids) - row.start)] = 1
        return logits


def scripted_serve(*args):
    worker.Engine = ScriptedEngine
    varied_serve(*args)
