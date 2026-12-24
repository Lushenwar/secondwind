"""kill -9 with the real tokenizer and the real model."""
import os
import signal
from types import SimpleNamespace

import pytest
import torch
from tokenizers import Tokenizer

from conftest import HF, real_load
from faulty_worker import fault, faulty_serve
from resume_check import NEW_TOKENS
from secondwind import worker
from secondwind.engine import Engine
from secondwind.router import Router
from secondwind.weights import model_dir
from test_crash import assert_killed
from test_detokenizer import byte_ids

pytestmark = pytest.mark.real_weights
TEXT = "Olé 😀 done"


def read_tokenizer():
    return Tokenizer.from_file(str(model_dir() / "tokenizer.json"))


class ScriptedModel(torch.nn.Module):
    """Always replies TEXT, one byte per token, to the prompt "Hi"."""

    def __init__(self):
        super().__init__()
        tokenizer = read_tokenizer()
        self.script = byte_ids(tokenizer, TEXT.encode())
        self.prompt_length = len(tokenizer.encode("Hi").ids)
        self.model = torch.nn.Module()
        self.model.embed_tokens = torch.nn.Embedding(1, 1)
        self.max_positions = 32768
        self.model.layers = torch.nn.ModuleList([torch.nn.Identity(), torch.nn.Identity()])

    def cache_spec(self):
        return None  # No real KV cache, so nothing to back up.


class ScriptedEngine(Engine):
    """Reads the script instead of running layers, which the scripted model does not have."""

    def __init__(self, model):
        self.model = model

    def open(self, capacity):
        return SimpleNamespace(length=0)

    def close(self, row):
        pass

    def compute(self, batch):
        logits = torch.zeros(len(batch), 151936)
        for place, (row, ids) in enumerate(batch):
            logits[place, self.model.script[row.length + len(ids) - self.model.prompt_length]] = 1
        return logits


def scripted_serve(*args):
    worker.Engine = ScriptedEngine
    faulty_serve(*args)


@pytest.mark.parametrize("byte", [1, 2, 3])
def test_character_split_by_a_crash_prints_whole(byte):
    count = len(TEXT.encode())
    last_before_crash = TEXT.encode().index("😀".encode()) + byte - 1
    with Router(ScriptedModel, tokenizer=read_tokenizer(), target=scripted_serve) as router:
        pieces = list(router.stream_text("Hi", count, request_id=fault((1, "sent", last_before_crash))))
        assert "".join(pieces) == TEXT
        assert "😀" in pieces  # Printed once, in one piece.
        assert_killed(router, 1)


@pytest.fixture(scope="module", params=[False, True], ids=["reread", "backup"])
def real_router(request):
    with Router(real_load(), target=faulty_serve, backup=request.param) as router:
        yield router


@pytest.mark.parametrize("kill_after", [20])
def test_real_model_survives_kill_and_matches_hugging_face(real_router, case, kill_after):
    real_router.wait_ready()
    real_router.deaths.clear()
    tokens = []
    for token in real_router.stream(case["prompt_ids"], NEW_TOKENS):
        tokens.append(token)
        if len(tokens) == kill_after:
            os.kill(real_router.active_pid, signal.SIGKILL)
    assert tokens == case["output_ids"]
    death = real_router.deaths[0]
    total = len(case["prompt_ids"]) + death.logged
    print(f"{case['name']}: killed at {death.logged} tokens, processed {death.reread} of {total} again, "
          f"pause {death.pause:.2f} s")
    if real_router.backup_pid is None:
        assert death.reread == total
    else:
        assert death.reread <= 2  # The last token, plus one if the kill interrupted a save.
    assert death.was_active and death.pause > 0
    assert_killed(real_router, 1)


@pytest.mark.parametrize("kills", [
    [(1, "unsent", 0)], [(1, "sent", 20)], [(1, "mid_copy", 20)], [(1, "sent", 20), (2, "reread", 0)],
    [(1, "freeze", 20)],
], ids=["before_first_token", "mid_reply", "mid_copy", "during_recovery", "frozen"])
def test_real_model_survives_a_kill_at(real_router, kills):
    if real_router.backup_pid is None and kills[0][1] == "mid_copy":
        kills = [(1, "unsent", 20)]  # Without a backup nothing is copied: die at the same moment.
    real_router.wait_ready()
    real_router.deaths.clear()
    case = HF["cases"][2]
    assert list(real_router.stream(case["prompt_ids"], NEW_TOKENS, request_id=fault(*kills))) == case["output_ids"]
    assert_killed(real_router, len(kills))
