"""kill -9 with the real tokenizer and the real model."""
import os
import signal
from functools import partial
from types import SimpleNamespace

import pytest
import torch
from tokenizers import Tokenizer

from faulty_worker import faulty_serve
from resume_check import NEW_TOKENS
from secondwind.router import Router
from secondwind.shared_weights import shared_weights_dir
from secondwind.weights import load_model, model_dir
from test_crash import assert_killed, fault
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
        self.model.layers = torch.nn.ModuleList([torch.nn.Identity(), torch.nn.Identity()])

    def create_cache(self, capacity):
        return SimpleNamespace(length=0)

    def cache_spec(self):
        return None  # No real KV cache, so nothing to back up.

    def forward(self, ids, cache, last_logits_only):
        cache.length += ids.shape[1]
        logits = torch.zeros(1, 1, 151936)
        logits[0, 0, self.script[cache.length - self.prompt_length]] = 1
        return logits


@pytest.mark.parametrize("byte", [1, 2, 3])
def test_character_split_by_a_crash_prints_whole(byte):
    count = len(TEXT.encode())
    last_before_crash = TEXT.encode().index("😀".encode()) + byte - 1
    with Router(ScriptedModel, tokenizer=read_tokenizer(), target=faulty_serve) as router:
        pieces = list(router.stream_text("Hi", count, request_id=fault((1, "sent", last_before_crash))))
        assert "".join(pieces) == TEXT
        assert "😀" in pieces  # Printed once, in one piece.
        assert_killed(router, 1)


@pytest.fixture(scope="module", params=[False, True], ids=["reread", "backup"])
def real_router(request):
    with Router(partial(load_model, shared_weights_dir()), backup=request.param) as router:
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
