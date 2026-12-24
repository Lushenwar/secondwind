"""The first 16 chats of the failing test through the real router, with no kill at all."""
import pytest

from chats import submitted
from faulty_worker import faulty_serve
from resume_check import run
from secondwind.cpu import configure_cpu
from secondwind.router import Router
from tiny import make_varied_model

configure_cpu()  # as tests/conftest.py does; the reference must be computed like that too


@pytest.mark.parametrize("backup", [False, True], ids=["reread", "backup"])
def test_no_kills(backup):
    model, wrong = make_varied_model(), []
    with Router(make_varied_model, target=faulty_serve, backup=backup) as router:
        for count in (1, 3, 16):
            router.wait_ready()
            plans = submitted(0)
            chats = [router.submit(*plan) for plan in (plans[2:3] if count == 1 else plans[:count])]
            for _ in router.interleave(chats):
                pass
            for number, chat in enumerate(chats):
                expected = run(model, chat.prompt_ids, chat.max_new_tokens)[0]
                if chat.tokens != expected:
                    at = next(i for i, (a, b) in enumerate(zip(chat.tokens, expected)) if a != b)
                    wrong.append((count, number, at, chat.tokens[at], expected[at]))
        assert not router.deaths
    print("At index, no kills (chats, chat, index, router, reference):", wrong)
    assert not wrong
