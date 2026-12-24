"""The check that tells rounding from lost, repeated and wrong tokens, on the reply that made it necessary."""
import pytest

from resume_check import NEAR_TIE, assert_same_reply, run, top2_gap
from secondwind.engine import Engine
from tiny import make_varied_model

# At index 17, the logits of tokens 49 and 152 are 4e-6 to 3e-5 apart, depending on the CPU. On some x86 CPUs,
# one-token passes of the engine pick 152 and generate() picks 49, without any crash. On others both pick 152,
# and on ARM both pick 49.
PROMPT = [113, 122, 72, 229, 46, 41, 163, 250, 55, 154, 149, 63, 170]
LIMIT, TIE = 53, 17
START = [152, 242, 144, 176, 155, 121, 224, 227, 149, 14, 34, 168, 179, 221, 110, 11, 49]


@pytest.fixture(scope="module")
def model():
    return make_varied_model()


@pytest.fixture(scope="module", params=[49, 152])
def reply(model, request):
    """Both replies that are right. One of them is what generate() gives on this CPU."""
    start = [*START, request.param]
    return start + run(model, PROMPT + start, LIMIT - len(start))[0]


def refused(model, tokens):
    with pytest.raises(AssertionError, match="first difference"):
        assert_same_reply(model, PROMPT, tokens, LIMIT)


def test_both_sides_of_a_tie_pass(model, reply):
    assert_same_reply(model, PROMPT, reply, LIMIT)


def test_it_is_a_tie_and_batching_moves_the_logits_by_as_much(model):
    """The cause, without a router, a kill or a second process."""
    alone = run(model, PROMPT + START, 1)[1][0]
    assert set(alone.topk(2).indices.tolist()) == {49, 152} and top2_gap(alone) < 1e-4
    engine = Engine(model)
    rows = [engine.open(len(PROMPT) + LIMIT) for _ in range(3)]
    engine.forward([(row, PROMPT) for row in rows])
    for token in START:
        batched = engine.forward([(row, [token]) for row in rows])
    assert (batched - alone).abs().max() < NEAR_TIE


def test_lost_repeated_swapped_and_foreign_tokens_fail(model, reply):
    for at in range(LIMIT):
        rest = reply[at + 1:]
        lost = reply[:at] + rest
        more = run(model, PROMPT + lost, 1)[0]
        faults = [lost, lost + more, reply[:at + 1] + reply[at:], (reply[:at + 1] + reply[at:])[:LIMIT],
                  reply[:at] + [(reply[at] + 1) % 256] + rest]
        if at + 1 < LIMIT:
            faults.append(reply[:at] + [reply[at + 1], reply[at]] + reply[at + 2:])
        for tokens in faults:
            if tokens != reply:  # Two equal tokens in a row can be swapped.
                refused(model, tokens)


def test_the_right_token_after_a_tie_is_not_enough(model, reply):
    """The other tied token, but then the text that belongs to the first one: the worker forgot its own token."""
    refused(model, reply[:TIE] + [201 - reply[TIE]] + reply[TIE + 1:])


def test_a_second_choice_without_a_tie_fails_even_if_the_rest_follows_from_it(model, reply):
    logits = run(model, PROMPT, LIMIT)[1]
    for at in range(TIE):
        assert top2_gap(logits[at]) >= NEAR_TIE
        start = reply[:at] + [logits[at].topk(2).indices[1].item()]
        refused(model, start + run(model, PROMPT + start, LIMIT - len(start))[0])


def test_a_third_choice_at_a_tie_fails(model):
    third = run(model, PROMPT + START, 1)[1][0].topk(3).indices[2].item()
    start = [*START, third]
    refused(model, start + run(model, PROMPT + start, LIMIT - len(start))[0])
