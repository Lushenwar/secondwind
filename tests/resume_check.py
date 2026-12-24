"""Shared checks that compare a reply with the uninterrupted one."""
import warnings
from functools import lru_cache

from secondwind.generate import generate

NEW_TOKENS = 50
SPLITS = (0, 1, 7, 25, 49)

# Two tokens closer than this are tied as far as float32 can tell. The logits of the varied tiny model differ by up to
# 2.8e-4 between a chat computed alone and in a batch (120,000 comparisons, ARM and x86, without any crash).
NEAR_TIE = 1e-3


def run(model, prompt_ids, count):
    """Return the greedy tokens and the logits row behind each one."""
    steps = list(generate(model, prompt_ids, count))
    return [token for token, _ in steps], [logits.float().cpu() for _, logits in steps]


def top2_gap(logits):
    first, second = logits.topk(2).values.tolist()
    return first - second


@lru_cache(2000)
def alone(model, prompt_ids, count):
    """`run`, remembered: many tests compare with the same replies."""
    return run(model, list(prompt_ids), count)


def assert_same_reply(model, prompt_ids, tokens, count, where=""):
    """The reply must be the one the model gives alone, down to the last token.

    One difference is not a fault: batched and alone, a CPU adds the same numbers in another order and rounds
    differently, which can decide between two tied tokens. So another token passes only as the second best of a tie,
    and everything after it must be what the model alone writes after that token. A lost, repeated, stale or foreign
    token fails, and so does a second choice that was not tied. What this cannot see is a fault so small that
    it only tips a tie. The float64 test in test_router.py has no such ties to hide behind, but it too compares tokens
    and not logits, so a tiny fault shows only if it changes one.
    """
    tokens, start = list(tokens), 0
    while True:
        # The reply up to `start` is settled. What does the model alone write from there?
        rest, logits = alone(model, (*prompt_ids, *tokens[:start]), count - start)
        wanted = tokens[:start] + rest
        if tokens == wanted:
            return
        at = next((n for n, pair in enumerate(zip(tokens, wanted)) if pair[0] != pair[1]), None)
        problem = f"{where}: {len(tokens)} tokens, expected {len(wanted)}, first difference at {at}"
        if at is not None:
            row = logits[at - start]
            gap = top2_gap(row)
            problem += f": {tokens[at]} instead of {wanted[at]}, top-2 gap there {gap:.6g}"
        if (len(tokens) != len(wanted) or at is None or gap >= NEAR_TIE
                or tokens[at] != row.topk(2).indices[1].item()):
            raise AssertionError(f"{problem}, prompt {list(prompt_ids)}, reply {tokens}")
        warnings.warn(f"Rounding decided a tie. {problem}")
        start = at + 1
        if start == count:
            return


def assert_resume_matches(model, prompt_ids, reference, k):
    """Prefill prompt + the first k tokens into an empty cache, then finish the reply."""
    expected, expected_logits = reference
    rest, rest_logits = run(model, list(prompt_ids) + expected[:k], len(expected) - k)
    resumed = expected[:k] + rest
    assert len(resumed) == len(expected)
    for position, (want, got) in enumerate(zip(expected, resumed)):
        if want != got:
            raise AssertionError(
                f"Resume at k={k} diverged at position {position}: uninterrupted={want}, resumed={got}; "
                f"top-2 logit gap uninterrupted={top2_gap(expected_logits[position]):.6g}, "
                f"resumed={top2_gap(rest_logits[position - k]):.6g}")
