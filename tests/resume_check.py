"""Shared check: a reply resumed after k tokens must equal the uninterrupted reply."""
from secondwind.generate import generate

NEW_TOKENS = 50
SPLITS = (0, 1, 7, 25, 49)


def run(model, prompt_ids, count):
    """Return the greedy tokens and the (top-1, top-2) logits behind each one."""
    tokens, top2 = [], []
    for token, logits in generate(model, prompt_ids, count):
        tokens.append(token)
        top2.append(logits.topk(2).values.tolist())
    return tokens, top2


def assert_resume_matches(model, prompt_ids, reference, k):
    """Prefill prompt + the first k tokens into an empty cache, then finish the reply."""
    expected, expected_top2 = reference
    rest, rest_top2 = run(model, list(prompt_ids) + expected[:k], len(expected) - k)
    resumed = expected[:k] + rest
    assert len(resumed) == len(expected)
    for position, (want, got) in enumerate(zip(expected, resumed)):
        if want != got:
            before, after = expected_top2[position], rest_top2[position - k]
            raise AssertionError(
                f"Resume at k={k} diverged at position {position}: uninterrupted={want}, resumed={got}; "
                f"top-2 logit gap uninterrupted={before[0] - before[1]:.6g}, resumed={after[0] - after[1]:.6g}")
