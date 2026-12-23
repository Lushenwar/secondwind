"""Shared check: a reply resumed after k tokens must equal the uninterrupted reply."""
from secondwind.generate import generate

NEW_TOKENS = 50
SPLITS = (0, 1, 7, 25, 49)


def run(model, prompt_ids, count):
    """Return the greedy tokens and the logits row behind each one."""
    steps = list(generate(model, prompt_ids, count))
    return [token for token, _ in steps], [logits.float().cpu() for _, logits in steps]


def top2_gap(logits):
    first, second = logits.topk(2).values.tolist()
    return first - second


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
